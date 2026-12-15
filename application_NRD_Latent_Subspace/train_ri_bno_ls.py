"""Final RI-BNO (or FE-error BNO): fixed GP, Gaussian likelihood, LRSFN/Laplace."""
from __future__ import annotations
import argparse
import hashlib
from pathlib import Path
import math
import numpy as np
import torch
from train_bno_ls import (add_training_args, validate_args, load_data, check_test,
                          load_surrogate, train, noise_candidates, evaluate_posterior, sample_weights, functional_forward)


def check_alignment(data, pre, gp_ck):
    if data['metadata']['stage']!='fit' or pre['dataset_metadata']['stage']!='pre':
        raise ValueError('Final training must use Dfit and the preliminary Dpre checkpoint.')
    meta=gp_ck.get('dataset_metadata',{})
    if meta.get('pre_seed')!=pre['dataset_metadata']['effective_seed']:
        raise ValueError('GP was not fitted to observations from this preliminary stage.')
    if data['metadata']['effective_seed'] in (meta.get('effective_seed'),meta.get('pre_seed')):
        raise ValueError('The fit, preliminary and residual streams must be distinct.')
    for key in ('nx','variance','corr_len','m_mean','state_degree','parameter_degree'):
        if not data['metadata'][key]==pre['dataset_metadata'][key]==meta.get(key):
            raise ValueError(f'Inconsistent PDE or prior setting: {key}')
    for key in ('targets','parameter_dof_coordinates','input_encoder','input_decoder','output_decoder','parameter_mean'):
        if not np.array_equal(data[key],pre[key]): raise ValueError(f'Dfit must reuse the Dpre basis/layout: {key}')
    if not np.array_equal(data['observable_mean'],pre['output_mean_shift']):
        raise ValueError('Dfit must reuse the Dpre state mean.')
    if not np.array_equal(data['parameter_dof_coordinates'],gp_ck['parameter_dof_coordinates']):
        raise ValueError('GP and FE parameter coefficient order differs.')
    if gp_ck['config']['basis']=='active_subspace':
        for a,b in (('encoder','input_encoder'),('decoder','input_decoder'),('parameter_mean','parameter_mean')):
            if not np.array_equal(gp_ck['transform'][a],data[b]): raise ValueError(f'GP AS map differs: {a}')


def covariance_eigen(cov):
    cov=(cov+cov.T)/2
    eig,Q=torch.linalg.eigh(cov)
    tol=1e-7*max(float(eig.abs().max()),1e-30)
    if float(eig.min()) < -tol:
        raise RuntimeError('GP covariance has a materially negative eigenvalue.')
    return eig.clamp_min(0.),Q


@torch.no_grad()
def precompute(data,noises,gp_predict,device):
    """Compress full nodal Gaussian likelihood for each noise candidate.

    A single covariance eigendecomposition per field allows all candidate
    isotropic data-noise variances to be evaluated without repeating GP
    predictions. Only reduced sufficient statistics are retained in memory.
    This uses field-wise covariance blocks; cross-input blocks are omitted.
    """
    T=lambda v:torch.as_tensor(v,dtype=torch.float64,device=device)
    phi=T(data['output_decoder']);shift=T(data['observable_mean']);n,p=data['observable'].shape
    r=phi.shape[1];stats={s:(np.empty((n,r,r)),np.empty((n,r)),np.empty(n)) for s in noises}
    for i,(m,u) in enumerate(zip(data['parameter'],data['observable'])):
        mean,cov=gp_predict(m,data['targets']);mean,cov=T(mean),T(cov)
        eig,Q=covariance_eigen(cov)
        P=Q.T@phi;d=Q.T@(T(u)-shift-mean)
        for s in noises:
            G,h,c=stats[s];lam=eig+s*s;inv=lam.reciprocal()
            G[i]=(P.T@(P*inv[:,None])).cpu().numpy()
            h[i]=(P.T@(d*inv)).cpu().numpy()
            c[i]=float((d.square()*inv).sum()+lam.log().sum()+p*math.log(2*math.pi))
        if (i+1)%max(1,n//20)==0: print(f'GP nodal likelihood factors: {i+1}/{n}',flush=True)
    return stats


def load_ri_bno(checkpoint,device='cpu'):
    return load_surrogate(checkpoint,device)


def predict_ri_field(net,ck,gp,gp_ck,parameter,coordinates=None,full_covariance=True,n_samples=2500,seed=1234):
    """MAP-plus-GP mean and nonlinear Monte Carlo weight + latent GP covariance.

    The mean retains autograd. Weight covariance is evaluated without gradients.
    """
    from train_gp_inadequacy import predict_field
    w=next(net.parameters());T=lambda v:torch.as_tensor(v,device=w.device,dtype=w.dtype)
    coords=ck['targets'] if coordinates is None else np.asarray(coordinates)
    if not np.array_equal(coords,ck['targets']): raise ValueError('Latent operator uses its fixed CG2 nodal grid.')
    m=T(parameter);x=T(ck['input_encoder'])@(m-T(ck['parameter_mean']))
    base=T(ck['output_mean_shift'])+T(ck['output_decoder'])@net(x)
    mu,cov=predict_field(gp,gp_ck,m,coords,full_covariance=full_covariance,include_noise=False)
    if n_samples<2: raise ValueError("At least two weight samples are required.")
    with torch.no_grad():
        W=sample_weights(ck,n_samples,w.device,seed)
        alpha=torch.stack([functional_forward(net,ws,ck["parameter_layout"],x) for ws in W])
        centered=alpha-alpha.mean(0); C_alpha=centered.T@centered/(n_samples-1)
        phi=T(ck["output_decoder"]); A=phi@C_alpha
        Cw=A@phi.T if full_covariance else (A*phi).sum(1)
    return dict(mean=base+mu.to(base),base_mean=base,gp_mean=mu,gp_covariance=cov,
                weight_covariance=Cw,covariance=Cw+cov.to(Cw))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data_file',default='data/fit/data.pkl')
    p.add_argument('--gp_checkpoint',default='gp_result/gp_inadequacy.pt')
    p.add_argument('--preliminary_checkpoint',default='training_result/surrogate_lrsfn_laplace.pt')
    p.add_argument('--output_path',default='ri_bno_result')
    add_training_args(p);a=p.parse_args();validate_args(a)
    from train_gp_inadequacy import load_gp,predict_field
    data=load_data(a.data_file);pre_model,pre=load_surrogate(a.preliminary_checkpoint,a.device)
    gp,gp_ck=load_gp(a.gp_checkpoint,a.device);gp.requires_grad_(False);gp.eval()
    check_alignment(data,pre,gp_ck)
    if gp_ck["dataset_metadata"].get("pre_checkpoint_sha256") != hashlib.sha256(Path(a.preliminary_checkpoint).read_bytes()).hexdigest():
        raise ValueError("GP preliminary checkpoint fingerprint differs.")
    if pre['width']!=[data['n_input_bases']]+[a.width]*a.depth+[data['n_output_bases']]:
        raise ValueError('Final and preliminary architectures must match.')
    if not math.isclose(pre['prior_precision'],1/a.prior_std**2): raise ValueError('Final and preliminary weight priors must match.')
    def gp_predict(m,x):return predict_field(gp,gp_ck,m,x,full_covariance=True,include_noise=False)
    noises=noise_candidates(a,data['observable']);stats=precompute(data,noises,gp_predict,a.device)
    model,ck=train(data,a,a.output_path,stats,str(Path(a.gp_checkpoint).resolve()))
    if not a.skip_evaluation:
        test=load_data(a.test_data_file);check_test(data,test)
        if test['metadata']['effective_seed'] in (gp_ck['dataset_metadata']['effective_seed'],pre['dataset_metadata']['effective_seed']):
            raise ValueError('Test stream overlaps preliminary or error stage.')
        evaluate_posterior(model,ck,test,a,a.output_path,gp_predict,preliminary=(pre_model,pre))


if __name__=='__main__':main()
