"""Latent-subspace Bayesian ResNet: LRSFN MAP, Laplace evidence and prediction.

The same training routines are used by train_ri_bno_ls.py. The scalar data
noise is selected by grid maximization of the rank-r Laplace evidence.
"""
from __future__ import annotations
import argparse
import csv
import json
import math
import pickle
from pathlib import Path
import time
import warnings
import numpy as np
import torch
from torch import nn
try:
    from torch.func import functional_call
except ImportError:
    from torch.nn.utils.stateless import functional_call


class FFN(nn.Module):
    """Residual latent map (ten width-50 residual stages by default).

    The paper does not specify the internal residual-block layout. Here each
    stage is one affine-GELU residual update, with input/output projections.
    """
    def __init__(self,width):
        super().__init__()
        if len(width)<3 or len(set(width[1:-1]))!=1: raise ValueError('Constant hidden width required.')
        self.input=nn.Linear(width[0],width[1])
        self.blocks=nn.ModuleList(nn.Linear(width[1],width[1]) for _ in width[1:-1])
        self.output=nn.Linear(width[1],width[-1])
        self.activation=nn.GELU()
    def forward(self,x):
        x=self.input(x)
        for layer in self.blocks: x=x+self.activation(layer(x))
        return self.output(x)


def get_param_layout(model):
    layout=[]; offset=0
    for name,p in model.named_parameters():
        layout.append((name,tuple(p.shape),offset,offset+p.numel())); offset+=p.numel()
    return layout,offset


def functional_forward(model,w,layout,x):
    return functional_call(model,{name:w[a:b].reshape(shape) for name,shape,a,b in layout},(x,))


def copy_flat_to_model(w,model,layout):
    with torch.no_grad():
        params=dict(model.named_parameters())
        for name,shape,a,b in layout: params[name].copy_(w[a:b].reshape(shape))


def load_data(path):
    with open(path,'rb') as f: return pickle.load(f)


def check_test(data,test):
    if test['metadata']['stage']!='test': raise ValueError('Use the independently generated test stage.')
    for key in ('targets','parameter_dof_coordinates'):
        if not np.array_equal(data[key],test[key]): raise ValueError(f'Test layout differs: {key}')
    for key in ('nx','variance','corr_len','m_mean','state_degree','parameter_degree'):
        if data['metadata'][key]!=test['metadata'][key]: raise ValueError(f'Test configuration differs: {key}')
    if data['metadata']['effective_seed']==test['metadata']['effective_seed']: raise ValueError('Training and test streams coincide.')
    if {row.tobytes() for row in data['parameter']}.intersection(row.tobytes() for row in test['parameter']):
        raise ValueError('Training and test share parameter samples.')


def add_training_args(p):
    p.add_argument('--test_data_file',default='data/test/data.pkl')
    p.add_argument('--width',type=int,default=50)
    p.add_argument('--depth',type=int,default=10)
    p.add_argument('--prior_std',type=float,default=.3)
    p.add_argument('--lrsfn_rank',type=int,default=30)
    p.add_argument('--total_epochs',type=int,default=5000,help='Maximum MAP steps per evidence candidate.')
    p.add_argument('--hessian_update_every',type=int,default=5)
    p.add_argument('--power_iter',type=int,default=1)
    p.add_argument('--oversampling',type=int,default=5)
    p.add_argument('--lr',type=float,default=1.)
    p.add_argument('--trust_radius',type=float,default=.1)
    p.add_argument('--grad_tol',type=float,default=1e-8,help='Norm of normalized posterior gradient.')
    p.add_argument('--damping',type=float,default=1e-6,help='Extra optimization damping, relative to prior precision.')
    p.add_argument('--noise_ratios',type=float,nargs='+',default=[.001,.003,.01,.03,.1,.3],
                   help='Candidate solution-data standard deviations as fractions of training state RMS.')
    p.add_argument('--data_noise_std',type=float,default=None,help='Optional fixed noise; skips evidence search.')
    p.add_argument('--n_posterior_samples',type=int,default=2500)
    p.add_argument('--n_export',type=int,default=5)
    p.add_argument('--device',default='cpu')
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--skip_evaluation',action='store_true')


def validate_args(a):
    if min(a.width,a.depth,a.prior_std,a.lrsfn_rank,a.total_epochs,a.hessian_update_every,a.lr,a.n_posterior_samples)<1e-15 or a.n_posterior_samples<2:
        raise ValueError('Invalid training or sampling counts.')
    if a.power_iter<0 or a.oversampling<0 or a.grad_tol<0 or a.damping<0 or a.trust_radius<0 or a.n_export<0:
        raise ValueError('Invalid numerical settings.')
    if any(not np.isfinite(r) or r<=0 for r in a.noise_ratios) or (a.data_noise_std is not None and (not np.isfinite(a.data_noise_std) or a.data_noise_std<=0)):
        raise ValueError('Positive data-noise candidates required.')


def noise_candidates(a,u):
    rms=float(np.sqrt(np.mean(u**2)))
    if not np.isfinite(rms) or rms<=0: raise ValueError('Zero or invalid solution RMS.')
    return sorted(set([a.data_noise_std] if a.data_noise_std is not None else [rms*r for r in a.noise_ratios]))


def hessian_project(objective,w,Q):
    v=w.detach().requires_grad_(True)
    grad=torch.autograd.grad(objective(v),v,create_graph=True)[0]
    Hq=torch.stack([torch.autograd.grad(grad,v,grad_outputs=q,retain_graph=True)[0].detach() for q in Q.T],1)
    return Hq


def hessian_modes(objective,w,rank,power,oversampling,seed):
    v=w.detach().requires_grad_(True)
    grad=torch.autograd.grad(objective(v),v,create_graph=True)[0]
    def apply(Q):
        return torch.stack([torch.autograd.grad(grad,v,grad_outputs=q,retain_graph=True)[0].detach() for q in Q.T],1)
    gen=torch.Generator(device=w.device).manual_seed(seed)
    Q=torch.linalg.qr(torch.randn(len(w),min(len(w),rank+oversampling),dtype=w.dtype,device=w.device,generator=gen),mode='reduced')[0]
    for _ in range(power+1): Q=torch.linalg.qr(apply(Q),mode='reduced')[0]
    B=Q.T@apply(Q); vals,V=torch.linalg.eigh((B+B.T)/2)
    idx=vals.abs().argsort(descending=True)[:rank]
    return vals[idx], Q@V[:,idx]


def lrsfn_update(w,grad,eigvals,eigvecs,lr,damping,trust_radius,prior_precision):
    """Apply (|H_like|_r + prior_precision I)^-1 by its subspace action."""
    p=eigvecs.T@grad; b=prior_precision+damping
    step=-lr*(eigvecs@(p/(eigvals.abs()+b))+(grad-eigvecs@p)/b)
    if trust_radius>0 and step.norm()>trust_radius: step=step*(trust_radius/step.norm())
    return step


def fit_map(model,layout,x,initial,stats,a,normalizer):
    """MAP for one data noise value; all terms divided by one common factor."""
    G,h,c=stats
    gamma=1/a.prior_std**2; p=gamma/normalizer
    def likelihood(w):
        alpha=functional_forward(model,w,layout,x)
        return .5*(torch.einsum('ni,nij,nj->',alpha,G,alpha)-2*(alpha*h).sum())/normalizer
    def objective(w): return likelihood(w)+.5*p*w.square().sum()
    w=initial.clone(); cached=None; history=[]
    for it in range(a.total_epochs+1):
        v=w.detach().requires_grad_(True); loss=objective(v); grad=torch.autograd.grad(loss,v)[0].detach()
        if not torch.isfinite(loss) or not torch.isfinite(grad).all(): raise FloatingPointError('Nonfinite MAP objective.')
        gn=float(grad.norm()); history.append(dict(iteration=it,objective=float(loss.detach()+.5*c.sum()/normalizer),gradient_norm=gn))
        if it%max(1,a.total_epochs//10)==0: print(f'MAP step {it}: objective={history[-1]["objective"]:.6e}, gradient={gn:.3e}',flush=True)
        if gn<=a.grad_tol or it==a.total_epochs: break
        if cached is None or it%a.hessian_update_every==0:
            cached=hessian_modes(likelihood,w,a.lrsfn_rank,a.power_iter,a.oversampling,a.seed+it)
        step=lrsfn_update(w,grad,*cached,a.lr,a.damping*p,a.trust_radius,p)
        slope=float(grad@step)
        accepted=False
        with torch.no_grad():
            for _ in range(25):
                candidate=w+step
                if slope<0 and float(objective(candidate))<=float(loss)+1e-4*slope:
                    w=candidate.detach(); accepted=True; break
                step=step*.5; slope*=.5
        if not accepted:
            warnings.warn('LRSFN line search stalled. Returning approximate MAP.'); break
    if cached is None: cached=hessian_modes(likelihood,w,a.lrsfn_rank,a.power_iter,a.oversampling,a.seed)
    Q=cached[1]
    # Reuse the retained optimizer subspace and refresh only r signed HVPs.
    projected=Q.T@hessian_project(likelihood,w,Q)*normalizer
    vals,U=torch.linalg.eigh((projected+projected.T)/2); V=Q@U
    precision=vals+gamma
    if (precision<=0).any():
        warnings.warn('Nonpositive retained posterior precision: evidence candidate rejected.')
        evidence=-math.inf
    else:
        # log p(D|w_MAP)+log p(w_MAP)+Laplace log volume;
        # isotropic prior complement cancels analytically.
        evidence=-float(objective(w)*normalizer+.5*c.sum()+.5*torch.log(precision/gamma).sum())
    final=w.detach().requires_grad_(True); g=float(torch.autograd.grad(objective(final),final)[0].norm())
    return dict(w=w.detach(),V=V.detach(),eigenvalues=vals.detach(),precision=precision.detach(),
                log_evidence=evidence,history=history,gradient_norm=g,converged=g<=a.grad_tol)


def vanilla_stats(data,noise,device):
    phi=np.asarray(data['output_decoder']); d=data['observable']-data['observable_mean']; n,p=d.shape
    # Full nodal likelihood, not a relative coefficient MSE.
    G=phi.T@phi/noise**2; h=d@phi/noise**2
    c=(d*d).sum(1)/noise**2+p*math.log(2*math.pi*noise**2)
    T=lambda x:torch.as_tensor(x,dtype=torch.float64,device=device)
    return T(G).expand(n,-1,-1),T(h),T(c)


def write_json(path,payload):
    Path(path).write_text(json.dumps(payload,indent=2,allow_nan=False)+'\n')


def train(data,a,output,stats_by_noise=None,gp_checkpoint=None):
    validate_args(a); output=Path(output); output.mkdir(parents=True,exist_ok=True)
    device=torch.device(a.device); torch.manual_seed(a.seed)
    T=lambda v:torch.as_tensor(v,device=device,dtype=torch.float64)
    width=[data['n_input_bases']]+[a.width]*a.depth+[data['n_output_bases']]
    model=FFN(width).to(device=device,dtype=torch.float64); layout,_=get_param_layout(model)
    initial=torch.cat([p.detach().reshape(-1) for p in model.parameters()])
    x=T((data['parameter']-data['parameter_mean'])@data['input_encoder'].T)
    n,p=data['observable'].shape; normalizer=n*p
    noises=noise_candidates(a,data['observable']); scores=[]; best=None
    for noise in noises:
        print(f'Data-noise standard deviation {noise:.6e}',flush=True)
        stats=vanilla_stats(data,noise,device) if stats_by_noise is None else tuple(T(v) for v in stats_by_noise[noise])
        result=fit_map(model,layout,x,initial,stats,a,normalizer)
        score=result['log_evidence']; scores.append(dict(data_noise_std=noise,log_evidence=score if math.isfinite(score) else None,
                                                        converged=result['converged'],gradient_norm=result['gradient_norm']))
        if math.isfinite(score) and (best is None or score>best['log_evidence']): best={**result,'noise':noise}
        write_json(output/'evidence_search.json',scores)
    if best is None: raise RuntimeError('No positive-definite Laplace candidate; check MAP convergence or increase noise range.')
    if not best['converged']: warnings.warn('Selected evidence candidate is an approximate, unconverged MAP.')
    if len(noises)>1 and best['noise'] in (noises[0],noises[-1]): warnings.warn('Evidence optimum on search boundary; widen/refine --noise_ratios.')
    copy_flat_to_model(best['w'],model,layout)
    gamma=1/a.prior_std**2
    ck=dict(width=width,state_dict={k:v.detach().cpu() for k,v in model.state_dict().items()},map_flat=best['w'].cpu(),
            parameter_layout=layout,prior_precision=gamma,background_precision=gamma,
            hessian_eigenvectors=best['V'].cpu(),likelihood_hessian_eigenvalues=best['eigenvalues'].cpu(),
            hessian_eigenvalues_raw=best['precision'].cpu(),laplace_covariance_eigenvalues=best['precision'].reciprocal().cpu(),
            laplace_curvature_eigenvalues=best['precision'].cpu(),data_noise_std=best['noise'],
            output_mean_shift=data['observable_mean'],input_encoder=data['input_encoder'],input_decoder=data['input_decoder'],
            output_decoder=data['output_decoder'],parameter_mean=data['parameter_mean'],targets=data['targets'],
            parameter_dof_coordinates=data['parameter_dof_coordinates'],dataset_metadata=data['metadata'],
            training_config=vars(a),converged=best['converged'],final_gradient_norm=best['gradient_norm'],
            gp_checkpoint=str(gp_checkpoint) if gp_checkpoint else None)
    path=output/('surrogate_ri_bno_lrsfn_laplace.pt' if gp_checkpoint else 'surrogate_lrsfn_laplace.pt')
    torch.save(ck,path)
    with (output/'training_history.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(best['history'][0]));writer.writeheader();writer.writerows(best['history'])
    import matplotlib
    matplotlib.use('Agg');import matplotlib.pyplot as plt
    fig,ax=plt.subplots();ax.plot([r['iteration'] for r in best['history']],[r['objective'] for r in best['history']]);ax.set(xlabel='LRSFN iteration',ylabel='Normalized negative log posterior');fig.tight_layout();fig.savefig(output/'training_convergence.png',dpi=300);plt.close(fig)
    write_json(output/'training_config.json',vars(a));print(f'Saved {path}')
    return model,ck


def load_surrogate(checkpoint,device='cpu'):
    ck=torch.load(checkpoint,map_location=device,weights_only=False)
    net=FFN(ck['width']).to(device=device,dtype=ck['map_flat'].dtype);net.load_state_dict(ck['state_dict']);net.eval()
    return net,ck


@torch.no_grad()
def predict(net,ck,parameter):
    w=next(net.parameters()); T=lambda v:torch.as_tensor(v,dtype=w.dtype,device=w.device)
    x=T(ck['input_encoder'])@(T(parameter)-T(ck['parameter_mean']))
    return T(ck['output_mean_shift'])+T(ck['output_decoder'])@net(x)


def sample_weights(ck,n,device,seed):
    w=ck['map_flat'].to(device); V=ck['hessian_eigenvectors'].to(w); eig=ck['laplace_covariance_eigenvalues'].to(w)
    gen=torch.Generator(device=w.device).manual_seed(seed)
    z=torch.randn(n,len(w),device=w.device,dtype=w.dtype,generator=gen)
    return w+(z-(z@V)@V.T)/math.sqrt(ck['prior_precision'])+(z@V*eig.sqrt())@V.T


def spatial_weights(coords):
    # Positive trapezoidal quadrature on the uniform CG2 nodal lattice for
    # pointwise MPIW/PICP; physical L2 norms below use the assembled FE mass.
    x=np.asarray(coords); axes=[np.unique(np.round(x[:,j],12)) for j in range(2)]
    if len(axes[0])*len(axes[1])!=len(x): raise ValueError('Expected structured CG2 nodal lattice.')
    weights=np.ones(len(x))
    for j,axis in enumerate(axes):
        if not np.allclose(np.diff(axis),np.diff(axis)[0]): raise ValueError('Nonuniform evaluation grid.')
        weights*=np.where(np.isclose(x[:,j],axis[0])|np.isclose(x[:,j],axis[-1]),.5,1.)
    return weights/weights.sum()


@torch.no_grad()
def evaluate_posterior(model,ck,test,a,output,gp_predict=None,preliminary=None):
    """MAP point error and 2,500 nonlinear posterior samples per test field."""
    output=Path(output); device=next(model.parameters()).device; T=lambda v:torch.as_tensor(v,dtype=torch.float64,device=device)
    x=T((test['parameter']-ck['parameter_mean'])@ck['input_encoder'].T); phi=T(ck['output_decoder']); shift=T(ck['output_mean_shift'])
    w=sample_weights(ck,a.n_posterior_samples,device,a.seed+1000)
    coeff=torch.stack([functional_forward(model,ws,ck['parameter_layout'],x) for ws in w])
    maps=model(x)@phi.T+shift; gen=torch.Generator(device=device).manual_seed(a.seed+2000)
    mass=test['state_mass']; sw=spatial_weights(test['targets']); rows=[]
    def norm(v):return math.sqrt(max(0.,float(v@(mass@v))))
    for i,truth in enumerate(test['observable']):
        base=maps[i]; samples=coeff[:,i]@phi.T+shift; gp_only_error=None
        if gp_predict is not None:
            mu,cov=gp_predict(test['parameter'][i],test['targets']); mu,cov=T(mu),T(cov)
            base=base+mu; cov=(cov+cov.T)/2
            if preliminary is not None:
                pre_model,pre_ck=preliminary
                gp_only=(predict(pre_model,pre_ck,test["parameter"][i])+mu).cpu().numpy()
                gp_only_error=norm(gp_only-truth)/max(norm(truth),1e-15)
            # Draw the correlated latent discrepancy, not GP observation noise.
            L,info=torch.linalg.cholesky_ex(cov)
            if int(info.item())!=0:
                ev,U=torch.linalg.eigh(cov); tol=1e-7*max(float(ev.abs().max()),1e-30)
                if float(ev.min()) < -tol: raise RuntimeError('GP predictive covariance is not PSD.')
                L=U*ev.clamp_min(0).sqrt()
            samples=samples+mu+torch.randn(samples.shape,dtype=samples.dtype,device=device,generator=gen)@L.T
        std=samples.std(0,unbiased=True).cpu().numpy(); quant=torch.quantile(samples,T([.025,.975]),dim=0).cpu().numpy(); mean=base.cpu().numpy()
        err=norm(mean-truth)/max(norm(truth),1e-15)
        rows.append(dict(relative_l2=err,cv=norm(std)/max(norm(mean),1e-15),mpiw=float(sw@(quant[1]-quant[0])),picp=float(sw@((truth>=quant[0])&(truth<=quant[1])))))
        if gp_only_error is not None: rows[-1]['gp_mean_only_relative_l2']=gp_only_error
        if i<a.n_export: np.savez_compressed(output/f'test_field_{i+1:03d}.npz',truth=truth,mean=mean,std=std,variance=std**2,lower=quant[0],upper=quant[1],parameter=test['parameter'][i],targets=test['targets'])
        if (i+1)%max(1,len(x)//10)==0: print(f'Posterior test {i+1}/{len(x)}',flush=True)
    metrics={k:float(np.mean([r[k] for r in rows])) for k in rows[0]};metrics.update(test_error_percent=100*metrics['relative_l2'],picp_percent=100*metrics['picp'],n_test=len(rows),n_posterior_samples=a.n_posterior_samples)
    if "gp_mean_only_relative_l2" in metrics: metrics["gp_mean_only_test_error_percent"]=100*metrics["gp_mean_only_relative_l2"]
    write_json(output/'test_metrics.json',metrics);print(json.dumps(metrics,indent=2))
    return metrics


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data_file',default='data/pre/data.pkl');p.add_argument('--output_path',default='training_result');add_training_args(p);a=p.parse_args()
    data=load_data(a.data_file)
    if data['metadata']['stage'] not in ('pre','vanilla'): raise ValueError('Use pre or vanilla solution stage.')
    model,ck=train(data,a,a.output_path)
    if not a.skip_evaluation:
        test=load_data(a.test_data_file);check_test(data,test);evaluate_posterior(model,ck,test,a,a.output_path)


if __name__=='__main__':main()
