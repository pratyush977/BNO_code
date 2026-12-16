"""gpCN sampling with vBNO or RI-BNO marginalized MRI likelihood.

Use fixed posterior weight draws (common random numbers). For RI-BNO,
analytically integrate the latent Gaussian inadequacy, including its spatial
correlations. Refit the MAP under this same deterministic marginal likelihood.
"""
from __future__ import annotations

import argparse
import json
import logging
import math
from pathlib import Path

import numpy as np
import torch
from torch.func import functional_call, vmap

from invert_tumor_fe import solve_map
from invert_tumor_surrogate import MeshPrior, load_forward, coordinate_permutation
from train_tumor_gp import load_gp
from train_ri_bno import sample_weights
from train_tumor_bno import flat_to_parameter_dict
from mcmc_tumor_fe import (add_sampling_args, validate_args, settings, load_archive,
                          PriorDraw, build_reference, run_chain, save_reference)

LOG=logging.getLogger(__name__)


class MarginalLikelihood:
    """Fixed weight ensemble and (optional) exact Gaussian GP integration.

    All likelihoods omit constants independent of the physical parameters.
    The observation covariance is sigma_MRI^2 I; the RI-BNO latent GP covariance
    is integrated out, not the residual-observation noise used to train the GP.
    The dense fixed spatial factor is constructed once. A QR reduction makes
    all parameter-dependent covariance factorizations inducing-size only.
    """
    def __init__(self, forward, checkpoint, obs, noise, n_weights, seed,
                 gp=None, gc=None, spatial_block=256):
        self.forward=forward; self.base=forward.base; self.device=forward.to_model.device
        self.noise=float(noise); self.n_weights=n_weights; self.d=forward.d
        self.gp=gp is not None
        if n_weights<1 or noise<=0 or spatial_block<1: raise ValueError('Invalid likelihood settings.')
        ck={k:v.to(self.device,torch.float64) if torch.is_tensor(v) and v.is_floating_point() else v for k,v in checkpoint.items()}
        # Weight posterior must be available; never silently use MAP weights.
        draws=sample_weights(ck,n_weights,seed)
        self.params=vmap(lambda w:flat_to_parameter_dict(w,ck['parameter_layout']))(draws)
        self.params={k:v.detach() for k,v in self.params.items()}
        self.obs=self.tensor(obs)[forward.to_model]
        self.decoder=self.base.output_decoder.detach()
        self.shift=self.base.output_mean_shift.detach()
        self.residual_shift=self.shift-self.obs
        if not self.gp:
            self.white_decoder=self.decoder/noise; self.white_shift=self.residual_shift/noise
            return
        self._prepare_gp(gp,gc,spatial_block)

    def tensor(self,x): return torch.as_tensor(x,dtype=torch.float64,device=self.device)

    @torch.no_grad()
    def _prepare_gp(self,gp,gc,block):
        # GP model coordinates are in the same order as base (checked by load_forward).
        x=(self.tensor(gc['dof_coordinates'])-self.tensor(gc['spatial_origin']))/float(gc['spatial_scale'])
        zm,zx,L,C=gp.cache()
        self.zm,self.zx,self.L,self.C=map(self.tensor,(zm,zx,L,C))
        self.qmean=self.tensor(gp.q_mean); self.ell_m=self.tensor(gp.ell_m); self.ell_x=self.tensor(gp.ell_x)
        self.signal=self.tensor(gp.signal); self.scale=float(gc['output_scale'])
        t=gc['transform']; self.log_gp=t.get('log_inputs',False); self.origin=self.tensor(t['input_mean']); self.encoder=self.tensor(t['encoder']); self.factor=self.tensor(t['factor'])
        def spatial(a,b):
            r=math.sqrt(5)*torch.cdist(a,b)/self.ell_x
            return self.signal*(1+r+r.square()/3)*torch.exp(-r)
        self.Kzx=spatial(self.zx,x)
        LOG.info('Factoring fixed %d x %d GP spatial covariance; dense Float64 setup.',self.d,self.d)
        K0=torch.empty((self.d,self.d),dtype=torch.float64,device=self.device)
        for i in range(0,self.d,block):
            K0[i:i+block]=self.scale**2*spatial(x[i:i+block],x)
        K0.diagonal().add_(self.noise**2)
        L0=torch.linalg.cholesky(K0); del K0
        # K0 whitened residuals and spatial inducing basis; no full covariance
        # or dense solve is needed after this initialization.
        self.white_decoder=torch.linalg.solve_triangular(L0,self.decoder.T,upper=False).T.contiguous()
        self.white_shift=torch.linalg.solve_triangular(L0,self.residual_shift[:,None],upper=False).ravel()
        W=torch.linalg.solve_triangular(L0,self.scale*self.Kzx.T,upper=False)
        Q,R=torch.linalg.qr(W,mode='reduced'); del W,L0
        self.R=R; self.proj_decoder=self.white_decoder@Q; self.proj_shift=self.white_shift@Q
        # Save norms via orthogonal complement in reduced output coefficient space.
        self.perp_decoder=self.white_decoder-self.proj_decoder@Q.T
        self.perp_shift=self.white_shift-Q@self.proj_shift
        del Q

    def physical(self,m):
        p=(m.exp() if self.forward.log_parameters else m).reshape(2,self.d)[:,self.forward.to_model]
        return p

    def coefficients(self,p):
        flat=(p.log() if self.base.log_inputs else p).flatten()
        x=(flat-self.base.input_mean)@self.base.input_encoder.T
        return vmap(lambda params:functional_call(self.base.network,params,(x,)))(self.params)

    def rho(self,p):
        p = p.log() if self.log_gp else p
        feature=((p.flatten()-self.origin)@self.encoder.T)@self.factor
        return torch.exp(-.5*((self.zm-feature)/self.ell_m).square().sum(-1))

    def loss(self,m):
        p=self.physical(m); c=self.coefficients(p)
        if not self.gp:
            norm=(c@self.white_decoder+self.white_shift).square().sum(-1)
            log_likelihood=-.5*norm
        else:
            rho=self.rho(p)
            A=torch.linalg.solve_triangular(self.L,rho[:,None]*self.R.T,upper=False)
            B=self.C.T@A
            S=torch.eye(A.shape[1],device=self.device,dtype=A.dtype)-A.T@A+B.T@B
            L=torch.linalg.cholesky((S+S.T)/2)
            projected=c@self.proj_decoder+self.proj_shift+(A.T@self.qmean)
            z=torch.linalg.solve_triangular(L,projected.T,upper=False)
            norm=(c@self.perp_decoder+self.perp_shift).square().sum(-1)+z.square().sum(0)
            log_likelihood=-.5*norm-L.diagonal().log().sum()
        return -torch.logsumexp(log_likelihood,dim=0)+math.log(self.n_weights)

    @torch.no_grad()
    def evaluate(self,m,threshold):
        x=self.tensor(m); phi=float(self.loss(x)); p=self.physical(x); c=self.coefficients(p)
        fields=c@self.decoder+self.shift
        if self.gp:
            A=torch.linalg.solve_triangular(self.L,self.rho(p)[:,None]*self.Kzx,upper=False)
            B=self.C.T@A
            fields=fields+self.scale*(A.T@self.qmean)
            std=self.scale*(self.signal-A.square().sum(0)+B.square().sum(0)).clamp_min(0).sqrt()
            delta=fields-threshold
            prob=torch.where(std>0,torch.special.ndtr(delta/std.clamp_min(1e-30)),(delta>0).to(delta)).mean(0)
        else: prob=(fields>threshold).to(fields).mean(0)
        order=self.forward.to_reference
        return phi,fields.mean(0)[order].cpu().numpy(),prob[order].cpu().numpy()


class MarginalMAP:
    """Exact autograd Hessian-vector product of the marginalized misfit."""
    def __init__(self, likelihood, prior):
        self.likelihood=likelihood; self.forward=likelihood.forward; self.prior=prior

    def objective(self,m):
        self.forward.physical(m)
        with torch.no_grad(): phi=float(self.likelihood.loss(self.likelihood.tensor(m)))
        if not np.isfinite(phi): raise FloatingPointError('Nonfinite marginalized likelihood.')
        pr,_=self.prior.value_gradient(m)
        return phi+pr,phi,pr,None

    def gradient(self,m,state=None,cache=None):
        x=self.likelihood.tensor(m).detach().requires_grad_(True)
        g,=torch.autograd.grad(self.likelihood.loss(x),x)
        return g.detach().cpu().numpy()+self.prior.value_gradient(m)[1]

    def hessian_action(self,m,state,v,cache=None):
        x=self.likelihood.tensor(m).detach().requires_grad_(True)
        g,=torch.autograd.grad(self.likelihood.loss(x),x,create_graph=True)
        h,=torch.autograd.grad(g@self.likelihood.tensor(v),x)
        return h.detach().cpu().numpy()+self.prior.precision(v)


def main(argv=None):
    p=add_sampling_args(argparse.ArgumentParser(description=__doc__))
    p.add_argument('--model',choices=['vbno','ribno'],required=True)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--gp-checkpoint',type=Path)
    p.add_argument('--model-data',type=Path,help='Original training archive for mesh validation.')
    p.add_argument('--fe-result',type=Path,help='Optional same-mesh FE MAP archive. Otherwise use surrogate MAP geometry.')
    p.add_argument('--map-result',type=Path,help='Surrogate MAP archive; defines observation and geometry when --fe-result omitted.')
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--device',default='cpu')
    p.add_argument('--weight-samples',type=int,default=50,help='Fixed posterior weight ensemble; manuscript does not state count.')
    p.add_argument('--spatial-block',type=int,default=256)
    p.add_argument('--weight-seed',type=int,default=43)
    a=p.parse_args(argv); validate_args(a)
    source=a.fe_result or a.map_result
    if source is None: p.error('Supply --map-result or --fe-result.')
    data=load_archive(source); cfg=json.loads((source.parent/'config.json').read_text())
    D,G,log,noise=settings(cfg,a.use_saved_prior)
    forward=load_forward(a.model,a.checkpoint,data,a.device,a.gp_checkpoint,a.model_data,log)
    prior=MeshPrior(data,D,G,log)
    checkpoint=torch.load(a.checkpoint,map_location=a.device,weights_only=True)
    gp=gc=None
    if a.model=='ribno':
        gp,gc=load_gp(a.gp_checkpoint or a.checkpoint.parent/checkpoint['gp_relative_path'],a.device)
    likelihood=MarginalLikelihood(forward,checkpoint,data['u_MRI'],noise,a.weight_samples,a.weight_seed,gp,gc,a.spatial_block)
    problem=MarginalMAP(likelihood,prior)
    initial=prior.mean.copy()
    if a.map_result:
        m=load_archive(a.map_result); order=coordinate_permutation(m['dof_coordinates'],data['dof_coordinates'])
        initial=(np.log(m['m']) if log else m['m'])[:,order].reshape(-1)
    LOG.info('Refitting MAP with fixed posterior-weight ensemble and %s GP integration.', 'analytic' if gp is not None else 'no')
    center,state,hist,status=solve_map(problem,initial,maxiter=a.map_maxiter,cg_maxiter=a.cg_maxiter)
    LOG.info('Marginal MAP status: %s',status)
    if status!='converged': LOG.warning('MAP tolerance not met; reference quality may be reduced, but the Metropolis target is unchanged.')
    rng=np.random.default_rng(a.seed)
    ref,raw=build_reference(problem,center,state,PriorDraw(prior,data),a,rng)
    save_reference(a.output_dir,ref,raw,data,a,dict(D_prior=D.__dict__,G_prior=G.__dict__,noise_std=noise,map_status=status,map_history=hist,hessian='exact autograd misfit',weight_samples=a.weight_samples,gp_integration='analytic latent Gaussian' if gp is not None else 'none'))
    return run_chain(problem,ref,lambda m:likelihood.evaluate(m,a.infiltration_threshold),data,a,a.output_dir,rng)


if __name__=='__main__':
    logging.basicConfig(level=logging.INFO,format='%(levelname)s: %(message)s'); main()
