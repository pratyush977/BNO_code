"""Train a residual-informed Bayesian neural operator using LRSFN only.

Given independent final-fitting fields (m_i, u_i), freeze a previously fitted
inadequacy GP and use the Gaussian likelihood
    u_i | m_i, w ~ N(shift + Phi N_w(E(m_i-mbar)) + mu_i, C_i).
Here C_i is the latent GP covariance plus fixed numerical jitter and optional
fixed solution-data noise. No evidence maximization or Adam is used.

"""
from __future__ import annotations

import argparse
import csv
import json
import math
import pickle
import time
import warnings
from pathlib import Path

import numpy as np
import torch

from train_bno_lrsfn_laplace import (
    FFN, get_param_layout, copy_flat_to_model, functional_forward, lrsfn_update,
)
from train_gp_inadequacy import load_gp, predict_field


def parse_args():
    """Read numerical settings; all likelihood noise parameters are fixed."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data_file', default='./data/data.pkl')
    p.add_argument('--gp_checkpoint', default='./gp_result/gp_inadequacy.pt')
    p.add_argument('--output_path', default='./ri_bno_result')
    p.add_argument('--n_train', type=int, default=512)
    p.add_argument('--n_validation', type=int, default=64)
    p.add_argument('--n_test', type=int, default=64)
    p.add_argument('--width', type=int, default=50)
    p.add_argument('--depth', type=int, default=10)
    p.add_argument('--total_epochs', type=int, default=5000)
    p.add_argument('--lr', type=float, default=.05)
    p.add_argument('--damping', type=float, default=.01)
    p.add_argument('--trust_radius', type=float, default=.1)
    p.add_argument('--lrsfn_rank', type=int, default=30)
    p.add_argument('--power_iter', type=int, default=1)
    p.add_argument('--hessian_update_every', type=int, default=5)
    p.add_argument('--hessian_rank', type=int, default=30)
    p.add_argument('--hessian_power_iter', type=int, default=3)
    p.add_argument('--oversampling', type=int, default=5)
    p.add_argument('--batch_size', type=int, default=128)
    p.add_argument('--prior_precision', type=float, default=1.)
    p.add_argument('--posterior_floor', type=float, default=1e-4)
    p.add_argument('--data_noise_std', type=float, default=0., help='Fixed extra solution-data noise in physical units.')
    p.add_argument('--jitter', type=float, default=1e-6, help='Relative covariance diagonal stabilization, scaled by GP error RMS squared.')
    p.add_argument('--include_gp_noise', action='store_true', help='Also include GP residual-observation noise in the fitting likelihood (not latent predictions).')
    p.add_argument('--enforce_bottom_bc', action='store_true', help='Set GP mean and covariance to zero at y=0; requires zero POD and data there.')
    p.add_argument('--grad_tol', type=float, default=1e-8)
    p.add_argument('--max_backtracks', type=int, default=20)
    p.add_argument('--n_export', type=int, default=5)
    p.add_argument('--skip_paraview', action='store_true')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--device', default='cpu')
    p.add_argument('--dtype', choices=('float32', 'float64'), default='float64')
    a = p.parse_args()
    if min(a.n_train,a.n_validation,a.n_test,a.width,a.total_epochs,a.lrsfn_rank,a.hessian_rank,a.batch_size,a.hessian_update_every,a.max_backtracks) < 1:
        p.error('Counts, ranks and update intervals must be positive.')
    if min(a.depth,a.power_iter,a.hessian_power_iter,a.oversampling,a.n_export) < 0:
        p.error('Depth, iteration counts, oversampling and export count cannot be negative.')
    if min(a.lr,a.damping,a.prior_precision,a.posterior_floor,a.jitter) <= 0 or min(a.data_noise_std,a.trust_radius,a.grad_tol) < 0:
        p.error('Invalid numerical settings; a positive prior precision is required.')
    return a


def as_tensor(x, device, dtype):
    return torch.as_tensor(x, device=device, dtype=dtype)


def load_dataset(path, count):
    """Load full solution fields and fixed input/output reduction operators."""
    with open(path, 'rb') as stream:
        data = pickle.load(stream)
    m = np.asarray(data['parameter'], dtype=np.float64)
    u = np.asarray(data['observable'], dtype=np.float64)
    enc = np.asarray(data['input_encoder'], dtype=np.float64)
    phi = np.asarray(data['output_decoder'], dtype=np.float64)
    center = np.asarray(data['parameter_mean'], dtype=np.float64).reshape(-1)
    if m.ndim != 2 or u.ndim != 2 or len(m) != len(u) or len(m) < count:
        raise ValueError('Need aligned parameter/solution matrices and enough fields.')
    if enc.ndim != 2 or enc.shape[1] != m.shape[1] or center.shape != (m.shape[1],):
        raise ValueError('Invalid input encoder or parameter mean.')
    if phi.ndim != 2 or phi.shape[0] != u.shape[1] or not 0 < phi.shape[1] <= phi.shape[0]:
        raise ValueError('Expected output_decoder in (n_observations, rank) orientation.')
    if not np.allclose(phi.T @ phi, np.eye(phi.shape[1]), atol=1e-6, rtol=1e-6):
        raise ValueError('Expected an orthonormal POD decoder as in the companion script.')
    if 'targets' in data:
        coords = np.asarray(data['targets'], dtype=np.float64)
    else:
        n = math.isqrt(u.shape[1])
        if n*n != u.shape[1]:
            raise ValueError('Non-square observation layout requires explicit targets.')
        warnings.warn('No targets supplied; assuming unit-square x-major grid ordering.')
        coords = np.array([(x,y) for x in np.linspace(0,1,n) for y in np.linspace(0,1,n)])
    if coords.shape != (u.shape[1],2) or np.any((coords < 0) | (coords > 1)):
        raise ValueError('Expected observation coordinates on the unit square.')
    if not all(np.isfinite(v).all() for v in (m,u,enc,phi,center,coords)):
        raise ValueError('Nonfinite solution data or basis.')
    return data, m, u, enc, phi, center, coords


def parameter_permutation(data, gp_checkpoint, n_dofs):
    """Map final-data FE coefficients into the GP's saved coefficient ordering."""
    src = data.get('parameter_dof_coordinates')
    dst = gp_checkpoint.get('parameter_dof_coordinates')
    if src is None or dst is None:
        warnings.warn('Parameter DOF coordinates not saved in both datasets; assuming identical FE ordering. Verify this before production use.')
        return np.arange(n_dofs)
    src, dst = np.asarray(src), np.asarray(dst)
    if src.shape != dst.shape or src.shape != (n_dofs,2):
        raise ValueError('GP and final data must represent parameters on the same fixed FE mesh.')
    if np.allclose(src,dst,rtol=0,atol=1e-10):
        return np.arange(n_dofs)
    from scipy.spatial import cKDTree
    distance, index = cKDTree(src).query(dst)
    if np.max(distance) > 1e-8 or len(np.unique(index)) != n_dofs:
        raise ValueError('Parameter meshes differ; map fields to the GP basis before training.')
    return index


def apply_boundary(mean, covariance, coordinates, enforce):
    """Optionally enforce the known homogeneous error trace on query points."""
    if enforce:
        mask = ~torch.isclose(coordinates[:,1], coordinates.new_zeros(()), atol=1e-12, rtol=0.)
        mean = mean * mask
        covariance = covariance * mask[:,None] * mask[None,:]
    return mean, covariance


@torch.no_grad()
def gp_field(gp, checkpoint, parameter, coords, enforce=False):
    """Obtain the physical-unit latent mean and full covariance from the GP."""
    mean, cov = predict_field(gp, checkpoint, parameter, coords,
                              full_covariance=True, include_noise=False)
    xy = as_tensor(coords, mean.device, mean.dtype)
    return apply_boundary(mean, cov, xy, enforce)


@torch.no_grad()
def precompute(gp, ckpt, parameters, truth, coords, phi, shift, args):
    """Compress each exact full-field Gaussian likelihood into POD coordinates.
    """
    dev, dt = gp.q_mean.device, gp.q_mean.dtype
    phi = as_tensor(phi, dev, dt)
    shift = as_tensor(shift, dev, dt)
    identity = torch.eye(len(coords), device=dev, dtype=dt)
    base_jitter = max(args.jitter * float(ckpt['output_scale'])**2, torch.finfo(dt).tiny)
    extra_noise = args.data_noise_std**2
    if args.include_gp_noise:
        extra_noise += float(gp.noise_variance) * float(ckpt['output_scale'])**2
    factors, targets, constants, means, jitters = [], [], [], [], []
    for i, (m,u) in enumerate(zip(parameters,truth)):
        mean,cov = gp_field(gp,ckpt,m,coords,args.enforce_bottom_bc)
        cov = (cov+cov.T)/2
        if not torch.isfinite(cov).all() or not torch.isfinite(mean).all():
            raise FloatingPointError(f'Nonfinite GP posterior for field {i}.')
        jitter = base_jitter
        for _ in range(7):
            L, info = torch.linalg.cholesky_ex(cov+(extra_noise+jitter)*identity)
            if info.item() == 0:
                break
            jitter *= 10
        else:
            raise RuntimeError(f'Covariance Cholesky failed for field {i}.')
        if jitter > base_jitter:
            warnings.warn(f'Field {i}: increased covariance jitter to {jitter:.3e}.')
        d = as_tensor(u,dev,dt)-shift-mean
        rhs = torch.cat((phi,d[:,None]),dim=1)
        whitened = torch.linalg.solve_triangular(L,rhs,upper=False)
        Q,R = torch.linalg.qr(whitened[:,:-1],mode='reduced')
        d = whitened[:,-1]
        t = Q.T @ d
        constant = (d-Q@t).square().sum()+2*L.diagonal().log().sum()+len(coords)*math.log(2*math.pi)
        factors.append(R.cpu()); targets.append(t.cpu()); constants.append(constant.cpu()); means.append(mean.cpu()); jitters.append(jitter)
        if (i+1)%max(1,len(parameters)//10)==0 or i+1==len(parameters):
            print(f'GP likelihood precomputation: {i+1}/{len(parameters)}',flush=True)
    return dict(R=torch.stack(factors), t=torch.stack(targets), constant=torch.stack(constants),
                mean=torch.stack(means), jitter=np.array(jitters), extra_noise_variance=extra_noise)


def likelihood_loss(w, model, layout, x, R, t, batch_size, n_obs, precision=0.):
    """Negative log posterior per scalar observation, omitting constants.

    Dividing the entire posterior objective by N*n_obs does not change its MAP.
    Restore this factor when constructing the weight posterior curvature.
    """
    loss = w.new_zeros(())
    for start in range(0,len(x),batch_size):
        end = min(start+batch_size,len(x))
        coeff = functional_forward(model,w,layout,x[start:end])
        residual = torch.bmm(R[start:end],coeff.unsqueeze(-1)).squeeze(-1)-t[start:end]
        loss = loss + .5*residual.square().sum()
    return (loss+.5*precision*w.square().sum())/(len(x)*n_obs)


def gradient(objective,w):
    """Evaluate the full-batch objective and gradient at the current weights."""
    v = w.detach().requires_grad_(True)
    loss = objective(v)
    return loss.detach(), torch.autograd.grad(loss,v)[0].detach()


def hessian_modes(objective,w,rank,power,oversampling,seed):
    """Randomized Rayleigh-Ritz using exact Hessian-vector products."""
    v = w.detach().requires_grad_(True)
    g = torch.autograd.grad(objective(v),v,create_graph=True)[0]
    def apply(Q):
        return torch.stack([torch.autograd.grad(g,v,grad_outputs=q,retain_graph=True)[0].detach()
                            for q in Q.T],dim=1)
    k = min(rank+oversampling,w.numel())
    gen = torch.Generator(device=w.device).manual_seed(seed)
    Q = torch.linalg.qr(torch.randn(w.numel(),k,device=w.device,dtype=w.dtype,generator=gen),mode='reduced')[0]
    # One range-finding application is required even when power=0.
    for _ in range(power+1):
        Q = torch.linalg.qr(apply(Q),mode='reduced')[0]
    B = Q.T@apply(Q)
    vals,vecs = torch.linalg.eigh((B+B.T)/2)
    idx = torch.argsort(vals.abs(),descending=True)[:rank]
    return vals[idx].detach(), (Q@vecs[:,idx]).detach()


@torch.no_grad()
def backtracking(objective,w,loss,grad,step,max_trials):
    """Armijo backtracking along the LRSFN direction (no other optimizer)."""
    slope = torch.dot(grad,step)
    if not torch.isfinite(slope) or slope >= 0:
        return w,torch.zeros_like(w),False
    for _ in range(max_trials):
        candidate = w+step
        val = objective(candidate)
        if torch.isfinite(val) and val <= loss+1e-4*slope:
            return candidate.detach(),step,True
        step = .5*step
        slope = .5*slope
    return w,torch.zeros_like(w),False


@torch.no_grad()
def evaluate(w,model,layout,x,R,t,constant,truth,gp_mean,phi,shift):
    """Return the corrected full-field errors and Gaussian NLL per observation."""
    c = functional_forward(model,w,layout,x)
    base = c@phi.T+shift
    pred = base+gp_mean
    rel = (pred-truth).norm(dim=1)/truth.norm(dim=1).clamp_min(1e-15)
    residual = torch.bmm(R,c.unsqueeze(-1)).squeeze(-1)-t
    nll = .5*(residual.square().sum(dim=1)+constant).mean()/truth.shape[1]
    return dict(relative_mse=rel.square().mean().item(),relative_l2=rel.mean().item(),nll=nll.item()),base,pred,rel


def save_history(output,history):
    """Save convergence history and publication-ready plots."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    with (output/'training_history.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(history[0]));writer.writeheader();writer.writerows(history)
    epochs=[r['epoch'] for r in history]
    for name,keys,labels,ylabel,log in (
        ('training_convergence',('train_relative_mse','validation_relative_mse'),('Training','Validation'),'Mean relative squared error',True),
        ('likelihood_convergence',('train_nll','validation_nll'),('Training','Validation'),'Gaussian NLL per observation',False),
        ('optimizer_convergence',('gradient_norm','step_norm'),('Gradient norm','Step norm'),'Euclidean norm',True),
        ('map_objective_convergence',('objective',),('MAP objective',),'Scaled negative log posterior (constant omitted)',True)):
        fig,ax=plt.subplots(figsize=(6.2,4.2))
        for k,label in zip(keys,labels):
            y=np.array([r[k] for r in history]);ax.plot(epochs,np.maximum(y,1e-30) if log else y,label=label)
        if log: ax.set_yscale('log')
        ax.set(xlabel='LRSFN iteration',ylabel=ylabel);ax.grid(alpha=.25);ax.legend();fig.tight_layout()
        for ext in ('png','pdf'): fig.savefig(output/f'{name}.{ext}',dpi=300)
        plt.close(fig)


def load_ri_bno(checkpoint_path,device='cpu'):
    """Load the final FFN and its reduction/weight-posterior metadata."""
    ck=torch.load(checkpoint_path,map_location=device,weights_only=False)
    dtype=ck['map_flat'].dtype
    net=FFN(ck['width']).to(device=device,dtype=dtype)
    net.load_state_dict(ck['state_dict']);net.eval()
    return net,ck


def predict_ri_field(net,ck,gp,gp_ck,parameter,*,full_covariance=True):
    """Predict on the trained POD observation grid using linearized weight UQ.

    Returns corrected mean and latent covariance (or marginal variance). The
    fixed GP inadequacy and approximate weight posterior are treated as
    conditionally independent. Solution-data noise is not added to predictions.
    Input must use the final training dataset's FE coefficient ordering.
    """
    w=ck['map_flat'];dev,dt=w.device,w.dtype
    enc=as_tensor(ck['input_encoder'],dev,dt);phi=as_tensor(ck['output_decoder'],dev,dt)
    center=as_tensor(ck['parameter_mean'],dev,dt);shift=as_tensor(ck['output_mean_shift'],dev,dt)
    m=as_tensor(parameter,dev,dt).reshape(-1)
    x=(enc@(m-center)).unsqueeze(0)
    layout=ck['parameter_layout']
    def coefficients(v): return functional_forward(net,v,layout,x).squeeze(0)
    with torch.enable_grad():
        J=torch.autograd.functional.jacobian(coefficients,w.detach().requires_grad_(True),vectorize=True).detach()
    with torch.no_grad():
        c=coefficients(w); base=shift+phi@c
        coords=ck['targets']; mp=m.detach().cpu().numpy()[ck['gp_parameter_permutation']]
        mu,C=gp_field(gp,gp_ck,mp,coords,ck['enforce_bottom_bc'])
        mu,C=mu.to(w),C.to(w)
        V=ck['hessian_eigenvectors'].to(w); variances=ck['laplace_covariance_eigenvalues'].to(w)
        b=1./ck['background_precision']; JV=J@V
        # Compute PSD covariance via retained and orthogonal complement terms.
        Jperp=J-JV@V.T
        Cz=(JV*variances)@JV.T+b*(Jperp@Jperp.T)
        Cw=phi@Cz@phi.T
        total=Cw+C;total=(total+total.T)/2
        return dict(mean=base+mu,base_mean=base,gp_mean=mu,
                    covariance=total if full_covariance else total.diagonal().clamp_min(0),
                    gp_covariance=C if full_covariance else C.diagonal().clamp_min(0),
                    weight_covariance=Cw if full_covariance else Cw.diagonal().clamp_min(0))


def export_paraview(output,coords,fields):
    """Export scalar fields on the unit-square observation mesh when available."""
    try: import dolfin as dl
    except ImportError:
        warnings.warn('dolfin not installed; skipping ParaView export.');return
    if dl.MPI.size(dl.MPI.comm_world)!=1:
        warnings.warn('ParaView export requires serial execution.');return
    n=math.isqrt(len(coords))
    if n<2 or n*n!=len(coords):
        warnings.warn('ParaView export requires a square grid.');return
    mesh=dl.RectangleMesh(dl.Point(0.,0.),dl.Point(1.,1.),n-1,n-1)
    space=dl.FunctionSpace(mesh,'Lagrange',1)
    xy=space.tabulate_dof_coordinates().reshape(-1,2)
    dist=np.linalg.norm(xy[:,None,:]-coords[None,:,:],axis=-1);idx=dist.argmin(1)
    if dist[np.arange(len(idx)),idx].max()>1e-8 or len(np.unique(idx))!=len(coords):
        warnings.warn('Observation points do not match ParaView mesh.');return
    for name,values in fields.items():
        f=dl.Function(space,name=name);f.vector().set_local(np.asarray(values)[idx]);f.vector().apply('insert')
        dl.File(str(output/f'{name}.pvd')) << f


def main():
    args=parse_args();start=time.perf_counter();torch.manual_seed(args.seed);np.random.seed(args.seed)
    device=torch.device(args.device);dtype=getattr(torch,args.dtype)
    output=Path(args.output_path);output.mkdir(parents=True,exist_ok=True)
    total=args.n_train+args.n_validation+args.n_test
    data,m,u,enc,phi,center,coords=load_dataset(args.data_file,total)
    m,u=m[:total],u[:total]
    gp,gp_ck=load_gp(args.gp_checkpoint,device=str(device));gp.requires_grad_(False)
    if gp_ck['transform']['encoder'].shape[1]!=m.shape[1]:
        raise ValueError('Final data and GP parameter dimensions differ.')
    perm=parameter_permutation(data,gp_ck,m.shape[1])
    shift=u[:args.n_train].mean(axis=0)
    if args.enforce_bottom_bc:
        bottom=np.isclose(coords[:,1],0.,atol=1e-12,rtol=0.)
        if not all(np.allclose(v,0.,atol=1e-10,rtol=0.) for v in (u[:,bottom],phi[bottom],shift[bottom])):
            raise ValueError('Cannot enforce bottom BC: final data or POD has nonzero trace.')
    # Keep the physical output mean of the final training set. The GP mean is
    # subtracted inside the likelihood and added exactly once at prediction.
    likelihood=precompute(gp,gp_ck,m[:,perm],u,coords,phi,shift,args)
    np.savez_compressed(output/'gp_likelihood_factors.npz',R=likelihood['R'].numpy(),t=likelihood['t'].numpy(),
                        constant=likelihood['constant'].numpy(),gp_mean=likelihood['mean'].numpy(),jitter=likelihood['jitter'],
                        extra_noise_variance=likelihood['extra_noise_variance'],targets=coords,parameter_indices=np.arange(total))
    T=lambda v: as_tensor(v,device,dtype)
    x=T((m-center)@enc.T);truth=T(u);D=T(phi);offset=T(shift)
    R,t,constant,mu=(T(likelihood[key]) for key in ('R','t','constant','mean'))
    tr=slice(0,args.n_train);va=slice(args.n_train,args.n_train+args.n_validation);te=slice(va.stop,total)
    width=[enc.shape[0]]+[args.width]*args.depth+[phi.shape[1]]
    model=FFN(width).to(device=device,dtype=dtype)
    layout,n_params=get_param_layout(model)
    w=torch.cat([p.detach().reshape(-1) for p in model.parameters()]).clone()
    n_obs=u.shape[1];normalizer=args.n_train*n_obs
    def objective(v): return likelihood_loss(v,model,layout,x[tr],R[tr],t[tr],args.batch_size,n_obs,args.prior_precision)
    def data_objective(v): return likelihood_loss(v,model,layout,x[tr],R[tr],t[tr],args.batch_size,n_obs,0.)
    def evaluate_split(v,s): return evaluate(v,model,layout,x[s],R[s],t[s],constant[s],truth[s],mu[s],D,offset)
    history=[];cached=None
    print(f'Randomly initialized FFN {width}; {n_params:,} weights; LRSFN only.',flush=True)
    for epoch in range(args.total_epochs+1):
        loss,g=gradient(objective,w);gn=float(g.norm())
        if not torch.isfinite(loss) or not torch.isfinite(g).all(): raise FloatingPointError('Nonfinite MAP objective or gradient.')
        sn=0.;accepted=True
        if epoch>0 and gn>args.grad_tol:
            if cached is None or (epoch-1)%args.hessian_update_every==0:
                cached=hessian_modes(objective,w,args.lrsfn_rank,args.power_iter,args.oversampling,args.seed+epoch)
            step=lrsfn_update(w,g,*cached,args.lr,args.damping,args.trust_radius)
            w,step,accepted=backtracking(objective,w,loss,g,step,args.max_backtracks);sn=float(step.norm())
            if not accepted: cached=None
        train_metrics,*_=evaluate_split(w,tr);val_metrics,*_=evaluate_split(w,va)
        history.append(dict(epoch=epoch,objective=float(objective(w)),train_relative_mse=train_metrics['relative_mse'],
                            validation_relative_mse=val_metrics['relative_mse'],train_nll=train_metrics['nll'],
                            validation_nll=val_metrics['nll'],gradient_norm=gn,step_norm=sn,accepted=accepted))
        if epoch%max(1,args.total_epochs//10)==0 or epoch==args.total_epochs:
            print(f'Iteration {epoch:4d} | objective {history[-1]["objective"]:.5e} | train RL2 {train_metrics["relative_l2"]:.4e} | val RL2 {val_metrics["relative_l2"]:.4e} | grad {gn:.3e}',flush=True)
        if gn<=args.grad_tol: break
    save_history(output,history)
    final_obj,final_grad=gradient(objective,w)
    copy_flat_to_model(w,model,layout)
    # The selected point is the final training iterate, not a validation-selected
    # checkpoint. It is an approximate MAP unless the gradient has converged.
    print('Computing signed likelihood Hessian at the final weights...',flush=True)
    vals,V=hessian_modes(data_objective,w,args.hessian_rank,args.hessian_power_iter,args.oversampling,args.seed+777)
    likelihood_eigs=vals*normalizer
    raw=likelihood_eigs+args.prior_precision
    stabilized=raw.clamp_min(args.posterior_floor)
    if (raw<=0).any(): warnings.warn('Nonpositive retained posterior curvature; Laplace precision stabilized by flooring.')
    best=min(history,key=lambda row:row['validation_relative_mse'])
    checkpoint=dict(state_dict={k:v.detach().cpu() for k,v in model.state_dict().items()},width=width,
        map_flat=w.detach().cpu(),parameter_layout=layout,input_encoder=enc,output_decoder=phi,parameter_mean=center,
        output_mean_shift=shift,targets=coords,gp_checkpoint=str(Path(args.gp_checkpoint).resolve()),gp_parameter_permutation=perm,
        enforce_bottom_bc=args.enforce_bottom_bc,prior_precision=args.prior_precision,background_precision=args.prior_precision,
        hessian_eigenvalues_raw=raw.cpu(),likelihood_hessian_eigenvalues=likelihood_eigs.cpu(),hessian_eigenvectors=V.cpu(),
        laplace_curvature_eigenvalues=stabilized.cpu(),laplace_covariance_eigenvalues=stabilized.reciprocal().cpu(),
        objective_normalizer=normalizer,final_gradient_norm=float(final_grad.norm()),map_objective=float(final_obj),
        converged=bool(final_grad.norm()<=args.grad_tol),best_epoch=best['epoch'],best_validation_loss=best['validation_relative_mse'],
        selected_epoch=history[-1]['epoch'],history=history,training_config=vars(args),
        laplace_approximation='signed likelihood Hessian plus prior; floored retained precision, prior complement')
    path=output/'surrogate_ri_bno_lrsfn_laplace.pt';torch.save(checkpoint,path)
    metrics,base,pred,rel=evaluate_split(w,te)
    base_rel=(base-truth[te]).norm(dim=1)/truth[te].norm(dim=1).clamp_min(1e-15)
    metrics.update(base_relative_l2=float(base_rel.mean()),final_gradient_norm=float(final_grad.norm()),elapsed_seconds=time.perf_counter()-start)
    np.savez_compressed(output/'test_predictions.npz',parameter=m[te],targets=coords,observable_true=u[te],
                        observable_pred=pred.cpu().numpy(),observable_base=base.cpu().numpy(),gp_mean=mu[te].cpu().numpy(),relative_l2=rel.cpu().numpy())
    with (output/'test_metrics.json').open('w') as stream: json.dump(metrics,stream,indent=2)
    with (output/'training_config.json').open('w') as stream: json.dump(vars(args),stream,indent=2)
    # Use the same public prediction function that downstream applications use.
    net,ck=load_ri_bno(path,str(device))
    for j,i in enumerate(range(te.start,min(total,te.start+args.n_export))):
        result=predict_ri_field(net,ck,gp,gp_ck,m[i]);arrays={k:v.cpu().numpy() for k,v in result.items()}
        std=np.sqrt(np.maximum(np.diag(arrays['covariance']),0.))
        np.savez_compressed(output/f'test_field_{j+1:03d}.npz',parameter=m[i],targets=coords,truth=u[i],std=std,**arrays)
        if not args.skip_paraview:
            export_paraview(output,coords,{f'sample_{j+1}_true':u[i],f'sample_{j+1}_pred':arrays['mean'],
                            f'sample_{j+1}_gp_mean':arrays['gp_mean'],f'sample_{j+1}_std':std})
    print(json.dumps(metrics,indent=2));print(f'Saved final RI-BNO: {path}')


if __name__=='__main__':
    main()
