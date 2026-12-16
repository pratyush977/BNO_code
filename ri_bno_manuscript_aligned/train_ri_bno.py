"""Final inadequacy-aware tumor BNO: fixed GP, LRSFN MAP, Laplace posterior.
"""
from __future__ import annotations

import argparse
import json
import logging
import math
from pathlib import Path

import numpy as np
import torch

from train_tumor_bno import (FFN, ResidualNetwork, TumorSurrogate, fit_pod, load_dataset,
                            get_param_layout, functional_forward,
                            copy_flat_to_model, randomized_hessian_subspace,
                            lrsfn_direction)
from train_tumor_gp import load_gp, predict_field, export_vtu

LOG = logging.getLogger(__name__)


class GPProjection:
    """Exact projection of a fixed separable SVGP onto a row-oriented encoder.

    For a single functional input, K_xx is independent of m. Precompute
    E K_xx E^T by spatial blocks, and the spatial cross-kernel K_zx once.
    The covariance is E K_xx E^T - A_E^T A_E + (L_q^T A_E)^T(L_q^T A_E).
    No n_dof x n_dof covariance is materialized for any sample.
    """

    @torch.no_grad()
    def __init__(self, model, checkpoint, coordinates, block_size=512):
        self.model = model
        self.checkpoint = checkpoint
        # Accumulate projected covariance in double precision even for a float32 GP.
        self.device = model.q_mean.device
        self.dtype = torch.float64
        self.block_size = block_size
        self.coords = self.tensor(coordinates)
        self.x = (self.coords - self.tensor(checkpoint['spatial_origin'])) / float(checkpoint['spatial_scale'])
        zm, zx, L, C = model.cache()
        self.zm, self.zx, self.L, self.C = map(self.tensor, (zm, zx, L, C))
        self.qmean = self.tensor(model.q_mean)
        self.ell_m = self.tensor(model.ell_m)
        self.ell_x = self.tensor(model.ell_x)
        self.signal = self.tensor(model.signal)
        self.scale = float(checkpoint['output_scale'])
        t = checkpoint['transform']
        self.log_gp = t.get('log_inputs', False)
        self.encoder = self.tensor(t['encoder'])
        self.origin = self.tensor(t['input_mean'])
        self.factor = self.tensor(t['factor'])
        self.Kzx = self.spatial(self.zx, self.x)
        self.alpha = torch.linalg.solve_triangular(self.L.T, self.qmean[:, None], upper=True).squeeze(1)

    def tensor(self, value):
        return torch.as_tensor(value, device=self.device, dtype=self.dtype)

    def spatial(self, x, y):
        r = math.sqrt(5.) * torch.cdist(x, y) / self.ell_x
        return self.signal * (1 + r + r.square()/3) * torch.exp(-r)

    def rho(self, parameters):
        p = self.tensor(parameters).reshape(-1, self.encoder.shape[1])
        if self.log_gp: p = p.log()
        features = ((p-self.origin) @ self.encoder.T) @ self.factor
        return torch.exp(-0.5*(torch.cdist(features, self.zm)/self.ell_m).square())

    @torch.no_grad()
    def mean(self, parameters):
        """Full nodal mean; batch over realizations, in physical units."""
        return self.scale * ((self.rho(parameters)*self.alpha) @ self.Kzx)

    @torch.no_grad()
    def prepare(self, encoder):
        self.E = self.tensor(encoder)
        if self.E.ndim != 2 or self.E.shape[1] != len(self.x):
            raise ValueError('Output encoder must have shape (rank, n_dof).')
        self.Kze = self.Kzx @ self.E.T
        base = self.E.new_zeros((len(self.E), len(self.E)))
        # O(n_dof^2) kernel work once; O(block*n_dof) memory.
        for i in range(0, len(self.x), self.block_size):
            j = min(i+self.block_size, len(self.x))
            base += self.E[:, i:j] @ (self.spatial(self.x[i:j], self.x) @ self.E.T)
        self.base = (base+base.T)/2
        self.noise_metric = self.E @ self.E.T

    @torch.no_grad()
    def covariance(self, parameters):
        rho = self.rho(parameters)
        cross = rho[:, :, None]*self.Kze[None, :, :]
        A = torch.linalg.solve_triangular(self.L, cross, upper=False)
        B = self.C.T @ A
        cov = self.scale**2*(self.base - A.transpose(-1,-2) @ A + B.transpose(-1,-2) @ B)
        return (cov+cov.transpose(-1,-2))/2

    @torch.no_grad()
    def factors(self, parameters, data_variance, jitter):
        cov = self.covariance(parameters) + data_variance*self.noise_metric
        eye = torch.eye(cov.shape[-1], dtype=cov.dtype, device=cov.device)
        # Jitter is a fixed absolute variance in projected physical units.
        L, info = torch.linalg.cholesky_ex(cov+jitter*eye)
        if torch.any(info != 0):
            raise RuntimeError('Projected covariance is not SPD. Increase --cov-jitter or inspect GP numerics.')
        return L


class GaussianObjective:
    """Negative log posterior with fixed per-realization covariance factors.

    Objective is divided by N for optimization only; the final Hessian is
    multiplied by N to recover the unscaled Bayesian posterior precision.
    """
    def __init__(self, model, layout, x, y, chol, prior_precision, chunk_size):
        self.model, self.layout = model, layout
        self.x, self.y, self.chol = x, y, chol
        self.prior_precision = prior_precision
        self.chunk_size = chunk_size
        self.n = len(x)

    def chunks(self):
        for i in range(0, self.n, self.chunk_size):
            j = min(i+self.chunk_size, self.n)
            yield self.x[i:j], self.y[i:j], self.chol[i:j]

    def chunk_loss(self, w, x, y, L):
        residual = functional_forward(self.model,w,self.layout,x)-y
        z = torch.linalg.solve_triangular(L,residual.unsqueeze(-1),upper=False)
        # log det and Gaussian normalization are fixed and omitted here.
        return 0.5*z.square().sum()/self.n

    @torch.no_grad()
    def value(self,w):
        return sum(self.chunk_loss(w,*c) for c in self.chunks()) + 0.5*self.prior_precision*w.square().sum()/self.n

    def value_grad(self,w):
        w = w.detach().requires_grad_(True)
        loss, grad = w.new_zeros(()), torch.zeros_like(w)
        for c in self.chunks():
            local = self.chunk_loss(w,*c)
            grad += torch.autograd.grad(local,w)[0].detach()
            loss += local.detach()
        return loss+0.5*self.prior_precision*w.detach().square().sum()/self.n, grad+self.prior_precision*w.detach()/self.n

    def hvp(self,w,v):
        w = w.detach().requires_grad_(True)
        hv = torch.zeros_like(w)
        for c in self.chunks():
            g = torch.autograd.grad(self.chunk_loss(w,*c),w,create_graph=True)[0]
            hv += torch.autograd.grad(g@v,w)[0].detach()
        return hv+self.prior_precision*v/self.n


def train_lrsfn(model, obj, x_val, y_val, L_val, args):
    """Full-data LRSFN with cached curvature and Armijo line search.

    Validation is monitored but the final accepted iterate is retained for MAP.
    """
    w = torch.cat([p.detach().flatten() for p in model.parameters()]).clone()
    eig = vec = None
    history = []
    reason = 'iteration_limit'
    for epoch in range(1,args.epochs+1):
        loss, grad = obj.value_grad(w)
        norm = float(grad.norm())
        if not torch.isfinite(loss) or not torch.isfinite(grad).all():
            raise FloatingPointError('Nonfinite objective or gradient.')
        if norm <= args.grad_tol:
            reason = 'gradient_tolerance'; break
        if eig is None or (epoch-1)%args.hessian_update_every == 0:
            class Like:
                def hvp(self,w,v): return obj.hvp(w,v)-obj.prior_precision*v/obj.n
            eig,vec = randomized_hessian_subspace(Like(),w,args.lrsfn_rank,args.power_iter,args.oversampling,args.seed+epoch)
            obj.retained_basis=vec
        step = args.lr*lrsfn_direction(grad,eig,vec,args.damping+obj.prior_precision/obj.n,obj.prior_precision/obj.n)
        if args.trust_radius > 0:
            step *= min(1.,args.trust_radius/max(float(step.norm()),1e-30))
        for _ in range(args.max_backtracks+1):
            candidate = (w+step).detach()
            value = obj.value(candidate)
            if torch.isfinite(value) and value <= loss+1e-4*(grad@step):
                w = candidate; break
            step *= .5
        else:
            reason = 'line_search_failed'; break
        with torch.no_grad():
            residual = functional_forward(model,w,obj.layout,x_val)-y_val
            z = torch.linalg.solve_triangular(L_val,residual.unsqueeze(-1),upper=False)
            val = float(.5*(z.square().sum()+2*L_val.diagonal(dim1=-2,dim2=-1).log().sum()+residual.numel()*math.log(2*math.pi))/len(x_val))
        history.append(dict(epoch=epoch,objective=float(value),validation_nll=val,gradient_norm=norm,step_norm=float(step.norm())))
        if epoch == 1 or epoch%args.log_every == 0:
            LOG.info('LRSFN %d | objective %.5e | validation NLL %.5e | grad %.3e',epoch,value,val,norm)
    copy_flat_to_model(w,model,obj.layout)
    final_grad = float(obj.value_grad(w)[1].norm())
    if final_grad <= args.grad_tol:
        reason = 'gradient_tolerance'
    LOG.info('Termination: %s, final scaled gradient norm %.5e',reason,final_grad)
    return w,history,reason,final_grad


class RIBNO(torch.nn.Module):
    """Differentiable corrected MAP predictor, including the frozen GP mean."""
    def __init__(self, base, gp, gp_checkpoint, coordinates):
        super().__init__()
        self.base, self.gp, self.gp_checkpoint = base,gp,gp_checkpoint
        self.register_buffer('coordinates',coordinates)
        self.gp.requires_grad_(False)

    def forward(self,m):
        base = self.base(m)
        flat = m.reshape(-1,2,self.base.n_dof)
        means = [predict_field(self.gp,self.gp_checkpoint,p,self.coordinates,
                               full_covariance=False,include_noise=False)[0] for p in flat]
        return base+torch.stack(means).reshape(base.shape).to(base)

    def inadequacy_moments(self,m,full_covariance=False):
        """Latent GP moments for one physical parameter realization."""
        return predict_field(self.gp,self.gp_checkpoint,m,self.coordinates,
                             full_covariance=full_covariance,include_noise=False)


def load_ri_bno(path,gp_path=None,device='cpu'):
    """Load corrected predictor and final weight-posterior checkpoint."""
    path = Path(path)
    ckpt = torch.load(path,map_location=device,weights_only=True)
    gp,gc = load_gp(gp_path or path.parent/ckpt['gp_relative_path'],device)
    if not np.array_equal(ckpt['coordinates'].cpu().numpy(),np.asarray(gc['dof_coordinates'])):
        # Query order need not equal GP training order, but this script requires it.
        raise ValueError('GP and final model coordinates differ.')
    return RIBNO(TumorSurrogate(ckpt).to(device),gp,gc,ckpt['coordinates']).eval(),ckpt


def sample_weights(ckpt,n_samples,seed=0):
    """Draw from low-rank Laplace posterior without a dense weight covariance."""
    w,V,var = (ckpt[k] for k in ('map_flat','hessian_eigenvectors','laplace_covariance_eigenvalues'))
    gen = torch.Generator(device=w.device).manual_seed(seed)
    z = torch.randn(n_samples,len(w),device=w.device,dtype=w.dtype,generator=gen)
    z_r = z@V
    return w + (z-z_r@V.T)/math.sqrt(ckpt['background_precision']) + (z_r*var.sqrt())@V.T



@torch.no_grad()
def posterior_moments(model, checkpoint, parameter, n_samples=2500, seed=0):
    """MC latent predictive mean and marginal variance for one physical field.

    Independence of GP inadequacy and weights is the final likelihood assumption.
    No observation noise is added. Uses the saved Laplace covariance and avoids
    a dense nodal predictive covariance. MC variance uses the unbiased estimate.
    """
    if n_samples < 2:
        raise ValueError('At least two weight samples are required.')
    base = model.base
    m = torch.as_tensor(parameter, device=base.input_encoder.device,
                        dtype=base.input_encoder.dtype)
    if m.shape != (2, base.n_dof):
        raise ValueError('Expected one physical parameter field of shape (2,n_dof).')
    if base.log_inputs and torch.any(m <= 0):
        raise ValueError('Log-input model requires positive physical D,G.')
    encoded = (m.log() if base.log_inputs else m).flatten()
    xi = ((encoded-base.input_mean)@base.input_encoder.T).unsqueeze(0)
    weights = sample_weights(checkpoint,n_samples,seed).to(xi)
    count = 0
    mean = torch.zeros_like(base.output_mean_shift)
    m2 = torch.zeros_like(mean)
    for w in weights:
        c = functional_forward(base.network,w,checkpoint['parameter_layout'],xi).squeeze(0)
        field = c@base.output_decoder + base.output_mean_shift
        count += 1
        delta = field-mean
        mean += delta/count
        m2 += delta*(field-mean)
    gp_mean,gp_var = model.inadequacy_moments(m)
    weight_var = (m2/(count-1)).clamp_min(0.)
    return dict(mean=mean+gp_mean.to(mean),variance=weight_var+gp_var.to(mean),
                weight_variance=weight_var,gp_variance=gp_var.to(mean))


def run(args):
    import os
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    dtype = torch.float64  # Gaussian whitening and curvature are sensitive to precision.
    def t(x): return torch.as_tensor(x,dtype=dtype,device=device)
    out = Path(args.output_dir); out.mkdir(parents=True,exist_ok=True)
    path = out/'ri_bno_lrsfn_laplace.pt'
    if path.exists() and not args.overwrite: raise FileExistsError(path)
    physical,u,meta = load_dataset(args.data_file,'u_T',False)
    n_dof = u.shape[1]
    coords = meta.get('dof_coordinates',meta.get('coordinates'))
    if coords is None or np.asarray(coords).shape != (n_dof,2):
        raise ValueError('Final dataset must include CG1 DOF coordinates.')
    gp,gc = load_gp(args.gp_checkpoint,args.device)
    gp.requires_grad_(False)
    if not np.array_equal(coords,np.asarray(gc['dof_coordinates'])):
        raise ValueError('Final dataset must use the GP checkpoint DOF ordering; reorder explicitly.')
    total = args.n_train+args.n_validation+args.n_test
    if total>len(u): raise ValueError('Not enough final FE samples.')
    ids = np.random.default_rng(args.seed).permutation(len(u))[:total] if args.shuffle_split else np.arange(total)
    # Work in selected sample order; retain original IDs for reproducibility.
    physical,u = physical[ids],u[ids]
    tr,va,te = np.split(np.arange(total),[args.n_train,args.n_train+args.n_validation])
    if args.log_inputs and np.any(physical<=0): raise ValueError('Log inputs require positive D,G.')
    m = np.log(physical) if args.log_inputs else physical
    projection = GPProjection(gp,gc,coords,args.spatial_block_size)
    means = np.concatenate([projection.mean(p).cpu().numpy() for p in np.array_split(physical,max(1,math.ceil(total/args.gp_batch_size)))])
    corrected = u-means
    if args.input_basis:
        with np.load(args.input_basis,allow_pickle=False) as basis:
            coords=meta.get('dof_coordinates',meta.get('coordinates'))
            if 'dof_coordinates' in basis and not np.array_equal(basis['dof_coordinates'],coords): raise ValueError('AS basis DOF ordering mismatch.')
            if 'log_inputs' in basis and bool(basis['log_inputs'])!=args.log_inputs: raise ValueError('AS basis parameterization mismatch.')
            if 'training_indices' in basis and not np.array_equal(np.sort(basis['training_indices']),np.sort(ids[tr])): raise ValueError('AS basis was not built on this training split.')
            enc = np.asarray(basis['input_encoder'],dtype=np.float64)
            mean_m = np.asarray(basis['input_mean'],dtype=np.float64).reshape(-1)
        if enc.ndim!=2 or enc.shape[1]!=2*n_dof or mean_m.shape!=(2*n_dof,) or not np.isfinite(enc).all() or not np.isfinite(mean_m).all():
            raise ValueError('Invalid external input basis.')
    else:
        mean_m,enc,_,_ = fit_pod(m[tr],args.input_rank,args.energy)
    from bayesian_training import mass_pod, fit_evidence
    mean_u,E,decoder,energy = mass_pod(u[tr],args.output_rank,args.energy,meta)
    x=t((m-mean_m)@enc.T)
    width=[len(enc)]+[args.width]*args.depth+[len(E)]
    fit=fit_evidence(lambda:ResidualNetwork(width).to(device=device,dtype=dtype),x,t(decoder),t(corrected-mean_u),tr,va,args,projection,t(physical))
    model,w,layout,history,reason,grad_norm=(fit[k] for k in ('model','w','layout','history','reason','grad'))
    eig,V,precision=(fit[k] for k in ('eig','V','precision')); raw=eig+args.prior_precision
    args.data_std=fit['std']
    ckpt = dict(format_version=2,architecture="resnet",evidence_trials=fit["trials"],state_dict={k:v.detach().cpu() for k,v in model.state_dict().items()},width=width,
        input_mean=t(mean_m).cpu(),input_encoder=t(enc).cpu(),output_encoder=t(E).cpu(),output_decoder=t(decoder).cpu(),
        output_mean_shift=t(mean_u).cpu(),target='u_T',n_dof=n_dof,log_inputs=args.log_inputs,
        coordinates=t(coords).cpu(),input_names=['D','G'],map_flat=w.cpu(),parameter_layout=layout,
        hessian_eigenvalues_raw=raw.cpu(),likelihood_hessian_eigenvalues=eig.cpu(),hessian_eigenvectors=V.cpu(),
        laplace_curvature_eigenvalues=precision.cpu(),laplace_covariance_eigenvalues=precision.reciprocal().cpu(),
        prior_precision=args.prior_precision,background_precision=args.prior_precision,
        data_variance=args.data_std**2,cov_jitter=args.cov_jitter,
        gp_relative_path=os.path.relpath(Path(args.gp_checkpoint).resolve(),out.resolve()),
        train_indices=ids[tr].tolist(),validation_indices=ids[va].tolist(),test_indices=ids[te].tolist(),
        termination=reason,final_gradient_norm=grad_norm)
    torch.save(ckpt,path)
    with torch.no_grad():
        base = model(x[te]).cpu().numpy()@decoder+mean_u
    pred = base+means[te]
    true = u[te]
    relative = np.linalg.norm(pred-true,axis=1)/np.maximum(np.linalg.norm(true,axis=1),1e-12)
    variance = np.stack([predict_field(gp,gc,p.reshape(2,n_dof),coords,include_noise=False)[1].detach().cpu().numpy() for p in physical[te]])
    np.savez_compressed(out/'test_predictions.npz',inputs=physical[te].reshape(-1,2,n_dof),true=true,
        base_prediction=base,gp_mean=means[te],prediction=pred,gp_latent_variance=variance,relative_l2=relative,
        test_indices=ids[te],**meta)
    metrics = dict(mean_relative_l2=float(relative.mean()),rmse=float(np.sqrt(np.mean((pred-true)**2))),
        final_gradient_norm=grad_norm,termination=reason,iterations=len(history),negative_posterior_ritz_values=int((raw<=0).sum()),
        clipped_posterior_ritz_values=int((raw<args.posterior_floor).sum()))
    (out/'metrics.json').write_text(json.dumps(metrics,indent=2)+'\n')
    (out/'history.json').write_text(json.dumps(history,indent=2)+'\n')
    (out/'config.json').write_text(json.dumps(vars(args),indent=2,default=str)+'\n')
    if all(k in meta for k in ('mesh_coordinates','mesh_cells','vertex_to_dof')):
        if not np.allclose(coords[meta['vertex_to_dof']],meta['mesh_coordinates']): raise ValueError('Invalid vertex mapping.')
        for i in range(min(args.n_export,len(te))):
            export_vtu(out/f'sample_{i+1:03d}.vtu',meta,dict(true=true[i],base=base[i],gp_mean=means[te[i]],prediction=pred[i],error=pred[i]-true[i],gp_std=np.sqrt(np.maximum(variance[i],0))))
    if history:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,ax=plt.subplots(); ax.plot([h['epoch'] for h in history],[h['objective'] for h in history]); ax.set(xlabel='LRSFN iteration',ylabel='Negative log posterior / N (up to constants)'); fig.tight_layout(); fig.savefig(out/'loss_history.png',dpi=200); plt.close(fig)
    LOG.info('Test metrics: %s',metrics)
    return path


def parse_args(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-file',type=Path,default=Path('data/tumor_dataset_final.npz'))
    p.add_argument('--gp-checkpoint',type=Path,default=Path('gp_result/gp_inadequacy.pt'))
    p.add_argument('--output-dir',type=Path,default=Path('ri_bno_result/u_T'))
    p.add_argument('--input-basis',type=Path)
    p.add_argument('--device',default='cpu')
    p.add_argument('--log-inputs',action=argparse.BooleanOptionalAction,default=True)
    for name in ('shuffle-split','overwrite','fixed-data-std','allow-input-pod'): p.add_argument('--'+name,action='store_true')
    for name,default in dict(n_train=256,n_validation=0,n_test=100,input_rank=25,output_rank=25,width=50,depth=15,epochs=300,chunk_size=64,gp_batch_size=16,spatial_block_size=512,lrsfn_rank=30,power_iter=1,oversampling=5,hessian_update_every=5,hessian_rank=30,hessian_power_iter=3,max_backtracks=20,log_every=10,n_export=5,seed=0).items():
        p.add_argument('--'+name.replace('_','-'),type=int,default=default)
    for name,default in dict(energy=.99,lr=.05,damping=.01,complement_precision=1.,trust_radius=.1,prior_precision=1/.3**2,data_std=.01,cov_jitter=1e-12,posterior_floor=1e-6,grad_tol=1e-6).items():
        p.add_argument('--'+name.replace('_','-'),type=float,default=default)
    a=p.parse_args(argv)
    if not a.input_basis and not a.allow_input_pod: p.error("Supply --input-basis or explicitly allow the POD fallback.")
    nonnegative={'n_validation','power_iter','oversampling','hessian_power_iter','max_backtracks','n_export','seed','data_std','cov_jitter','trust_radius','grad_tol'}
    for k,v in vars(a).items():
        if isinstance(v,(int,float)) and not isinstance(v,bool) and (not math.isfinite(v) or v<0 or (v==0 and k not in nonnegative)):
            p.error(f'Invalid --{k.replace("_","-")}')
    if not 0<a.energy<=1: p.error('Energy must be in (0,1].')
    return a


if __name__=='__main__':
    logging.basicConfig(level=logging.INFO,format='%(asctime)s | %(levelname)s | %(message)s')
    run(parse_args())
