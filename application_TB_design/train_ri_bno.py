"""Train the residual-informed Bayesian neural operator.

Uses a full-nodal Gaussian likelihood with fixed GP inadequacy statistics,
with LRSFN optimization and a low-rank Laplace approximation.
"""
from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np
import torch

from bno_train import (
    BayesianNeuralOperator, FlatNetwork, LaplacePosterior, LatentResNet,
    LRSFN, LRSFNConfig, Normalizer, PosteriorObjective,
)
from train_bno import read_data, save_json, sha256, metrics
from train_gp_inadequacy import GPInadequacy, FIELDS

LOG = logging.getLogger(__name__)


def gp_fingerprint(directory):
    """Fingerprint all artifacts that determine GP inference."""
    root = Path(directory)
    return {p.name: sha256(p) for p in sorted(root.iterdir())
            if p.suffix == '.pt' or p.name in ('layout.npz', 'settings.json')}


def verify_layout(gp, basis_path):
    expected = gp.metadata.get('source_metadata', {}).get('reduction_sha256')
    if expected is not None and expected != sha256(basis_path):
        raise ValueError('GP was trained using a different reduction artifact.')
    with np.load(basis_path, allow_pickle=False) as data:
        keys = ['input_mean', 'input_encoder', 'input_dof_coordinates']
        for field in FIELDS:
            keys.extend((field+'_dof_coordinates', field+'_mixed_dofs'))
        for k in keys:
            if k not in gp.layout or not np.array_equal(data[k], gp.layout[k]):
                raise ValueError(f'GP/FE reduction mismatch: {k}')
        for f in FIELDS:
            mask = np.isin(data[f+'_mixed_dofs'], data['constrained_mixed_dofs'])
            if not np.array_equal(mask, gp.layout[f+'_constrained_mask']):
                raise ValueError(f'GP boundary mask mismatch: {f}')


def final_data(basis_dir, solution_dir):
    """Use original reduced data or project independent FE snapshots onto fixed bases.

    A separate solution directory follows generate_topology_data.py's output
    format. Its own AS and POD bases are ignored.
    """
    path, arrays, slices = read_data(basis_dir)
    if solution_dir.resolve() == basis_dir.resolve():
        raise ValueError("Dpre and Dfit must be independent datasets")
    new_path, _, _ = read_data(solution_dir)
    original = json.loads((basis_dir/'settings.json').read_text())
    new = json.loads((solution_dir/'settings.json').read_text())
    if original['sampling']['seed']==new['sampling']['seed']:
        raise ValueError('Dpre and Dfit require distinct random seeds')
    if original['model'] != new['model']:
        raise ValueError('Final data must use the same physical model and boundary conditions.')
    with np.load(path, allow_pickle=False) as base, np.load(new_path, allow_pickle=False) as other:
        for k in ('input_dof_coordinates', 'constrained_mixed_dofs',
                  *(f+s for f in FIELDS for s in ('_dof_coordinates', '_mixed_dofs'))):
            if not np.array_equal(base[k], other[k]):
                raise ValueError(f'Final FE layout mismatch: {k}')
        params = np.load(solution_dir/'parameter.npy', mmap_mode='r')
        input_mean, input_encoder = base['input_mean'], base['input_encoder']
        result = []
        for split in ('train', 'test'):
            ids = other[split+'_indices']
            X = np.stack([(params[int(i)]-input_mean) @ input_encoder.T
                          for i in ids])
            cols = []
            for f in FIELDS:
                Y = np.load(solution_dir/f'{f}_{split}_full.npy', mmap_mode='r')
                mean, encoder = base[f+'_mean'], base[f+'_encoder']
                if Y.shape != (len(ids), len(mean)):
                    raise ValueError(f'Invalid final snapshot shape: {f}/{split}')
                cols.append(np.stack([(row-mean) @ encoder.T for row in Y])
                            if slices[f][1]>slices[f][0] else np.empty((len(ids),0)))
            result.extend((X, np.sum(cols,axis=0) if original.get("joint_pod") else np.concatenate(cols, axis=1)))
        if not all(np.isfinite(a).all() for a in result):
            raise ValueError('Nonfinite final data.')
    return path, result, slices


class InadequacyObjective(PosteriorObjective):
    """Heteroscedastic Gaussian objective in standardized POD coordinates.

    Factors are lower Cholesky roots of fixed per-sample, per-field covariance
    blocks. Inherits exact likelihood Hessian-vector products from vBNO.
    """
    def __init__(self, model, x, y, correction, factors, prior_precision):
        self.model, self.x, self.y = model, x, y
        self.correction, self.factors, self.gamma = correction, factors, prior_precision

    def likelihood(self, w):
        r = self.model(w, self.x) + self.correction - self.y
        loss = r.new_zeros(())
        for a, b, L in self.factors:
            if b > a:
                z = torch.linalg.solve_triangular(L, r[:, a:b, None], upper=False)
                loss = loss + .5*z.square().sum()
        return loss


@torch.no_grad()
def precompute(gp, X, basis_path, slices, ynorm, args, split, out):
    """Cache unstandardized GP means and standardized covariance Cholesky roots.

    Keep only reduced covariance blocks, never a dense FE covariance matrix.
    """
    mu = torch.zeros((len(X), len(ynorm.mean)), device=X.device, dtype=X.dtype)
    factors = []
    marginal_variance = torch.zeros_like(mu)
    report = {}
    # All six field blocks contribute to the same joint POD coordinates.
    with np.load(basis_path,allow_pickle=False) as data:
        enc={f:torch.as_tensor(data[f+'_encoder'],device=X.device,dtype=X.dtype) for f in slices}
    r=len(ynorm.mean); L=torch.empty((len(X),r,r),device=X.device,dtype=X.dtype)
    eye=torch.eye(r,device=X.device,dtype=X.dtype)
    raw_cov=torch.empty_like(L)
    for i,xi in enumerate(X):
        C=torch.zeros((r,r),device=X.device,dtype=X.dtype)
        for field,(a,b) in slices.items():
            if a==b: continue
            m,c=gp.projected_moments(field,xi,enc[field],chunk=args.gp_chunk,exact=args.exact_covariance,include_noise=False)
            mu[i,a:b]+=m; C[a:b,a:b]+=c
        C=(C+C.T)*.5; marginal_variance[i]=C.diagonal().clamp_min(0)
        C=C/ynorm.scale[:,None]/ynorm.scale[None,:]
        low=float(torch.linalg.eigvalsh(C)[0]); shift=max(0.,-low)+args.cov_jitter
        if low < -1e-8*max(1.,float(C.abs().max())): raise ValueError('Indefinite projected GP covariance')
        raw_cov[i]=C+shift*eye
        L[i]=torch.linalg.cholesky(raw_cov[i]+args.noise_std**2*eye)
    factors.append((0,r,L))
    np.save(out/f'{split}_joint_covariance_standardized.npy',raw_cov.cpu().numpy())
    report['joint']={'independent_field_GPs':True}
    np.save(out/f'{split}_gp_mean.npy', mu.cpu().numpy())
    save_json(out/f'{split}_covariance_diagnostics.json', report)
    np.save(out/f'{split}_gp_variance.npy', marginal_variance.cpu().numpy())
    return mu, factors, marginal_variance


class ResidualInformedBNO:
    """Differentiable physical prediction: new neural operator + frozen GP mean.

    The base checkpoint alone predicts the uncorrected operator, not RI-BNO.
    For a weight realization pass `weights`; GP uncertainty is separate.
    """
    def __init__(self, base, gp):
        self.base, self.gp = base, gp
        self.posterior = base.posterior
        self.device, self.dtype = base.device, base.dtype

    @classmethod
    def load(cls, checkpoint, data_path, gp_directory, device='cpu'):
        obj = torch.load(checkpoint, map_location='cpu', weights_only=True)
        if obj.get('model_type') != 'ri_bno':
            raise ValueError('Expected an RI-BNO checkpoint.')
        if obj['gp_fingerprint'] != gp_fingerprint(gp_directory):
            raise ValueError('GP artifacts differ from those used for RI-BNO training.')
        base = BayesianNeuralOperator.load(checkpoint, data_path, device)
        gp = GPInadequacy(gp_directory, device=device, dtype=base.dtype)
        verify_layout(gp, Path(data_path))
        return cls(base, gp)

    def predict_fields(self, m, weights=None, chunk=4096):
        """One material field; differentiable corrected conditional mean."""
        m = torch.as_tensor(m, device=self.device, dtype=self.dtype)
        xi = self.base.encode(m)
        prediction = self.base.decode(self.base.predict_latent(xi, weights))
        return {f: prediction[f]+self.gp.field_moments(f, xi, chunk=chunk)['mean']
                for f in FIELDS}

    def conditional_moments(self, m, weights=None, chunk=4096):
        """Physical conditional mean/latent GP marginal variance at fixed weights."""
        m = torch.as_tensor(m, device=self.device, dtype=self.dtype)
        xi = self.base.encode(m)
        pred = self.base.decode(self.base.predict_latent(xi, weights))
        result = {}
        for f in FIELDS:
            g = self.gp.field_moments(f, xi, chunk=chunk)
            result[f] = dict(mean=pred[f]+g['mean'], variance=g['variance'])
        return result


def export_fields(base, gp, solution_dir, basis_path, xt, yt, raw_map, raw_draws, args):
    """Export full GP correction (including components outside the POD space).

    Pointwise total variance = weight predictive variance + latent GP variance.
    Samples independent GP and weight draws; intervals are empirical quantiles.
    """
    root = args.output
    n = min(args.n_export, len(xt))
    reports = {}
    with np.load(solution_dir/'reduced_data.npz', allow_pickle=False) as data:
        ids = data['test_indices'][:n]
    params = np.load(solution_dir/'parameter.npy', mmap_mode='r')
    for i in range(n):
        folder = root/f'test_{i:04d}'
        folder.mkdir()
        np.save(folder/'parameter.npy', params[int(ids[i])])
        reports[str(i)] = {}
        for field, (a,b) in base.slices.items():
            with torch.no_grad():
                g = gp.field_moments(field, xt[i], chunk=args.gp_chunk,return_factors=True)
            gm, gv = (g[k].cpu().numpy() for k in ('mean', 'variance'))
            mean = base.basis(field+'_mean').cpu().numpy()
            D = base.basis(field+'_decoder').cpu().numpy()
            truth = np.load(solution_dir/f'{field}_test_full.npy', mmap_mode='r')[i]
            arrays = {k: np.empty(len(mean)) for k in ('map', 'mean', 'std', 'weight_std',
                       'gp_mean', 'gp_std', 'lower95', 'upper95', 'uncorrected_map', 'pod_reference')}
            rng=np.random.default_rng(args.seed+1000+10*i+FIELDS.index(field))
            factor_draws=[]
            for ids,B in g['factors']:
                factor_draws.append((ids.cpu().numpy(),B.cpu().numpy(),rng.standard_normal((len(raw_draws),B.shape[1]))))
            diagonal=g['diagonal'].cpu().numpy()
            for start in range(0,len(mean),args.gp_chunk):
                s = slice(start,min(start+args.gp_chunk,len(mean)))
                draws = mean[s]+raw_draws[:, i, a:b]@D[s].T
                uncorrected = mean[s]+raw_map[i,a:b]@D[s].T
                weight_var = draws.var(0,ddof=1)
                correction=gm[s]+rng.standard_normal(draws.shape)*np.sqrt(np.maximum(diagonal[s],0.))
                for ids,B,noise in factor_draws:
                    mask=(ids>=s.start)&(ids<s.stop)
                    correction[:,ids[mask]-s.start]+=noise@B[mask].T
                combined=draws+correction
                std=combined.std(0,ddof=1); mu=combined.mean(0)
                lower,upper=np.quantile(combined,[.025,.975],axis=0)
                values = dict(map=uncorrected+gm[s], mean=mu, std=std,
                              weight_std=np.sqrt(weight_var), gp_mean=gm[s],
                              gp_std=np.sqrt(np.maximum(gv[s],0.)), lower95=lower,
                              upper95=upper, uncorrected_map=uncorrected,
                              pod_reference=mean[s]+yt[i,a:b]@D[s].T)
                for k,v in values.items(): arrays[k][s]=v
            for k,v in arrays.items(): np.save(folder/f'{field}_{k}.npy',v)
            np.save(folder/f'{field}_truth.npy',truth)
            reports[str(i)][field] = dict(map=metrics(truth, arrays['map']),
                mean=metrics(truth, arrays['mean']),
                picp=float(np.mean((truth>=arrays['lower95'])&(truth<=arrays['upper95']))),
                mpiw=float(np.mean(arrays['upper95']-arrays['lower95'])))
    save_json(root/'full_field_metrics.json', reports)
    if args.export_pvd and n:
        from train_bno import export_pvd
        export_pvd(solution_dir, root, basis_path, n)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, default=Path('topology_data'), help='Original fixed AS/POD dataset')
    p.add_argument('--final-data', type=Path, required=True, help='Independent FE dataset; projected onto original bases')
    p.add_argument('--gp', type=Path, default=Path('gp_results'))
    p.add_argument('--output', type=Path, default=Path('ri_bno_results'))
    for k,v in dict(width=100,depth=9,rank=30,laplace_rank=30,oversample=10,power=1,
                    max_iter=200,n_draws=2500,n_export=5,gp_chunk=2048,threads=4,
                    seed=2468,log_every=25).items():
        p.add_argument('--'+k.replace('_','-'), '--'+k, dest=k, type=int, default=v) if '_' in k else p.add_argument('--'+k,type=int,default=v)
    for k,v in dict(prior_precision=1/.3**2,damping=1.,grad_rtol=1e-5,grad_atol=1e-6,
                    noise_std=.1,cov_jitter=1e-6,precision_floor_ratio=.01).items():
        p.add_argument('--'+k.replace('_','-'), '--'+k, dest=k, type=float, default=v) if '_' in k else p.add_argument('--'+k,type=float,default=v)
    p.add_argument('--device',default='cpu')
    p.add_argument('--evidence-steps',type=int,default=3)
    p.add_argument('--evidence-draws',type=int,default=16)
    p.add_argument('--exact-nodal-covariance',action='store_true',help='Exact GP covariance for small FE spaces only')
    p.add_argument('--exact-covariance',action='store_true')
    p.add_argument('--laplace-policy',choices=('floor','error'),default='floor')
    p.add_argument('--require-convergence',action='store_true')
    p.add_argument('--export-pvd',action='store_true')
    a=p.parse_args()
    if a.evidence_steps<0 or a.evidence_draws<2 or a.noise_std<=0: p.error("Invalid evidence settings or initial noise")
    if (min(a.width,a.rank,a.laplace_rank,a.max_iter,a.gp_chunk,a.threads,a.log_every)<1 or a.n_draws<2
        or min(a.depth,a.oversample,a.power,a.n_export,a.seed)<0 or not np.isfinite(a.noise_std) or a.noise_std<0
        or not all(np.isfinite(v) and v>0 for v in (a.prior_precision,a.damping,a.grad_rtol,a.grad_atol,a.cov_jitter))
        or not 0<a.precision_floor_ratio<=1): p.error('Invalid training arguments.')
    return a


def main():
    args = parse_args()
    logging.basicConfig(level=logging.INFO,format='%(asctime)s | %(levelname)s | %(message)s')
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    device=torch.device(args.device)
    if device.type not in ('cpu','cuda'): raise ValueError('Use cpu or cuda.')
    generator=torch.Generator(device=device).manual_seed(args.seed+1)
    solution_dir=args.final_data or args.data
    path, arrays, slices=final_data(args.data,solution_dir)
    gp=GPInadequacy(args.gp,device=device,dtype=torch.float64)
    verify_layout(gp,path)
    error_meta=gp.metadata.get('source_metadata',{})
    fit_meta=json.loads((solution_dir/'settings.json').read_text())
    err_seed=error_meta.get('sampling',{}).get('seed',error_meta.get('seed'))
    if err_seed is not None and int(err_seed)==int(fit_meta['sampling']['seed']):
        raise ValueError('Dfit and residual observations require distinct seeds')
    fingerprint=gp_fingerprint(args.gp)
    out=args.output
    if out.exists() and any(out.iterdir()): raise FileExistsError(f'Output directory not empty: {out}')
    out.mkdir(parents=True,exist_ok=True)
    run=dict(arguments={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
             complete=False, covariance='exact' if args.exact_covariance else 'diagonal conditional + inducing factor',
             gp_observation_noise_included=False, full_field_intervals='Monte Carlo pointwise quantiles', nodal_likelihood=True, exact_nodal_covariance=args.exact_nodal_covariance,
             same_solution_dataset=solution_dir.resolve()==args.data.resolve(),
             reduction_sha256=sha256(path),gp_fingerprint=fingerprint)
    save_json(out/'run_settings.json',run)
    x,y,xt,yt=[torch.as_tensor(a,device=device,dtype=torch.float64) for a in arrays]
    xnorm,ynorm=Normalizer.fit(x),Normalizer.fit(y)
    cache=out/'gp_cache'; cache.mkdir()
    mu,factors,_=precompute(gp,x,path,slices,ynorm,args,'train',cache)
    mut,ft,gpvar=precompute(gp,xt,path,slices,ynorm,args,'test',cache)
    del ft
    architecture=dict(n_input=x.shape[1],n_output=y.shape[1],width=args.width,depth=args.depth)
    network=FlatNetwork(LatentResNet(**architecture).to(device=device,dtype=x.dtype))
    network.net.eval()
    from nodal_likelihood import NodalData,fit_evidence
    nodal=NodalData(path,solution_dir,slices,x,ynorm,gp,args.gp_chunk,args.exact_nodal_covariance)
    del factors
    cfg=LRSFNConfig(max_iter=args.max_iter,rank=args.rank,oversample=args.oversample,power=args.power,
                    damping=args.damping,grad_rtol=args.grad_rtol,grad_atol=args.grad_atol)
    t=time.perf_counter()
    w,history,status,lap,stats,evidence=fit_evidence(network,xnorm.encode(x),nodal,args,cfg,generator)
    save_json(out/'evidence_history.json',evidence)
    save_json(out/'data_noise_scales.json',nodal.scales)
    status['seconds']=time.perf_counter()-t
    save_json(out/'training_history.json',history); save_json(out/'map_status.json',status)
    if not status['converged']:
        LOG.warning('MAP tolerance not reached: %s',status['reason'])
        if args.require_convergence: raise RuntimeError('MAP convergence required.')
    
    save_json(out/'laplace_status.json',stats)
    checkpoint=dict(format_version=1,model_type='ri_bno',architecture=architecture,
        parameter_names=[name for name,_,_ in network.spec],w_map=w.cpu(),laplace_vectors=lap.vectors.cpu(),
        likelihood_eigenvalues=lap.likelihood_eigenvalues.cpu(),precision_eigenvalues=lap.precision_eigenvalues.cpu(),
        prior_precision=args.prior_precision,noise_std=args.noise_std,cov_jitter=args.cov_jitter,
        x_mean=xnorm.mean.cpu(),x_scale=xnorm.scale.cpu(),y_mean=ynorm.mean.cpu(),y_scale=ynorm.scale.cpu(),
        output_slices=slices,data_sha256=sha256(path),gp_fingerprint=fingerprint,map_status=status,laplace_status=stats,
        exact_covariance=args.exact_covariance)
    torch.save(checkpoint,out/'ri_bno_checkpoint.pt')
    base=BayesianNeuralOperator(network,lap,xnorm,ynorm,slices,path)
    with torch.no_grad():
        raw_map=base.predict_latent(xt).cpu().numpy()
        raw_draws=np.lib.format.open_memmap(out/'posterior_operator_latent_draws.npy',mode='w+',dtype='float64',
                                           shape=(args.n_draws,len(xt),y.shape[1]))
        for i in range(args.n_draws): raw_draws[i]=base.predict_latent(xt,lap.sample(generator)).cpu().numpy()
        raw_draws.flush()
        if not np.isfinite(raw_draws).all(): raise FloatingPointError('Nonfinite posterior weight predictions.')
        corrected_map=raw_map+mut.cpu().numpy(); corrected_mean=raw_draws.mean(0)+mut.cpu().numpy()
        wvar=raw_draws.var(0,ddof=1); gvar=gpvar.cpu().numpy(); total=np.sqrt(wvar+gvar)
        truth=yt.cpu().numpy()
        np.savez(out/'latent_predictions.npz',truth=truth,operator_map=raw_map,map=corrected_map,mean=corrected_mean,
                 gp_mean=mut.cpu().numpy(),gp_variance=gvar,weight_variance=wvar,std=total,
                 lower95=corrected_mean-1.96*total,upper95=corrected_mean+1.96*total)
    result={f:dict(map=metrics(truth[:,a:b],corrected_map[:,a:b]),mean=metrics(truth[:,a:b],corrected_mean[:,a:b]))
            for f,(a,b) in slices.items()}
    save_json(out/'metrics.json',result)
    export_fields(base,gp,solution_dir,path,xt,truth,raw_map,raw_draws,args)
    run['estimated_noise_std']=args.noise_std
    run['complete']=True; save_json(out/'run_settings.json',run)
    LOG.info('Finished RI-BNO training: %s',out)


if __name__=='__main__':
    main()
