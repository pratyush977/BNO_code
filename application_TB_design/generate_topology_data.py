"""Generate six-field FE snapshots and reduced training data.

Builds a sensitivity-based active subspace for material inputs and
field-wise proper orthogonal decomposition bases for state outputs.
"""

import argparse
import json
import logging
import math
import time
from pathlib import Path

import dolfin as df
import hippylib as hp
import numpy as np

from mixture_model import FIELDS, MixtureModel, load_mesh, set_vector, settings

LOG = logging.getLogger(__name__)


def mass_action(M, V, a):
    x = df.Function(V).vector()
    y = x.copy()
    set_vector(x, a)
    M.mult(x, y)
    return y.get_local()


def mass_columns(M, V, X):
    if X.shape[1] == 0:
        return np.empty_like(X)
    return np.column_stack([mass_action(M, V, x) for x in X.T])


def eig_sorted(A):
    eigenvalues, vectors = np.linalg.eigh((A + A.T) / 2)
    order = np.argsort(eigenvalues)[::-1]
    return np.maximum(eigenvalues[order], 0.), vectors[:, order]


def rank_for(eigenvalues, cap, energy):
    if eigenvalues.size == 0 or eigenvalues[0] <= 0:
        return 0
    valid = np.count_nonzero(eigenvalues > 1e-12 * eigenvalues[0])
    cumulative = np.cumsum(eigenvalues) / eigenvalues.sum()
    return min(cap, valid, int(np.searchsorted(cumulative, energy) + 1))


def retained_energy(eigenvalues, rank):
    total = eigenvalues.sum()
    return float(eigenvalues[:rank].sum() / total) if total > 0 else 1.


def pod(X, M, V, cap, energy):
    """Mass-orthonormal POD using the method of snapshots (rows are samples).

    Returns a mean, decoder, encoder and covariance eigenvalues. Constant
    fields have a zero-dimensional latent representation and a mean decoder.
    The dense snapshot Gram matrix is N_train by N_train, never N_dof squared.
    """
    mean = X.mean(axis=0)
    S = (X - mean).T
    MS = mass_columns(M, V, S)
    eigenvalues, vectors = eig_sorted(S.T @ MS)
    rank = rank_for(eigenvalues, cap, energy)
    decoder = (S @ vectors[:, :rank]) / np.sqrt(eigenvalues[:rank])
    encoder = mass_columns(M, V, decoder).T
    return mean, decoder, encoder, eigenvalues / (len(X) - 1)


def relative_error(truth, reconstruction, mean, M, V):
    """Aggregate held-out centered relative L2 error in the FE mass metric."""
    numerator, denominator = 0., 0.
    for x, y in zip(truth, reconstruction):
        r, z = x - y, x - mean
        numerator += r @ mass_action(M, V, r)
        denominator += z @ mass_action(M, V, z)
    if denominator <= 0:
        return 0. if numerator <= 0 else float('inf')
    return float(np.sqrt(max(numerator, 0.) / denominator))


def prior_sampler(V, args, cfg):
    """Original bounded logistic transform of a 3D Matérn random field.

    The supplied standard deviation is the nominal isotropic, infinite-domain
    latent standard deviation; anisotropy and boundaries change the actual
    variance. Samples use the uniform nominal design d=0.5 (no random offsets).
    """
    nu = 0.5
    kappa = math.sqrt(8 * nu) / args.corr_len
    gamma = math.sqrt(math.gamma(nu)) / (
        (4 * math.pi)**0.75 * kappa**nu * args.latent_std
    )
    delta = kappa**2 * gamma
    theta = df.Constant(((1., 0., 0.), (0., args.anisotropy, 0.),
                         (0., 0., args.anisotropy)))
    prior = hp.BiLaplacianPrior(V, gamma, delta, Theta=theta, robin_bc=True)
    rng = hp.Random(seed=args.seed)
    noise = df.Vector(prior.R.mpi_comm())
    prior.init_vector(noise, 'noise')
    x = df.Vector(prior.R.mpi_comm())
    prior.init_vector(x, 0)

    def sample():
        rng.normal(1., noise)
        prior.sample(noise, x)
        kappa_s = np.log(cfg['phi_max']/(1-cfg['phi_max']))-np.log(cfg['phi_min']/(1-cfg['phi_min']))
        a = np.clip(kappa_s*x.get_local(), -35., 35.)
        return 1/(1+np.exp(-a))
    return sample


def active_subspace(model, X, U, output_bases, args, folder):
    """Empirical covariance-preconditioned AS with full-state adjoint probes.

    C is the sample covariance of physical fiber fractions. The inverse is
    understood on its range; no dense covariance or full Jacobian is formed.
    """
    rng = np.random.default_rng(args.seed+1)
    ns = min(args.n_as_samples,len(X)); ids=rng.choice(len(X),ns,replace=False)
    count=ns*args.as_probes; mean=X.mean(0)
    # Sample-space factor Xc / sqrt(N-1); evaluate G C G^T via G Xc^T.
    G=np.lib.format.open_memmap(folder/'as_dual_gradients.npy',mode='w+',dtype='float64',shape=(count,model.Vm.dim()))
    row=0
    for i in ids:
        model.set_linearization(X[i],U[i]); adj=model.adjoint_solver()
        for _ in range(args.as_probes):
            G[row]=adj(rng.choice([-1.,1.],size=model.W.dim())); row+=1
    G.flush()
    Xc=(np.asarray(X)-mean)/np.sqrt(len(X)-1)
    B=G@Xc.T/np.sqrt(count)
    ev,V=eig_sorted(B.T@B); r=rank_for(ev,args.n_input_bases,args.as_energy)
    if r==0: raise RuntimeError('Zero AS sensitivity.')
    V=V[:,:r]; D=Xc.T@V
    E=(V.T@B.T@G)/(ev[:r,None]*np.sqrt(count))
    if not np.allclose(E@D,np.eye(r),atol=1e-5,rtol=1e-5): raise RuntimeError('AS biorthogonality failure.')
    return mean,D,E,ev,np.ones(6),ids


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mesh', default='mesh_hole.xdmf')
    p.add_argument('--config', type=Path, help='JSON overrides for mixture_model.settings()')
    p.add_argument('--basis-data',type=Path,help='Reuse preliminary AS/POD bases for independent final training data')
    p.add_argument('--output', type=Path, default=Path('topology_data'))
    p.add_argument('--n_samples', type=int, default=512, help='Number of training snapshots')
    p.add_argument('--n_test', type=int, default=5)
    p.add_argument('--n_input_bases', type=int, default=25)
    p.add_argument('--n_output_bases', type=int, default=25, help='Joint POD rank cap')
    p.add_argument('--n_as_samples', type=int, default=10)
    p.add_argument('--as_probes', type=int, default=8, help='Random adjoint loads per AS sample')
    p.add_argument('--as_energy', type=float, default=1.0)
    p.add_argument('--pod_energy', type=float, default=1.0)
    p.add_argument('--corr_len', type=float, default=.3)
    p.add_argument('--latent_std', type=float, default=math.sqrt(.2))
    p.add_argument('--anisotropy', type=float, default=.01)
    p.add_argument('--offset_min', type=float, default=0.)
    p.add_argument('--offset_max', type=float, default=0.)
    p.add_argument('--seed', type=int, default=1234)
    p.add_argument('--n_export', type=int, default=5)
    p.add_argument('--check_adjoint', action='store_true', help='Test tangent/adjoint duality')
    args = p.parse_args()
    if (args.n_samples < 2 or min(args.n_test, args.n_input_bases, args.n_output_bases,
            args.n_as_samples, args.as_probes) < 1 or args.n_export < 0 or args.seed < 0
            or min(args.corr_len, args.latent_std, args.anisotropy) <= 0
            or not (0 < args.as_energy <= 1 and 0 < args.pod_energy <= 1)
            or args.offset_min != 0 or args.offset_max != 0):
        p.error('Invalid sampling or reduction arguments.')
    return args


def check_adjoint(model, seed):
    """Check w^T J dm = dm^T J^T w at the current FE solution."""
    rng = np.random.default_rng(seed)
    dm = rng.standard_normal(model.Vm.dim())
    w = rng.standard_normal(model.W.dim())
    tangent = model.tangent_solver()
    lhs = w @ tangent(dm)
    del tangent
    adjoint = model.adjoint_solver()
    rhs = dm @ adjoint(w)
    error = abs(lhs-rhs) / max(abs(lhs), abs(rhs), 1e-12)
    LOG.info('Tangent/adjoint relative duality discrepancy: %.3e', error)
    if not np.isfinite(error) or error > 1e-6:
        raise RuntimeError('Tangent/adjoint consistency check failed.')


def main():
    logging.basicConfig(level=logging.INFO, format='%(asctime)s | %(levelname)s | %(message)s')
    args = parse_args()
    if df.MPI.size(df.MPI.comm_world) != 1:
        raise RuntimeError('Run in serial.')
    cfg = settings()
    if args.config:
        with args.config.open() as f:
            overrides = json.load(f)
        if set(overrides) - set(cfg):
            raise ValueError(f'Unknown settings: {sorted(set(overrides)-set(cfg))}')
        cfg.update(overrides)
    out = args.output
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f'Output folder is not empty: {out}')
    out.mkdir(parents=True, exist_ok=True)
    model = MixtureModel(load_mesh(args.mesh), cfg)
    sampler = prior_sampler(model.Vm, args, cfg)
    df.File(str(out/'mesh.xml')) << model.mesh
    df.File(str(out/'boundaries.pvd')) << model.markers
    n, N = args.n_samples, args.n_samples + args.n_test
    X = np.lib.format.open_memmap(out/'parameter.npy', mode='w+', dtype='float64',
                                  shape=(N, model.Vm.dim()))
    U = np.lib.format.open_memmap(out/'state_mixed.npy', mode='w+', dtype='float64',
                                  shape=(N, model.W.dim()))
    qoi, times = np.empty((N, 2)), np.empty(N)
    for i in range(N):
        m = sampler()
        start = time.perf_counter()
        u = model.solve(m)
        times[i] = time.perf_counter() - start
        X[i], U[i], qoi[i] = m, u, model.qoi()
        X.flush()
        U.flush()
        if i < args.n_export:
            model.export(out/f'sample_{i:04d}', m, u)
        if i == 0 and args.check_adjoint:
            check_adjoint(model, args.seed+2)
        LOG.info('FE sample %d/%d | %.3fs | phi_f=[%.4f, %.4f]',
                 i+1, N, times[i], m.min(), m.max())

    # Fit all bases ONLY on training samples; test snapshots never enter AS/POD.
    result = dict(input_dof_coordinates=model.Vm.tabulate_dof_coordinates().reshape(-1, 3),
                  qoi_train=qoi[:n], qoi_test=qoi[n:], fe_seconds=times,
                  train_indices=np.arange(n), test_indices=np.arange(n, N),
                  constrained_mixed_dofs=model.constrained_dofs)
    if args.basis_data:
        base_meta=json.loads((args.basis_data/'settings.json').read_text())
        if not base_meta.get('joint_pod') or base_meta['model']!=cfg or int(base_meta['sampling']['seed'])==args.seed:
            raise ValueError('Require compatible joint basis data and an independent seed.')
        with np.load(args.basis_data/'reduced_data.npz',allow_pickle=False) as base:
            for key in ('input_dof_coordinates','constrained_mixed_dofs'):
                if not np.array_equal(result[key],base[key]): raise ValueError('Basis layout mismatch: '+key)
            r=base_meta['joint_pod_rank']; ranks=base_meta['pod_ranks']; slices=base_meta['output_slices']; energies=base_meta['pod_energy_retained']
            train=np.zeros((n,r)); test=np.zeros((args.n_test,r))
            for name,V,M,idx in zip(FIELDS,model.spaces,model.mass,model.maps):
                coords=V.tabulate_dof_coordinates().reshape(-1,3)
                if not np.array_equal(idx,base[name+'_mixed_dofs']) or not np.array_equal(coords,base[name+'_dof_coordinates']): raise ValueError('Basis field layout mismatch: '+name)
                Y,Yt=U[:n,idx],U[n:,idx]; mean,D,E=[base[name+'_'+key] for key in ('mean','decoder','encoder')]
                train+=(Y-mean)@E.T; test+=(Yt-mean)@E.T
                np.save(out/(name+'_train_full.npy'),Y); np.save(out/(name+'_test_full.npy'),Yt)
                for key in ('mean','decoder','encoder','eigenvalues','mixed_dofs','dof_coordinates'): result[name+'_'+key]=base[name+'_'+key]
            for name,V,M,idx in zip(FIELDS,model.spaces,model.mass,model.maps):
                result[name+'_train']=train; result[name+'_test']=test
                result[name+'_test_relative_l2']=relative_error(U[n:,idx],result[name+'_mean']+test@result[name+'_decoder'].T,result[name+'_mean'],M,V)
            for key in ('input_mean','input_decoder','input_encoder','input_eigenvalues','as_field_scales','as_sample_indices','joint_pod_metric_scales'): result[key]=base[key]
            mean,decoder,encoder,eigenvalues=[result['input_'+key] for key in ('mean','decoder','encoder','eigenvalues')]
            a,b=(X[:n]-mean)@encoder.T,(X[n:]-mean)@encoder.T
            result.update(m_train=a,m_test=b,u_train=train,u_test=test,input_test_relative_l2=relative_error(X[n:],mean+b@decoder.T,mean,model.Mm,model.Vm))
        np.savez(out/'reduced_data.npz',**result)
    else:
        # One joint POD basis; use a block L2 metric scaled by training-field RMS
        # to balance temperatures, pressure and displacement in SI units.
        bases=[]; ranks={}; slices={}; energies={}; gram=np.zeros((n,n)); means=[]; scales=[]
        for name,V,M,idx in zip(FIELDS,model.spaces,model.mass,model.maps):
            Y=U[:n,idx]; mean=Y.mean(0); S=(Y-mean).T
            MS=mass_columns(M,V,S); G=S.T@MS
            scale=max(float(np.trace(G)/(n-1)),1e-30)
            gram+=G/scale; means.append(mean); scales.append(scale)
        eig,Z=eig_sorted(gram); r=rank_for(eig,args.n_output_bases,args.pod_energy)
        if r==0: raise RuntimeError('Zero joint POD rank.')
        # Joint coefficient is sum of block encoders applied to centered fields.
        train=np.zeros((n,r)); test=np.zeros((args.n_test,r))
        for name,V,M,idx,mean,scale in zip(FIELDS,model.spaces,model.mass,model.maps,means,scales):
            Y,Yt=U[:n,idx],U[n:,idx]
            D=(Y-mean).T@Z[:,:r]/np.sqrt(eig[:r]); E=mass_columns(M,V,D).T/scale
            train+=(Y-mean)@E.T; test+=(Yt-mean)@E.T
            bases.append((mean,D,E,eig/(n-1))); ranks[name]=r; slices[name]=[0,r]; energies[name]=retained_energy(eig,r)
            result.update({name+'_mean':mean,name+'_decoder':D,name+'_encoder':E,name+'_eigenvalues':eig/(n-1),name+'_mixed_dofs':idx,name+'_dof_coordinates':V.tabulate_dof_coordinates().reshape(-1,3)})
            np.save(out/(name+'_train_full.npy'),Y); np.save(out/(name+'_test_full.npy'),Yt)
        for name,V,M,idx,(mean,D,E,_) in zip(FIELDS,model.spaces,model.mass,model.maps,bases):
            result[name+'_train']=train; result[name+'_test']=test
            result[name+'_test_relative_l2']=relative_error(U[n:,idx],mean+test@D.T,mean,M,V)
        result['joint_pod_metric_scales']=np.array(scales)
        mean, decoder, encoder, eigenvalues, scales, indices = active_subspace(
            model, X[:n], U[:n], bases, args, out)
        a, b = (X[:n]-mean) @ encoder.T, (X[n:]-mean) @ encoder.T
        error = relative_error(X[n:], mean+b @ decoder.T, mean, model.Mm, model.Vm)
        LOG.info('AS input held-out centered relative L2=%.4g', error)
        result.update(input_mean=mean, input_decoder=decoder, input_encoder=encoder,
                      input_eigenvalues=eigenvalues, input_test_relative_l2=error,
                      as_field_scales=scales, as_sample_indices=indices,
                      m_train=a, m_test=b, u_train=train, u_test=test)
        np.savez(out/'reduced_data.npz', **result)
    sampling = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    metadata = dict(model=cfg, sampling=sampling, field_order=list(FIELDS),
                    pod_ranks=ranks, pod_energy_retained=energies, output_slices=slices,
                    as_rank=decoder.shape[1], as_energy_retained=retained_energy(eigenvalues, decoder.shape[1]),
                    n_train=n, n_test=args.n_test,
                    qoi_order=['integral_q_z_squared', 'p6_mean_von_Mises_MPa'],
                    as_method='randomized full-state adjoint, empirical input covariance', basis_source=str(args.basis_data) if args.basis_data else 'self', joint_pod=True, joint_pod_rank=r,
                    parameter='physical fiber volume fraction',
                    boundary_condition='displacement-controlled holes',
                    complete=True)
    with (out/'settings.json').open('w') as f:
        json.dump(metadata, f, indent=2, allow_nan=False)
    LOG.info('Saved dataset: %s', out)


if __name__ == '__main__':
    main()
