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
    variance. Random offsets diversify overall material allocations.
    """
    nu = 0.5
    kappa = math.sqrt(8 * nu) / args.corr_len
    gamma = math.sqrt(math.gamma(nu)) / (
        (4 * math.pi)**0.75 * kappa**nu * args.latent_std
    )
    delta = kappa**2 * gamma
    theta = df.Constant(((1., 0., 0.), (0., args.anisotropy, 0.),
                         (0., 0., args.anisotropy)))
    prior = hp.BiLaplacianPrior(V, gamma, delta, Theta=theta, robin_bc=False)
    rng = hp.Random(seed=args.seed)
    rng_np = np.random.default_rng(args.seed)
    noise = df.Vector(prior.R.mpi_comm())
    prior.init_vector(noise, 'noise')
    x = df.Vector(prior.R.mpi_comm())
    prior.init_vector(x, 0)

    def sample():
        rng.normal(1., noise)
        prior.sample(noise, x)
        center = rng_np.uniform(args.offset_min, args.offset_max)
        a = np.clip(x.get_local() + center, -40., 40.)
        return cfg['phi_min'] + (cfg['phi_max'] - cfg['phi_min']) / (1 + np.exp(-a))
    return sample


def active_subspace(model, X, U, output_bases, args, folder):
    """Randomized, output-POD-projected sensitivity-based active subspace.

    For F(m) = concatenated scaled POD coefficients, estimate
        H = E[D F(m)^T D F(m)]
    using independent Rademacher output probes and PDE adjoints. Solve
        H psi = lambda M_m psi,  psi_i^T M_m psi_j = delta_ij.
    The low-rank Gram construction uses dual gradient and Riesz snapshots;
    it does not assemble H or the complete parameter-to-state Jacobian.
    """
    rng = np.random.default_rng(args.seed + 1)
    ns = min(args.n_as_samples, len(X))
    indices = rng.choice(len(X), ns, replace=False)
    nprobe = args.as_probes
    count = ns * nprobe
    # Equalize the units of different fields by normalizing their centered
    # training L2 variation. Exclude fields that have no retained POD modes.
    ranks = [b[1].shape[1] for b in output_bases]
    variances = np.array([b[3].sum() for b in output_bases])
    scales = np.where(np.array(ranks) > 0, np.sqrt(np.maximum(variances, 1e-300)), 1.)
    if sum(ranks) == 0:
        raise RuntimeError('All output fields are constant; AS is undefined.')
    if count < args.n_input_bases:
        LOG.warning('Only %d adjoint probes for requested input rank %d.',
                    count, args.n_input_bases)
    # Store gradient snapshots on disk; the Gram matrix is only count x count.
    dual = np.lib.format.open_memmap(folder/'as_dual_gradients.npy', mode='w+',
                                      dtype='float64', shape=(count, model.Vm.dim()))
    riesz = np.lib.format.open_memmap(folder/'as_riesz_gradients.npy', mode='w+',
                                       dtype='float64', shape=dual.shape)
    mass_solver = df.PETScKrylovSolver('cg', 'jacobi')
    mass_solver.set_operator(model.Mm)
    mass_solver.parameters['relative_tolerance'] = 1e-11
    mass_solver.parameters['absolute_tolerance'] = 1e-14
    mass_solver.parameters['maximum_iterations'] = 2000
    mass_solver.parameters['error_on_nonconvergence'] = True
    g, v = model.m.vector().copy(), model.m.vector().copy()
    row = 0
    for j, i in enumerate(indices):
        model.set_linearization(X[i], U[i])
        adjoint = model.adjoint_solver()
        for _ in range(nprobe):
            w = np.zeros(model.W.dim())
            for idx, basis, scale in zip(model.maps, output_bases, scales):
                encoder = basis[2]
                signs = rng.choice([-1., 1.], size=encoder.shape[0])
                w[idx] = signs @ encoder / scale
            dual[row] = adjoint(w)
            set_vector(g, dual[row])
            v.zero()
            mass_solver.solve(v, g)
            riesz[row] = v.get_local()
            if not np.isfinite(dual[row]).all() or not np.isfinite(riesz[row]).all():
                raise RuntimeError('Nonfinite active-subspace gradient.')
            row += 1
        dual.flush()
        riesz.flush()
        LOG.info('AS linearization %d/%d | %d probes', j+1, ns, nprobe)
        del adjoint
    eigenvalues, vectors = eig_sorted((dual @ riesz.T) / count)
    rank = rank_for(eigenvalues, args.n_input_bases, args.as_energy)
    if rank == 0:
        raise RuntimeError('Zero estimated parameter-to-state sensitivity.')
    factor = vectors[:, :rank] / np.sqrt(count * eigenvalues[:rank])
    decoder = riesz.T @ factor
    encoder = (dual.T @ factor).T
    # M-orthonormality: encoder approximates decoder.T @ M_m.
    if not np.allclose(encoder @ decoder, np.eye(rank), atol=1e-6, rtol=1e-6):
        raise RuntimeError('AS mass orthogonality check failed.')
    LOG.info('AS rank %d | retained sensitivity energy %.6f',
             rank, retained_energy(eigenvalues, rank))
    return X.mean(axis=0), decoder, encoder, eigenvalues, scales, indices


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mesh', default='mesh_hole.xdmf')
    p.add_argument('--config', type=Path, help='JSON overrides for mixture_model.settings()')
    p.add_argument('--output', type=Path, default=Path('topology_data'))
    p.add_argument('--n_samples', type=int, default=20, help='Number of training snapshots')
    p.add_argument('--n_test', type=int, default=5)
    p.add_argument('--n_input_bases', type=int, default=10)
    p.add_argument('--n_output_bases', type=int, default=20, help='POD rank cap per field')
    p.add_argument('--n_as_samples', type=int, default=10)
    p.add_argument('--as_probes', type=int, default=8, help='Random adjoint loads per AS sample')
    p.add_argument('--as_energy', type=float, default=.99)
    p.add_argument('--pod_energy', type=float, default=.99)
    p.add_argument('--corr_len', type=float, default=.1)
    p.add_argument('--latent_std', type=float, default=.5)
    p.add_argument('--anisotropy', type=float, default=.01)
    p.add_argument('--offset_min', type=float, default=-3.)
    p.add_argument('--offset_max', type=float, default=3.)
    p.add_argument('--seed', type=int, default=1234)
    p.add_argument('--n_export', type=int, default=5)
    p.add_argument('--check_adjoint', action='store_true', help='Test tangent/adjoint duality')
    args = p.parse_args()
    if (args.n_samples < 2 or min(args.n_test, args.n_input_bases, args.n_output_bases,
            args.n_as_samples, args.as_probes) < 1 or args.n_export < 0 or args.seed < 0
            or min(args.corr_len, args.latent_std, args.anisotropy) <= 0
            or not (0 < args.as_energy <= 1 and 0 < args.pod_energy <= 1)
            or args.offset_min > args.offset_max):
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
    bases, train, test = [], [], []
    ranks, slices, energies = {}, {}, {}
    offset = 0
    for name, V, M, idx in zip(FIELDS, model.spaces, model.mass, model.maps):
        Y, Ytest = U[:n, idx], U[n:, idx]
        basis = pod(Y, M, V, args.n_output_bases, args.pod_energy)
        bases.append(basis)
        mean, decoder, encoder, eigenvalues = basis
        a, b = (Y-mean) @ encoder.T, (Ytest-mean) @ encoder.T
        rank = decoder.shape[1]
        ranks[name], slices[name] = rank, [offset, offset+rank]
        energies[name] = retained_energy(eigenvalues, rank)
        offset += rank
        train.append(a)
        test.append(b)
        error = relative_error(Ytest, mean+b @ decoder.T, mean, M, V)
        result.update({name+'_mean': mean, name+'_decoder': decoder,
                       name+'_encoder': encoder, name+'_eigenvalues': eigenvalues,
                       name+'_train': a, name+'_test': b, name+'_mixed_dofs': idx,
                       name+'_dof_coordinates': V.tabulate_dof_coordinates().reshape(-1, 3),
                       name+'_test_relative_l2': error})
        np.save(out/(name+'_train_full.npy'), Y)
        np.save(out/(name+'_test_full.npy'), Ytest)
        LOG.info('%s POD rank=%d | energy=%.6f | test error=%.4g',
                 name, rank, energies[name], error)
        del Y, Ytest

    mean, decoder, encoder, eigenvalues, scales, indices = active_subspace(
        model, X[:n], U[:n], bases, args, out)
    a, b = (X[:n]-mean) @ encoder.T, (X[n:]-mean) @ encoder.T
    error = relative_error(X[n:], mean+b @ decoder.T, mean, model.Mm, model.Vm)
    LOG.info('AS input held-out centered relative L2=%.4g', error)
    result.update(input_mean=mean, input_decoder=decoder, input_encoder=encoder,
                  input_eigenvalues=eigenvalues, input_test_relative_l2=error,
                  as_field_scales=scales, as_sample_indices=indices,
                  m_train=a, m_test=b, u_train=np.concatenate(train, axis=1),
                  u_test=np.concatenate(test, axis=1))
    np.savez(out/'reduced_data.npz', **result)
    sampling = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    metadata = dict(model=cfg, sampling=sampling, field_order=list(FIELDS),
                    pod_ranks=ranks, pod_energy_retained=energies, output_slices=slices,
                    as_rank=decoder.shape[1], as_energy_retained=retained_energy(eigenvalues, decoder.shape[1]),
                    n_train=n, n_test=args.n_test,
                    qoi_order=['integral_q_z_squared', 'L2_von_Mises'],
                    as_method='randomized adjoint, POD-projected, field-normalized, mass-metric',
                    parameter='physical fiber volume fraction',
                    boundary_condition='displacement-controlled holes',
                    complete=True)
    with (out/'settings.json').open('w') as f:
        json.dump(metadata, f, indent=2, allow_nan=False)
    LOG.info('Saved dataset: %s', out)


if __name__ == '__main__':
    main()
