"""Generate residual-informed observations for the RI-VB-DeepONet framework.

For independently sampled parameter fields m, evaluate the pretrained
VB-DeepONet posterior mean at the state DOFs and solve one linearized PDE:

    R_u(m, u_mean) e_est = -R(m, u_mean).

"""
from __future__ import annotations

import argparse
import hashlib
import logging
from pathlib import Path
import time

import numpy as np
import torch

from generate_deeponet_data import (
    PointEvaluator, array_digest, atomic_json, atomic_pickle, build_problem,
    cartesian_grid, load_dependencies, residual_norm, stage_seed,
)
from estimate_deeponet_error import (
    checked_array, enforce_boundary, estimate_error, l2_norm, make_field,
    predict_mean_on_mesh, write_metrics,
)
from train_vb_deeponet import load_vb_deeponet

LOGGER = logging.getLogger(__name__)


def parse_args(argv=None):
    """Read generation, sampling and output settings."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', default='./vb_deeponet_result/vb_deeponet.pt')
    parser.add_argument('--output_path', default='./deeponet_error_data/')
    parser.add_argument('--n_samples', type=int, default=1000)
    parser.add_argument('--mc_samples', type=int, default=100)
    parser.add_argument('--seed', type=int, default=1234,
                        help='Root prior seed; the error-stage stream is derived internally.')
    parser.add_argument('--mc_seed', type=int, default=1234,
                        help='Fixed weight sampling seed shared across all fields.')
    parser.add_argument('--nx', type=int, default=None, help='FE resolution; default: training metadata.')
    parser.add_argument('--ntargets', type=int, default=None,
                        help='Error grid points per axis; default: checkpoint targets.')
    parser.add_argument('--m_mean', type=float, default=None)
    parser.add_argument('--corr_len', type=float, default=None)
    parser.add_argument('--std', type=float, default=None)
    parser.add_argument('--device', default='cpu', help='PyTorch inference device; FE solves remain on CPU.')
    parser.add_argument('--bc_tol', type=float, default=1e-10)
    parser.add_argument('--n_export', type=int, default=5)
    parser.add_argument('--skip_paraview', action='store_true')
    parser.add_argument('--save_gram_matrices', action='store_true',
                        help='Export exact CG1 mass and stiffness matrices for GP training.')
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args(argv)
    if (args.n_samples < 1 or args.mc_samples < 2 or args.n_export < 0
            or min(args.seed, args.mc_seed) < 0
            or (args.nx is not None and args.nx < 1)
            or (args.ntargets is not None and args.ntargets < 2)
            or not np.isfinite(args.bc_tol) or args.bc_tol < 0):
        parser.error('Invalid sample count, seed, mesh, target grid or boundary tolerance.')
    for key in ('m_mean', 'corr_len', 'std'):
        value = getattr(args, key)
        if value is not None and (not np.isfinite(value) or (key != 'm_mean' and value <= 0)):
            parser.error(f'Invalid --{key}.')
    return args


def checkpoint_digest(path):
    """Fingerprint the exact preliminary model used to generate observations."""
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def validate_coordinates(values, name, count=None):
    """Validate unique two-dimensional coordinates on the unit square."""
    x = np.asarray(values, dtype=np.float64)
    if (x.ndim != 2 or x.shape[1] != 2 or not len(x)
            or (count is not None and len(x) != count)
            or not np.isfinite(x).all() or np.any((x < 0) | (x > 1))
            or len(np.unique(x, axis=0)) != len(x)):
        raise ValueError(f'Invalid {name}: expected unique unit-square coordinates.')
    return x


def save_gram_matrices(dl, mesh, Vm, coords, path):
    """Assemble the exact L2 and gradient Gram matrices in native FE order.

    The NPZ schema matches train_gp_inadequacy.py --gram_file. Dense storage
    is appropriate for the small scalar CG1 mesh used in this example.
    """
    u, v = dl.TrialFunction(Vm), dl.TestFunction(Vm)
    mass = dl.assemble(u * v * dl.dx).array()
    stiffness = dl.assemble(dl.inner(dl.grad(u), dl.grad(v)) * dl.dx).array()
    area = float(dl.assemble(dl.Constant(1.) * dl.dx(domain=mesh)))
    np.savez_compressed(path, W_L2=mass, W_grad=stiffness, area=area,
                        parameter_dof_coordinates=coords)


def save_mean_plots(output, mean, observation_mean, targets):
    """Export a native-DOF vector plot and a spatial mean correction plot."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.plot(np.arange(len(mean)), mean, linewidth=1.)
    ax.axhline(0., linewidth=.7, linestyle='--')
    ax.set(xlabel='State DOF index (native FE order)', ylabel='Mean estimated error')
    ax.grid(alpha=.25)
    fig.tight_layout()
    fig.savefig(output / 'mean_error_vector.png', dpi=300)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.4, 4.5))
    limit = max(float(np.max(np.abs(observation_mean))), 1e-15)
    artist = ax.scatter(targets[:, 0], targets[:, 1], c=observation_mean,
                        cmap='coolwarm', vmin=-limit, vmax=limit, s=16)
    ax.set(xlabel='x₁', ylabel='x₂', aspect='equal', title='Mean residual-informed correction')
    fig.colorbar(artist, ax=ax, label='Mean estimated error')
    fig.tight_layout()
    fig.savefig(output / 'mean_error_field.png', dpi=300)
    plt.close(fig)


def generate(args):
    """Construct the prior and generate a complete GP observation dataset."""
    output = Path(args.output_path)
    output.mkdir(parents=True, exist_ok=True)
    path = output / 'error_data.pkl'
    if (path.exists() or (output / 'metrics.csv').exists()) and not args.overwrite:
        raise FileExistsError('Output already exists; use a new path or --overwrite.')

    dl, hp, nrd = load_dependencies()
    if dl.MPI.size(dl.MPI.comm_world) != 1:
        raise RuntimeError('Run in serial to preserve finite element DOF ordering.')
    dl.set_log_level(dl.LogLevel.ERROR)
    model, checkpoint = load_vb_deeponet(args.checkpoint, args.device)
    model.eval()
    model.requires_grad_(False)
    meta = checkpoint.get('dataset_metadata', {})
    prior_meta = meta.get('prior', {})
    settings = nrd.nrd_settings()
    nx = args.nx if args.nx is not None else int(meta.get('nx', settings.get('nx', 26)))
    mean = args.m_mean if args.m_mean is not None else float(prior_meta.get('mean', 0.))
    corr = args.corr_len if args.corr_len is not None else float(prior_meta.get('corr_len', settings['corr_len']))
    std = args.std if args.std is not None else float(prior_meta.get('std', settings['std']))
    if nx < 1 or not np.isfinite([mean, corr, std]).all() or min(corr, std) <= 0:
        raise ValueError('Invalid inherited mesh or prior settings.')

    mesh, V, Vm, pde, prior, bc, bc0, gamma, delta = build_problem(
        dl, hp, nrd, nx, mean, corr, std)
    state_coords = V.tabulate_dof_coordinates().reshape(-1, 2).copy()
    param_coords = Vm.tabulate_dof_coordinates().reshape(-1, 2).copy()
    mesh_coords, mesh_cells = mesh.coordinates().copy(), mesh.cells().copy()
    sensors = validate_coordinates(checkpoint['sensor_coordinates'], 'branch sensors',
                                   model.config['n_sensors'])
    original_targets = validate_coordinates(checkpoint['targets'], 'checkpoint targets')
    targets = original_targets if args.ntargets is None else cartesian_grid(args.ntargets)

    # Verify training geometry before optionally changing the GP observation grid.
    expected = meta.get('layout_sha256')
    if expected and nx == meta.get('nx'):
        actual = array_digest(param_coords, state_coords, mesh_coords, mesh_cells,
                              sensors, original_targets)
        if actual != expected:
            raise ValueError('Reconstructed FE layout differs from training metadata.')
    boundary_dofs = np.array(sorted({int(k) for condition in bc0
                                    for k in condition.get_boundary_values()}), dtype=int)
    expected_bottom = np.flatnonzero(np.isclose(state_coords[:, 1], 0., atol=1e-12, rtol=0))
    if not len(boundary_dofs) or not np.array_equal(boundary_dofs, expected_bottom):
        raise ValueError('Expected exactly the homogeneous bottom Dirichlet DOFs.')
    bottom = np.isclose(targets[:, 1], 0., atol=1e-12, rtol=0)
    if bottom.all():
        raise ValueError('The GP observation set must contain free spatial points.')

    sensor_eval = PointEvaluator(dl, hp, Vm, sensors)
    error_eval = PointEvaluator(dl, hp, V, targets)
    seed = stage_seed(args.seed, 'error')
    if seed == meta.get('effective_seed'):
        raise ValueError('Error-stage RNG seed coincides with the training dataset seed.')
    rng = hp.Random(seed=seed)
    noise = dl.Vector(prior.R.mpi_comm())
    prior.init_vector(noise, 'noise')
    mvec = dl.Vector(prior.R.mpi_comm())
    prior.init_vector(mvec, 0)

    n = args.n_samples
    parameters = np.empty((n, Vm.dim()), dtype=np.float64)
    branches = np.empty((n, len(sensors)), dtype=np.float64)
    errors = np.empty((n, V.dim()), dtype=np.float64)
    observations = np.empty((n, len(targets)), dtype=np.float64)
    predictions = np.empty_like(errors)
    mc_se = np.empty_like(errors)
    rows = []
    config = dict(schema_version=1, architecture='VB-DeepONet', stage='error',
                  layout='Cartesian product: parameter[i], targets[j], observable[i,j]',
                  error_definition='One FE Newton correction at the MC posterior mean',
                  parameter_space='CG1', state_space='CG1', functional_basis='finite_element',
                  nx=nx, n_samples=n, n_targets=len(targets), n_sensors=len(sensors),
                  domain=[[0., 1.], [0., 1.]],
                  prior=dict(type='BiLaplacian', mean=mean, corr_len=corr, std=std,
                             gamma=float(gamma), delta=float(delta), robin_bc=True, Theta=None),
                  root_seed=args.seed, effective_seed=seed, mc_seed=args.mc_seed,
                  mc_samples=args.mc_samples, checkpoint=str(Path(args.checkpoint).resolve()),
                  checkpoint_sha256=checkpoint_digest(args.checkpoint),
                  hard_bc=bool(model.config['hard_bc']), boundary_tolerance=args.bc_tol,
                  layout_sha256=array_digest(param_coords, state_coords, mesh_coords,
                                             mesh_cells, sensors, targets),
                  command_line=vars(args))
    atomic_json(output / 'config.json', config)
    start = time.perf_counter()
    for i in range(n):
        # Stage-specific RNG avoids deliberately reusing solution data streams.
        rng.normal(1., noise)
        prior.sample(noise, mvec)
        m = make_field(dl, Vm, mvec.get_local(), 'Parameter')
        t0 = time.perf_counter()
        branch = checked_array(sensor_eval(m.vector()), (len(sensors),), 'branch input')
        if i == 0:
            sensor_eval.verify_order(m, branch)

        # A fixed MC seed defines one reproducible approximate posterior-mean
        # operator across all parameters. No conditional likelihood noise is drawn.
        with torch.no_grad():
            values, se = predict_mean_on_mesh(model, branch, state_coords,
                                              args.mc_samples, args.mc_seed)
        u = make_field(dl, V, values, 'PosteriorMean')
        violation = enforce_boundary(u, bc, boundary_dofs, args.bc_tol,
                                     strict=model.config['hard_bc'])
        if not model.config['hard_bc'] and violation > args.bc_tol:
            LOGGER.warning('Sample %d: imposed bottom BC on unconstrained surrogate.', i)
        prediction_seconds = time.perf_counter() - t0
        before = residual_norm(dl, pde, V, u, m, bc0)

        # Exactly one incremental forward solve, linearized at the prediction.
        t0 = time.perf_counter()
        e = estimate_error(dl, hp, pde, V, u, m, bc0)
        enforce_boundary(e, bc0, boundary_dofs, args.bc_tol)
        estimation_seconds = time.perf_counter() - t0
        observed = checked_array(error_eval(e.vector()), (len(targets),), 'error observations')
        if i == 0:
            error_eval.verify_order(e, observed)
        scale = max(1., float(np.max(np.abs(observed))))
        if np.any(np.abs(observed[bottom]) > args.bc_tol * scale):
            raise ValueError(f'Sample {i}: nonzero boundary error observations.')
        observed[bottom] = 0.

        parameters[i] = m.vector().get_local()
        branches[i] = branch
        predictions[i] = u.vector().get_local()
        errors[i] = e.vector().get_local()
        observations[i] = observed
        mc_se[i] = se
        mc_se[i, boundary_dofs] = 0.
        corrected = make_field(dl, V, predictions[i] + errors[i], 'CorrectedPrediction')
        after = residual_norm(dl, pde, V, corrected, m, bc0)
        if not np.isfinite([before, after]).all():
            raise FloatingPointError(f'Sample {i}: nonfinite residual.')
        # Do not discard finite corrections merely because the residual increased.
        # Such cases are useful diagnostics of the one-step linearization error.
        rows.append(dict(sample=i, prediction_seconds=prediction_seconds,
                         estimation_seconds=estimation_seconds,
                         estimated_error_l2=l2_norm(dl, e), residual_before=before,
                         residual_after=after, residual_decreased=int(after < before),
                         prediction_boundary_violation=violation,
                         posterior_mean_mc_se_rms=float(np.sqrt(np.mean(mc_se[i]**2)))))
        if i < args.n_export:
            folder = output / f'sample_{i:04d}'
            folder.mkdir(exist_ok=True)
            np.savez_compressed(folder / 'fields.npz', m=parameters[i],
                                branch_input=branch, u_pred=predictions[i],
                                e_est=errors[i], error_estimated=errors[i], observable=observed,
                                u_corrected=predictions[i]+errors[i], targets=targets)
            if not args.skip_paraview:
                for name, field in [('m', m), ('u_pred', u), ('e_est', e), ('u_corrected', corrected)]:
                    dl.File(str(folder / f'{name}.pvd')) << field
        if i == 0 or (i+1) % max(1, n//20) == 0 or i+1 == n:
            write_metrics(output / 'metrics.csv', rows)
            LOGGER.info('Sample %d/%d | residual %.3e -> %.3e | correction L2 %.3e',
                        i+1, n, before, after, rows[-1]['estimated_error_l2'])

    # The GP consumes the complete parameter coefficients, not the branch
    # sensor values, and a Cartesian product of fields and spatial locations.
    # Keep the ensemble means as diagnostics; GP normalization must be fitted
    # from its own training split, not these all-data statistics.
    config['elapsed_seconds'] = time.perf_counter() - start
    config['n_reference_nonlinear_solves'] = 0
    config['n_incremental_solves'] = n
    result = dict(parameter=parameters, branch_inputs=branches, trunk_inputs=targets,
                  error_estimated=errors, observable=observations, u_pred=predictions,
                  posterior_mean_mc_se=mc_se, parameter_mean=parameters.mean(axis=0),
                  error_estimated_mean=errors.mean(axis=0), observable_mean=observations.mean(axis=0),
                  sensor_coordinates=sensors, targets=targets,
                  parameter_dof_coordinates=param_coords, state_dof_coordinates=state_coords,
                  error_dof_coordinates=state_coords, mesh_coordinates=mesh_coords, mesh_cells=mesh_cells,
                  boundary_dofs=boundary_dofs, output_boundary_indices=np.flatnonzero(bottom),
                  output_free_indices=np.flatnonzero(~bottom),
                  prediction_estimation_seconds=np.array([r['prediction_seconds']+r['estimation_seconds'] for r in rows]),
                  residual_before=np.array([r['residual_before'] for r in rows]),
                  residual_after=np.array([r['residual_after'] for r in rows]), metadata=config)
    atomic_pickle(path, result)
    atomic_json(output / 'config.json', config)
    atomic_json(output / 'summary.json', dict(n_samples=n,
                residual_decrease_fraction=float(np.mean([r['residual_decreased'] for r in rows])),
                mean_prediction_seconds=float(np.mean([r['prediction_seconds'] for r in rows])),
                mean_estimation_seconds=float(np.mean([r['estimation_seconds'] for r in rows])),
                mean_correction_l2=float(np.mean([r['estimated_error_l2'] for r in rows]))))
    np.save(output / 'mean_error.npy', result['error_estimated_mean'])
    np.savez_compressed(output / 'coordinates.npz', parameter_dof_coordinates=param_coords,
                        error_dof_coordinates=state_coords, sensor_coordinates=sensors,
                        targets=targets, mesh_coordinates=mesh_coords, mesh_cells=mesh_cells)
    if args.save_gram_matrices:
        save_gram_matrices(dl, mesh, Vm, param_coords, output / 'gram_matrices.npz')
    if not args.skip_paraview:
        mean_field = make_field(dl, V, result['error_estimated_mean'], 'MeanEstimatedError')
        dl.File(str(output / 'mean_error.pvd')) << mean_field
    save_mean_plots(output, result['error_estimated_mean'], result['observable_mean'], targets)
    LOGGER.info('Saved %s | parameter %s | error %s | observations %s',
                path, parameters.shape, errors.shape, observations.shape)
    return path


def main(argv=None):
    """Command-line entry point."""
    logging.basicConfig(level=logging.INFO, format='%(asctime)s | %(levelname)s | %(message)s')
    return generate(parse_args(argv))


if __name__ == '__main__':
    main()
