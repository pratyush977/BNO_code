"""Residual-based a posteriori error estimation for a trained neural operator.
For a surrogate prediction u_h(m), compute a single Newton correction e_hat
by solving R_u(u_h, m) e_hat = -R(u_h, m). The corrected state is u_h + e_hat.
"""

import argparse
import csv
import json
import os
from pathlib import Path
import pickle
import sys
import time

import numpy as np
import torch
import dolfin as dl

# Resolve project dependencies relative to the script, not the working directory.
ROOT = Path(__file__).resolve().parent
for path in (os.environ.get('HIPPYLIB_PATH'),
             os.environ.get('HIPPYLIB_BASE_DIR'), str(ROOT / 'learning_utilities')):
    if path and path not in sys.path:
        sys.path.insert(0, path)

import hippylib as hp
from nrd_model import nrd_model, nrd_settings, true_parameter
from train_bno_lrsfn_laplace import FFN


def l2_norm(field):
    """Return the physical L2 norm of a scalar finite element field."""
    return float(np.sqrt(max(0.0, dl.assemble(field * field * dl.dx))))


def difference(space, a, b, name):
    """Construct the FE field a - b without modifying either operand."""
    result = dl.Function(space, name=name)
    result.vector().zero()
    result.vector().axpy(1.0, a.vector())
    result.vector().axpy(-1.0, b.vector())
    result.vector().apply('insert')
    return result


class ObservationInterpolator:
    """Transfer scalar observations on the unit square to the PDE space.
    Match coordinates explicitly rather than assuming that the DOLFIN DOF
    ordering coincides with the observation ordering in the dataset.
    """

    def __init__(self, targets, state_space, ntargets):
        self.state_space = state_space
        mesh = dl.RectangleMesh(dl.Point(0., 0.), dl.Point(1., 1.),
                                ntargets - 1, ntargets - 1)
        self.space = dl.FunctionSpace(mesh, 'Lagrange', 1)
        coords = self.space.tabulate_dof_coordinates().reshape(-1, 2)
        targets = np.asarray(targets, dtype=float)
        if targets.shape != (ntargets**2, 2) or not np.isfinite(targets).all():
            raise ValueError('Invalid observation coordinates.')
        # Convert Cartesian grid coordinates into unique integer grid indices.
        ij = np.rint(targets * (ntargets - 1)).astype(int)
        if (np.any(ij < 0) or np.any(ij >= ntargets) or
                not np.allclose(targets, ij / (ntargets - 1), atol=1e-10, rtol=0)):
            raise ValueError('Expected a uniform observation grid on [0, 1]^2.')
        indices = ij[:, 0] * ntargets + ij[:, 1]
        if np.unique(indices).size != ntargets**2:
            raise ValueError('Observation grid contains duplicate points.')
        lookup = np.empty(ntargets**2, dtype=int)
        lookup[indices] = np.arange(ntargets**2)
        dof_ij = np.rint(coords * (ntargets - 1)).astype(int)
        self.order = lookup[dof_ij[:, 0] * ntargets + dof_ij[:, 1]]

    def __call__(self, values):
        """Interpolate one reconstructed observation vector to the PDE mesh."""
        field = dl.Function(self.space)
        field.vector().set_local(np.asarray(values, dtype=float)[self.order])
        field.vector().apply('insert')
        return dl.interpolate(field, self.state_space)


def assemble_residual(pde, space, u, m, bc0):
    """Assemble the weak residual and eliminate constrained test DOFs."""
    residual = dl.assemble(pde.varf_handler(u, m, dl.TestFunction(space)))
    for condition in bc0:
        condition.apply(residual)
    return residual


def estimate_error(pde, space, u, m, bc0):
    """Solve the linearized forward problem for the residual correction.

    The linearization point is the surrogate state, not the FE reference.
    No nonlinear forward solve is required to compute this estimate.
    """
    x = [u.vector().copy(), m.vector().copy(), pde.generate_state()]
    x[hp.ADJOINT].zero()
    pde.setLinearizationPoint(x, gauss_newton_approx=False)
    rhs = assemble_residual(pde, space, u, m, bc0)
    rhs *= -1.0
    correction = dl.Function(space, name='EstimatedError')
    pde.solveIncremental(correction.vector(), rhs, is_adj=False)
    correction.vector().apply('insert')
    if not np.isfinite(correction.vector().get_local()).all():
        raise FloatingPointError('Nonfinite residual correction.')
    return correction


def residual_norm(pde, space, u, m, bc0):
    """Return the algebraic residual norm (not a continuous dual norm)."""
    return float(assemble_residual(pde, space, u, m, bc0).norm('l2'))


def load_surrogate(data_path, checkpoint_path):
    """Restore the network and exact training-time affine transformations."""
    with open(data_path, 'rb') as stream:
        data = pickle.load(stream)
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    net = FFN(checkpoint['width'])
    net.load_state_dict(checkpoint['state_dict'])
    net.eval()
    arrays = {}
    for key in ('input_encoder', 'output_decoder', 'parameter_mean'):
        # Prefer checkpoint transformations and reject mismatched datasets.
        if key not in checkpoint:
            raise ValueError(f'Checkpoint lacks {key}; use the centered AS training script.')
        arrays[key] = np.asarray(checkpoint[key], dtype=float)
        if key in data and (arrays[key].shape != np.shape(data[key]) or
                            not np.allclose(arrays[key], data[key])):
            raise ValueError(f'Dataset and checkpoint disagree on {key}.')
    arrays['output_mean_shift'] = np.asarray(checkpoint['output_mean_shift'], dtype=float).reshape(-1)
    if not all(np.isfinite(a).all() for a in arrays.values()):
        raise ValueError('Nonfinite reduction components.')
    return net, data, arrays, checkpoint['width']


def predict(net, arrays, parameter):
    """Evaluate the MAP network using centered AS coordinates and POD decoding."""
    xi = arrays['input_encoder'] @ (parameter - arrays['parameter_mean'])
    with torch.inference_mode():
        coeff = net(torch.as_tensor(xi, dtype=next(net.parameters()).dtype).unsqueeze(0))
    values = arrays['output_decoder'] @ coeff.cpu().numpy()[0] + arrays['output_mean_shift']
    if not np.isfinite(values).all():
        raise FloatingPointError('Nonfinite surrogate prediction.')
    return values


def save_fields(folder, fields, export_paraview):
    """Save FE coefficient vectors and optional ParaView visualization files."""
    folder.mkdir(parents=True, exist_ok=True)
    aliases = {'m': 'm', 'u_pred': 'u_pred', 'u_true': 'u_true',
               'error_true': 'error_true', 'error_estimated': 'error_estimated',
               'u_corrected': 'u_corrected', 'error_remaining': 'error_remaining'}
    np.savez_compressed(folder / 'fields.npz', **{
        aliases[key]: field.vector().get_local() for key, field in fields.items()})
    if export_paraview:
        for key, field in fields.items():
            dl.File(str(folder / f'{key}.pvd')) << field


def write_metrics(path, rows):
    """Persist completed samples after each iteration for recovery on failure."""
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--data_file', default='./data/data.pkl')
    parser.add_argument('--checkpoint', default='./training_result/surrogate_lrsfn_laplace.pt')
    parser.add_argument('--output_path', default='./error_estimation/')
    parser.add_argument('--n_samples', type=int, default=512)
    parser.add_argument('--m_mean', type=float, default=0.0)
    parser.add_argument('--nx', type=int, default=40, help='PDE mesh setting; must match training.')
    parser.add_argument('--seed', type=int, default=1234)
    parser.add_argument('--skip_reference', action='store_true', help='Do not solve the nonlinear FE reference problem.')
    parser.add_argument('--skip_paraview', action='store_true', help='Save NumPy fields only.')
    return parser.parse_args()


def main():
    """Generate independent parameter samples and estimate surrogate errors."""
    args = parse_args()
    if dl.MPI.size(dl.MPI.comm_world) != 1:
        raise RuntimeError('Run in serial to preserve training DOF ordering.')
    if args.n_samples < 1 or args.nx < 1 or args.seed < 0:
        raise ValueError('Sample count and nx must be positive; seed must be nonnegative.')
    dl.set_log_level(dl.LogLevel.ERROR)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    output = Path(args.output_path)
    output.mkdir(parents=True, exist_ok=True)
    net, data, arrays, width = load_surrogate(args.data_file, args.checkpoint)
    shift = arrays['output_mean_shift']
    ntargets = int(round(np.sqrt(shift.size)))
    if ntargets < 2 or ntargets**2 != shift.size:
        raise ValueError('Expected a square observation grid with at least two points per axis.')
    grid = np.linspace(0., 1., ntargets)
    targets = np.asarray(data.get('targets', [(x, y) for x in grid for y in grid]))
    settings = nrd_settings()
    settings.update(nx=args.nx, ntargets=ntargets, seed=args.seed,
                    m_mean_min=args.m_mean, m_mean_max=args.m_mean)
    model, _ = nrd_model(dl.MPI.comm_world, settings)
    pde, prior = model.problem, model.prior
    V, Vm = pde.Vh[hp.STATE], pde.Vh[hp.PARAMETER]
    bc0 = pde.bc0
    if arrays['input_encoder'].shape != (width[0], Vm.dim()) or arrays['parameter_mean'].shape != (Vm.dim(),):
        raise ValueError('Input reduction is incompatible with the PDE parameter space.')
    if arrays['output_decoder'].shape != (shift.size, width[-1]):
        raise ValueError('Output decoder shape is incompatible with the network.')
    interpolator = ObservationInterpolator(targets, V, ntargets)
    bottom = np.isclose(targets[:, 1], 0., atol=1e-12, rtol=0)
    if not np.allclose(arrays['output_decoder'][bottom], 0., atol=1e-12, rtol=0) or not np.allclose(shift[bottom], 0., atol=1e-12, rtol=0):
        raise ValueError('Decoder or mean shift violates the homogeneous bottom boundary condition.')
    if hasattr(hp.parRandom, 'seed') and callable(hp.parRandom.seed):
        hp.parRandom.seed(args.seed)
    with (output / 'config.json').open('w') as stream:
        json.dump(vars(args), stream, indent=2)
    # Store coordinates for interpreting the coefficient vectors in later workflows.
    np.savez_compressed(output / 'coordinates.npz', targets=targets,
                        state_dof_coordinates=V.tabulate_dof_coordinates(),
                        parameter_dof_coordinates=Vm.tabulate_dof_coordinates())
    rows = []
    for i in range(args.n_samples):
        mvec = true_parameter(prior)
        m = dl.Function(Vm, mvec, name='Parameter')
        start = time.perf_counter()
        u = interpolator(predict(net, arrays, mvec.get_local()))
        u.rename('Prediction', '')
        # Enforce homogeneous essential conditions on the interpolated state.
        for condition in bc0:
            condition.apply(u.vector())
        u.vector().apply('insert')
        t_pred = time.perf_counter() - start
        start = time.perf_counter()
        ehat = estimate_error(pde, V, u, m, bc0)
        t_est = time.perf_counter() - start
        uc = dl.Function(V, name='CorrectedPrediction')
        uc.assign(u)
        uc.vector().axpy(1., ehat.vector())
        uc.vector().apply('insert')
        fields = {'m': m, 'u_pred': u, 'error_estimated': ehat, 'u_corrected': uc}
        row = dict(sample=i, estimated_error_l2=l2_norm(ehat),
                   residual_before=residual_norm(pde, V, u, m, bc0),
                   residual_after=residual_norm(pde, V, uc, m, bc0),
                   prediction_seconds=t_pred, estimation_seconds=t_est)
        # The expensive nonlinear solve is strictly a validation operation.
        if not args.skip_reference:
            start = time.perf_counter()
            ref = pde.generate_state()
            pde.solveFwd(ref, [ref, mvec, None])
            t_ref = time.perf_counter() - start
            utrue = dl.Function(V, ref, name='Reference')
            e = difference(V, utrue, u, 'TrueError')
            ec = difference(V, utrue, uc, 'RemainingError')
            ne, nc, nu = map(l2_norm, (e, ec, utrue))
            row.update(relative_prediction_error=ne/max(nu, 1e-15),
                       relative_corrected_error=nc/max(nu, 1e-15), true_error_l2=ne,
                       effectivity=row['estimated_error_l2']/max(ne, 1e-15),
                       relative_estimator_error=nc/max(ne, 1e-15), reference_seconds=t_ref)
            fields.update(u_true=utrue, error_true=e, error_remaining=ec)
        save_fields(output / f'sample_{i:03d}', fields, not args.skip_paraview)
        rows.append(row)
        write_metrics(output / 'metrics.csv', rows)
        message = f"Sample {i+1:03d}/{args.n_samples:03d}: estimator L2={row['estimated_error_l2']:.4e}"
        if not args.skip_reference:
            message += f", RL2={row['relative_prediction_error']:.4e}, corrected={row['relative_corrected_error']:.4e}, effectivity={row['effectivity']:.4f}"
        print(message, flush=True)
    summary = {key: float(np.mean([row[key] for row in rows])) for key in rows[0] if key != 'sample'}
    with (output / 'summary.json').open('w') as stream:
        json.dump(summary, stream, indent=2)
    for key, value in summary.items():
        print(f'Mean {key}: {value:.6e}')


if __name__ == '__main__':
    main()
