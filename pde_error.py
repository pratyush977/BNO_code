"""Residual-informed a posteriori error estimation.

Linearizes the coupled residual at the admissible BNO prediction and
solves one linear FE system for the six-field error correction.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import logging
from pathlib import Path
import time
from typing import Optional

import dolfin as df
import numpy as np
import torch

from mixture_model import FIELDS, MixtureModel, as_function, load_mesh, set_vector
from bno_train import BayesianNeuralOperator

LOG = logging.getLogger(__name__)


def _array(value, size, name):
    """Validate a single finite vector; do not silently flatten batches."""
    a = np.asarray(value, dtype=np.float64)
    if a.shape != (size,) or not np.isfinite(a).all():
        raise ValueError(f'{name}: expected finite vector of shape ({size},), got {a.shape}')
    return a


def _ratio(numerator, denominator):
    return float(numerator / denominator) if denominator > 0 else None


@dataclass
class ErrorObservation:
    """One residual-informed observation in native FE coefficient ordering."""
    parameter: np.ndarray
    prediction_raw: np.ndarray
    prediction: np.ndarray
    error: np.ndarray
    corrected: np.ndarray
    diagnostics: dict


class ResidualErrorEstimator:
    """Reusable single-linearization estimator; not thread-safe (mutable FE state)."""

    def __init__(self, model: MixtureModel, bno: Optional[BayesianNeuralOperator] = None,
                 linear_solver: Optional[str] = None, linear_rtol: float = 1e-7,
                 linear_atol: float = 1e-11):
        self.model = model
        self.bno = bno
        if not hasattr(model, 'homogeneous_bcs') or not hasattr(model, 'constrained_dofs'):
            raise TypeError('Use the updated displacement-controlled mixture_model.py.')
        if not np.isfinite([linear_rtol, linear_atol]).all() or min(linear_rtol, linear_atol) < 0:
            raise ValueError('Linear residual tolerances must be finite and nonnegative.')
        self.linear_rtol, self.linear_atol = linear_rtol, linear_atol
        self.linear_solver = linear_solver or model.cfg['linear_solver']
        self.fixed = np.asarray(model.constrained_dofs, dtype=int)
        self.free = np.ones(model.W.dim(), dtype=bool)
        self.free[self.fixed] = False
        # Enforce a complete, non-overlapping map from collapsed field spaces.
        if not np.array_equal(np.sort(np.concatenate(model.maps)), np.arange(model.W.dim())):
            raise ValueError('Invalid mixed-state DOF partition.')

    @classmethod
    def load(cls, data_dir, checkpoint, device='cpu', **kwargs):
        """Restore the exact model settings, mesh and reduction used for BNO training."""
        root = Path(data_dir)
        with (root / 'settings.json').open() as f:
            metadata = json.load(f)
        if metadata.get('complete') is not True:
            raise ValueError('Expected a completed displacement-controlled dataset.')
        if tuple(metadata['field_order']) != tuple(FIELDS):
            raise ValueError('Dataset field order mismatch.')
        if metadata.get('boundary_condition') != 'displacement-controlled holes':
            raise ValueError('Expected displacement-controlled hole boundary conditions.')
        model = MixtureModel(load_mesh(root / 'mesh.xml'), metadata['model'])
        data_path = root / 'reduced_data.npz'
        with np.load(data_path, allow_pickle=False) as data:
            def check_coords(V, key):
                x = V.tabulate_dof_coordinates().reshape(-1, 3)
                y = data[key]
                if x.shape != y.shape or not np.allclose(x, y, rtol=0., atol=1e-12):
                    raise ValueError(f'FE DOF coordinate mismatch: {key}')
            check_coords(model.Vm, 'input_dof_coordinates')
            for name, V, idx in zip(FIELDS, model.spaces, model.maps):
                check_coords(V, name + '_dof_coordinates')
                if not np.array_equal(idx, data[name + '_mixed_dofs']):
                    raise ValueError(f'Mixed DOF mapping mismatch: {name}')
            if not np.array_equal(model.constrained_dofs, data['constrained_mixed_dofs']):
                raise ValueError('Constrained DOFs differ from the training dataset.')
        # This loader also verifies the SHA-256 of reduced_data.npz.
        bno = BayesianNeuralOperator.load(checkpoint, data_path, device=device)
        if set(bno.slices) != set(FIELDS):
            raise ValueError('BNO output field mismatch.')
        return cls(model, bno, **kwargs)

    def validate_parameter(self, m):
        m = _array(m, self.model.Vm.dim(), 'parameter')
        c = self.model.cfg
        if m.min() < c['phi_min'] - 1e-10 or m.max() > c['phi_max'] + 1e-10:
            raise ValueError('Input must be the original physical fiber volume fraction.')
        return m

    def pack_fields(self, fields):
        """Pack scalar/vector collapsed FE DOFs into the mixed FE state."""
        if set(fields) != set(FIELDS):
            raise ValueError(f'Expected exactly these fields: {FIELDS}')
        u = np.empty(self.model.W.dim(), dtype=np.float64)
        for name, idx in zip(FIELDS, self.model.maps):
            u[idx] = _array(fields[name], len(idx), name)
        return u

    def split_fields(self, u):
        u = _array(u, self.model.W.dim(), 'mixed state')
        return {name: u[idx].copy() for name, idx in zip(FIELDS, self.model.maps)}

    def predict(self, m, weights=None):
        """MAP prediction by default; optional fixed weight realization."""
        if self.bno is None:
            raise RuntimeError('No BNO loaded; supply prediction to estimate().')
        m = self.validate_parameter(m)
        x = torch.as_tensor(m, dtype=self.bno.dtype, device=self.bno.device)
        if weights is not None:
            weights = torch.as_tensor(weights, dtype=self.bno.dtype, device=self.bno.device)
        with torch.no_grad():
            fields = self.bno.predict_fields(x, weights=weights)
        return self.pack_fields({k: v.detach().cpu().numpy() for k, v in fields.items()})

    def _residual(self):
        """Assemble residual restricted to admissible test directions."""
        r = df.assemble(self.model.F)
        for bc in self.model.homogeneous_bcs:
            bc.apply(r)
        if not np.isfinite(r.get_local()).all():
            raise FloatingPointError('Nonfinite residual.')
        return r

    def estimate(self, m, prediction=None, *, weights=None,
                 check_corrected=True) -> ErrorObservation:
        """Compute one full-order correction, with no Newton iteration.

        prediction can be a mixed DOF vector or a dictionary of six field
        vectors. If omitted, use the pretrained MAP BNO (or supplied weights).
        The error is relative to the BC-admissible prediction. The raw prediction
        and boundary projection are kept separately for reproducibility.
        """
        start = time.perf_counter()
        model = self.model
        m = self.validate_parameter(m)
        if prediction is not None and weights is not None:
            raise ValueError('Specify prediction or weights, not both.')
        if prediction is None:
            raw = self.predict(m, weights)
        elif isinstance(prediction, dict):
            raw = self.pack_fields(prediction)
        else:
            raw = _array(prediction, model.W.dim(), 'prediction').copy()
        # UFL forms F and A already reference these mutable Functions.
        model.set_linearization(m, raw)
        uhat = model.u.vector().get_local().copy()
        bc_change = uhat - raw
        t = time.perf_counter()
        r = self._residual()
        A = df.assemble(model.A)  # exact derivative of all six residual equations
        rhs = r.copy()
        rhs *= -1.0
        for bc in model.homogeneous_bcs:
            bc.apply(A, rhs)  # zero correction on essential DOFs
        assembly_seconds = time.perf_counter() - t
        e = model.u.vector().copy()
        e.zero()
        t = time.perf_counter()
        solver = df.LUSolver(self.linear_solver)
        solver.set_operator(A)
        solver.solve(e, rhs)  # THE ONLY LINEAR SOLVE in this estimator
        solve_seconds = time.perf_counter() - t
        e_array = _array(e.get_local(), model.W.dim(), 'linear correction').copy()
        # Check the linearized equation before applying exact zero BC cleanup.
        defect = rhs.copy()
        A.mult(e, defect)
        defect.axpy(-1., rhs)
        defect_norm = float(defect.norm('l2'))
        residual_norm = float(rhs.norm('l2'))
        if not np.isfinite(defect_norm) or defect_norm > self.linear_atol + self.linear_rtol * residual_norm:
            raise RuntimeError(f'Linear correction failed residual check: {defect_norm:.6e}; RHS {residual_norm:.6e}')
        bc_error = float(np.max(np.abs(e_array[self.fixed]), initial=0.))
        e_array[self.fixed] = 0.0
        corrected = uhat + e_array
        if not np.isfinite(corrected).all():
            raise FloatingPointError('Nonfinite corrected state.')
        diagnostics = {
            'linear_solver': self.linear_solver,
            'residual_l2_before': residual_norm,
            'linear_defect_l2': defect_norm,
            'linear_relative_defect': _ratio(defect_norm, residual_norm),
            'raw_bc_violation_linf': float(np.max(np.abs(bc_change[self.fixed]), initial=0.)),
            'correction_bc_violation_before_cleanup_linf': bc_error,
            'assembly_seconds': assembly_seconds,
            'linear_solve_seconds': solve_seconds,
            'residual_l2_by_field_before': self._block_norms(r.get_local()),
        }
        if check_corrected:
            # Diagnostic only: assemble again, do NOT perform another solve.
            try:
                model.set_linearization(m, corrected)
                rc = self._residual().get_local()
                after = float(np.linalg.norm(rc))
                diagnostics.update(residual_l2_after=after,
                                   residual_ratio=_ratio(after, residual_norm),
                                   residual_l2_by_field_after=self._block_norms(rc))
            finally:
                model.set_linearization(m, uhat)
        diagnostics['total_seconds'] = time.perf_counter() - start
        return ErrorObservation(m.copy(), raw, uhat, e_array, corrected, diagnostics)

    def _block_norms(self, vector):
        return {name: float(np.linalg.norm(vector[idx]))
                for name, idx in zip(FIELDS, self.model.maps)}

    @staticmethod
    def _mass_norm(M, V, a):
        x = df.Function(V).vector(); set_vector(x, a)
        y = x.copy(); M.mult(x, y)
        return float(np.sqrt(max(0., x.inner(y))))

    def compare_reference(self, obs, reference=None):
        """Optional validation, using saved FE truth or an explicit nonlinear solve."""
        model = self.model
        if reference is None:
            try:
                reference = model.solve(obs.parameter)
            finally:
                model.set_linearization(obs.parameter, obs.prediction)
        truth = _array(reference, model.W.dim(), 'FE reference').copy()
        # Do not silently correct a reference with inconsistent essential BCs.
        if not np.allclose(truth[self.fixed], obs.prediction[self.fixed], rtol=0., atol=1e-8):
            raise ValueError('Reference does not satisfy the same prescribed displacement conditions.')
        true_error = truth - obs.prediction
        remainder = true_error - obs.error
        metrics = {}
        for name, V, M, idx in zip(FIELDS, model.spaces, model.mass, model.maps):
            norm = lambda a: self._mass_norm(M, V, a[idx])
            n_truth, n_error, n_est, n_rem = map(norm, (truth, true_error, obs.error, remainder))
            metrics[name] = dict(true_error_l2=n_error, estimated_error_l2=n_est,
                                 remaining_error_l2=n_rem,
                                 bno_relative_l2=_ratio(n_error, n_truth),
                                 corrected_relative_l2=_ratio(n_rem, n_truth),
                                 error_estimation_relative_l2=_ratio(n_rem, n_error),
                                 effectivity_index=_ratio(n_est, n_error))
        return truth, metrics

    def export(self, obs, output, *, reference=None, export_pvd=False, metadata=None):
        """Write full-order arrays and optional ParaView fields for one sample."""
        out = Path(output)
        if out.exists() and any(out.iterdir()):
            raise FileExistsError(f'Output directory not empty: {out}')
        out.mkdir(parents=True, exist_ok=True)
        arrays = dict(parameter=obs.parameter, prediction_raw_mixed=obs.prediction_raw,
                      prediction_mixed=obs.prediction, error_mixed=obs.error,
                      corrected_mixed=obs.corrected)
        for suffix, vector in [('prediction_raw', obs.prediction_raw), ('prediction', obs.prediction),
                               ('e_est', obs.error), ('corrected', obs.corrected)]:
            arrays.update({f'{name}_{suffix}': a for name, a in self.split_fields(vector).items()})
        diagnostics = dict(obs.diagnostics)
        if reference is not None:
            truth, metrics = self.compare_reference(obs, reference)
            diagnostics['reference_metrics'] = metrics
            true_error = truth - obs.prediction
            for suffix, vector in [('truth', truth), ('e_true', true_error),
                                   ('e_remaining', true_error - obs.error)]:
                arrays[suffix + '_mixed'] = vector
                arrays.update({f'{name}_{suffix}': a for name, a in self.split_fields(vector).items()})
        np.savez(out / 'error_observation.npz', **arrays)
        if export_pvd:
            df.File(str(out / 'parameter.pvd')) << as_function(self.model.Vm, obs.parameter, 'phi_f')
            for name, V in zip(FIELDS, self.model.spaces):
                for suffix in ('prediction', 'e_est', 'corrected', 'truth', 'e_true', 'e_remaining'):
                    key = f'{name}_{suffix}'
                    if key in arrays:
                        df.File(str(out / (key + '.pvd'))) << as_function(V, arrays[key], key)
        with (out / 'diagnostics.json').open('w') as f:
            json.dump({'diagnostics': diagnostics, 'metadata': metadata or {}}, f, indent=2, allow_nan=False)
        return diagnostics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('topology_data'))
    parser.add_argument('--checkpoint', type=Path, default=Path('bno_results/bno_checkpoint.pt'))
    parser.add_argument('--output', type=Path, default=Path('pde_error_results'))
    parser.add_argument('--device', default='cpu')
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--sample-index', type=int, help='Global index in parameter.npy (default: first test sample)')
    source.add_argument('--parameter', type=Path, help='External physical parameter vector (.npy)')
    parser.add_argument('--reference', choices=('none', 'saved', 'solve'), default='none',
                        help='Optional validation; solve incurs an additional nonlinear FE solve.')
    parser.add_argument('--linear-solver', default=None, help='Override model direct solver, e.g. mumps')
    parser.add_argument('--skip-corrected-residual', action='store_true')
    parser.add_argument('--export-pvd', action='store_true')
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(asctime)s | %(levelname)s | %(message)s')
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(f'Output directory not empty: {args.output}')
    if args.parameter is not None and args.reference == 'saved':
        parser.error('--reference saved requires a dataset sample index.')
    est = ResidualErrorEstimator.load(args.data, args.checkpoint, args.device,
                                      linear_solver=args.linear_solver)
    idx = None
    if args.parameter is not None:
        m = np.load(args.parameter, allow_pickle=False)
    else:
        X = np.load(args.data / 'parameter.npy', mmap_mode='r', allow_pickle=False)
        if args.sample_index is None:
            with np.load(args.data / 'reduced_data.npz', allow_pickle=False) as data:
                idx = int(data['test_indices'][0])
        else:
            idx = args.sample_index
        if not 0 <= idx < len(X):
            raise IndexError(f'Sample index must be in [0, {len(X)-1}]')
        m = np.array(X[idx], copy=True)
    obs = est.estimate(m, check_corrected=not args.skip_corrected_residual)
    ref = None
    if args.reference == 'saved':
        ref = np.array(np.load(args.data / 'state_mixed.npy', mmap_mode='r', allow_pickle=False)[idx], copy=True)
    elif args.reference == 'solve':
        LOG.info('Running optional nonlinear FE reference solve.')
        try:
            ref = est.model.solve(obs.parameter)
        finally:
            est.model.set_linearization(obs.parameter, obs.prediction)
    diagnostics = est.export(obs, args.output, reference=ref, export_pvd=args.export_pvd,
                             metadata={'sample_index': idx, 'parameter_path': str(args.parameter) if args.parameter else None,
                                       'checkpoint': str(args.checkpoint), 'data': str(args.data),
                                       'prediction': 'MAP, projected to prescribed BCs', 'reference': args.reference})
    LOG.info('Residual before %.6e | linear defect %.6e | solve %.3fs',
             diagnostics['residual_l2_before'], diagnostics['linear_defect_l2'], diagnostics['linear_solve_seconds'])
    if 'residual_l2_after' in diagnostics:
        LOG.info('Residual after %.6e | ratio %s', diagnostics['residual_l2_after'], diagnostics['residual_ratio'])
    LOG.info('Saved observation to %s', args.output)


if __name__ == '__main__':
    main()
