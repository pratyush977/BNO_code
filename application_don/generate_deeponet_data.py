"""Generate finite-element solution datasets for VB-DeepONet and RI-VB-DeepONet.

The branch network receives parameter values at fixed spatial sensors; the
trunk receives physical query coordinates. 
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
from pathlib import Path
import pickle
import sys
import time

import numpy as np

LOGGER = logging.getLogger(__name__)
STAGE_IDS = {"pre": 0, "fit": 1, "test": 2, "error": 3}
ROOT = Path(__file__).resolve().parent


def load_dependencies():
    """Import the local PDE implementation and legacy FE libraries on demand."""
    for path in (str(ROOT / "learning_utilities"),
                 os.environ.get("HIPPYLIB_PATH"),
                 os.environ.get("HIPPYLIB_BASE_DIR")):
        if path and path not in sys.path:
            sys.path.insert(0, path)
    import dolfin as dl
    import hippylib as hp
    import nrd_model as nrd
    return dl, hp, nrd


def cartesian_grid(n):
    """Return a fixed n-by-n grid on the unit square, x outer and y inner."""
    if n < 2:
        raise ValueError("Each sensor or target grid needs at least two points per axis.")
    axis = np.linspace(0.0, 1.0, n, dtype=np.float64)
    x, y = np.meshgrid(axis, axis, indexing="ij")
    return np.column_stack((x.ravel(), y.ravel()))


def stage_seed(root_seed, stage):
    """Derive distinct reproducible RNG seeds for offline data allocations."""
    # hIPPYlib versions may require a seed in the signed 32-bit range.
    ss = np.random.SeedSequence([root_seed, STAGE_IDS[stage]])
    return int(ss.generate_state(1)[0]) % (2**31 - 2) + 1


def split_fields(n, stage, seed, validation_fraction):
    """Partition complete fields; never split spatial points of one field."""
    indices = np.arange(n, dtype=np.int64)
    if stage == "test":
        return {"train": indices[:0], "validation": indices[:0], "test": indices}
    rng = np.random.default_rng(np.random.SeedSequence([seed, 812]))
    indices = rng.permutation(indices)
    n_val = int(round(n * validation_fraction))
    if validation_fraction > 0 and n > 1:
        n_val = min(n - 1, max(1, n_val))
    else:
        n_val = 0
    return {"train": indices[n_val:], "validation": indices[:n_val],
            "test": indices[:0]}


def build_problem(dl, hp, nrd, nx, m_mean, corr_len, std):
    """Build the original nonlinear residual and Gaussian prior.

    This follows generate_gp_error_dataset.py: a scalar CG1 discretization,
    the original source and weak form, and homogeneous bottom Dirichlet BC.
    The remaining boundary terms are determined by nrd.pde_varf.
    """
    mesh = dl.RectangleMesh(dl.MPI.comm_world, dl.Point(0., 0.),
                            dl.Point(1., 1.), nx, nx)
    V = dl.FunctionSpace(mesh, "Lagrange", 1)
    Vm = dl.FunctionSpace(mesh, "Lagrange", 1)
    bc = [dl.DirichletBC(V, dl.Constant(0.), nrd.BottomBoundary())]
    bc0 = [dl.DirichletBC(V, dl.Constant(0.), nrd.BottomBoundary())]
    source = nrd.make_source_term(mesh)
    pde = hp.PDEVariationalProblem(
        [V, Vm, V], lambda u, m, p: nrd.pde_varf(u, m, p, source),
        bc, bc0, is_fwd_linear=False,
    )
    gamma, delta = nrd.computeGammaDelta(corr_len, std)
    mean = dl.interpolate(dl.Constant(m_mean), Vm).vector()
    prior = hp.BiLaplacianPrior(Vm, gamma, delta, mean=mean,
                                Theta=None, robin_bc=True)
    return mesh, V, Vm, pde, prior, bc, bc0, gamma, delta


class PointEvaluator:
    """Reusable FE point-evaluation matrix in explicitly saved coordinate order."""

    def __init__(self, dl, hp, space, coordinates):
        self.dl = dl
        self.coordinates = np.ascontiguousarray(coordinates, dtype=np.float64)
        self.matrix = hp.assemblePointwiseObservation(space, self.coordinates)
        self.values = dl.Vector()
        self.matrix.init_vector(self.values, 0)
        if self.values.local_size() != len(self.coordinates):
            raise ValueError("Point-evaluation matrix has unexpected row count.")

    def __call__(self, vector):
        """Evaluate a scalar FE coefficient vector at all configured points."""
        self.matrix.mult(vector, self.values)
        return self.values.get_local()

    def verify_order(self, field, values):
        """Cross-check every point against direct FE evaluation once per dataset."""
        direct = np.array([field(self.dl.Point(float(x), float(y)))
                           for x, y in self.coordinates])
        if not np.allclose(direct, values, rtol=1e-8, atol=1e-10):
            raise ValueError("Point evaluator ordering does not match physical coordinates.")


def residual_norm(dl, pde, V, u, m, bc0):
    """Compute the algebraic weak residual norm on unconstrained DOFs."""
    residual = dl.assemble(pde.varf_handler(u, m, dl.TestFunction(V)))
    for condition in bc0:
        condition.apply(residual)
    return float(residual.norm("l2"))


def atomic_pickle(path, data):
    """Write a complete dataset before replacing the destination file."""
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as stream:
        pickle.dump(data, stream, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(temporary, path)


def atomic_json(path, data):
    """Write reproducibility metadata in a human-readable format."""
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def array_digest(*arrays):
    """Fingerprint coordinate ordering and mesh connectivity for later checks."""
    digest = hashlib.sha256()
    for array in arrays:
        arr = np.ascontiguousarray(array)
        digest.update(str(arr.shape).encode())
        digest.update(str(arr.dtype).encode())
        digest.update(arr.tobytes())
    return digest.hexdigest()


def generate(args):
    """Sample the prior, solve the PDE and collect branch/trunk training arrays."""
    dl, hp, nrd = load_dependencies()
    if dl.MPI.size(dl.MPI.comm_world) != 1:
        raise RuntimeError("Use a single MPI rank to preserve FE coefficient ordering.")
    dl.set_log_level(dl.LogLevel.ERROR)
    settings = nrd.nrd_settings()
    nx = args.nx if args.nx is not None else int(settings.get("nx", 26))
    n_targets = args.ntargets if args.ntargets is not None else int(settings.get("ntargets", 26))
    corr_len = float(settings["corr_len"] if args.corr_len is None else args.corr_len)
    std = float(settings["std"] if args.std is None else args.std)
    if nx < 1 or n_targets < 2 or not np.isfinite([corr_len, std]).all() or min(corr_len, std) <= 0:
        raise ValueError("Invalid FE mesh, target grid or prior settings.")

    # One independent prior stream for each stage. Reusing the root seed does
    # not reuse the same prior stream for pre, fit, test and error datasets.
    seed = stage_seed(args.seed, args.stage)
    np.random.seed(seed)
    rng = hp.Random(seed=seed)
    output = Path(args.output_path) / args.stage
    output.mkdir(parents=True, exist_ok=True)
    path = output / "data.pkl"
    if path.exists() and not args.overwrite:
        raise FileExistsError(f"{path} exists. Use --overwrite to replace it.")

    mesh, V, Vm, pde, prior, bc, bc0, gamma, delta = build_problem(
        dl, hp, nrd, nx, args.m_mean, corr_len, std)
    sensors = cartesian_grid(args.nsensors)
    targets = cartesian_grid(n_targets)
    parameter_coords = Vm.tabulate_dof_coordinates().reshape(-1, 2).copy()
    state_coords = V.tabulate_dof_coordinates().reshape(-1, 2).copy()
    mesh_coords = mesh.coordinates().copy()
    mesh_cells = mesh.cells().copy()
    boundary = np.isclose(targets[:, 1], 0., atol=1e-12, rtol=0.)
    boundary_dofs = np.array(sorted(bc0[0].get_boundary_values()), dtype=np.int64)
    if not boundary.any() or not boundary_dofs.size:
        raise ValueError("The expected homogeneous bottom boundary was not found.")

    evaluate_m = PointEvaluator(dl, hp, Vm, sensors)
    evaluate_u = PointEvaluator(dl, hp, V, targets)
    n = args.n_samples
    parameters = np.empty((n, Vm.dim()), dtype=np.float64)
    states = np.empty((n, V.dim()), dtype=np.float64)
    branch_inputs = np.empty((n, len(sensors)), dtype=np.float64)
    observations = np.empty((n, len(targets)), dtype=np.float64)
    solve_seconds = np.empty(n, dtype=np.float64)
    residuals = np.empty(n, dtype=np.float64)

    # Allocate vectors and FE functions once and reuse for every realization.
    noise = dl.Vector(prior.R.mpi_comm())
    prior.init_vector(noise, "noise")
    mvec = dl.Vector(prior.R.mpi_comm())
    prior.init_vector(mvec, 0)
    uvec = pde.generate_state()
    adjoint = pde.generate_state()
    adjoint.zero()
    m_field = dl.Function(Vm, name="Parameter")
    u_field = dl.Function(V, name="Solution")
    start = time.perf_counter()
    for i in range(n):
        rng.normal(1.0, noise)
        prior.sample(noise, mvec)
        parameters[i] = mvec.get_local()
        if not np.isfinite(parameters[i]).all():
            raise FloatingPointError(f"Nonfinite parameter at sample {i}.")
        m_field.vector().set_local(parameters[i])
        m_field.vector().apply("insert")
        branch_inputs[i] = evaluate_m(mvec)

        # Start each nonlinear solve from the same zero state; do not use the
        # preceding realization as an initial guess. This avoids order effects.
        uvec.zero()
        for condition in bc:
            condition.apply(uvec)
        u_field.vector().zero()
        initial_residual = residual_norm(dl, pde, V, u_field, m_field, bc0)
        t0 = time.perf_counter()
        pde.solveFwd(uvec, [uvec, mvec, adjoint])
        solve_seconds[i] = time.perf_counter() - t0
        states[i] = uvec.get_local()
        u_field.vector().set_local(states[i])
        u_field.vector().apply("insert")
        observations[i] = evaluate_u(uvec)
        residuals[i] = residual_norm(dl, pde, V, u_field, m_field, bc0)
        if not (np.isfinite(branch_inputs[i]).all() and np.isfinite(states[i]).all()
                and np.isfinite(observations[i]).all() and np.isfinite(residuals[i])
                and np.isfinite(initial_residual)):
            raise FloatingPointError(f"Nonfinite solution or observations at sample {i}.")
        limit = args.residual_atol + args.residual_rtol * initial_residual
        if residuals[i] > limit:
            raise RuntimeError(f"Sample {i}: residual {residuals[i]:.3e} exceeds {limit:.3e}; "
                               "inspect nonlinear solver convergence before using this field.")
        scale = max(1., float(np.max(np.abs(states[i]))))
        if (np.max(np.abs(states[i, boundary_dofs])) > args.bc_tol * scale or
                np.max(np.abs(observations[i, boundary])) > args.bc_tol * scale):
            raise ValueError(f"Sample {i} violates the bottom Dirichlet boundary.")
        if i == 0:
            evaluate_m.verify_order(m_field, branch_inputs[i])
            evaluate_u.verify_order(u_field, observations[i])
        # Remove boundary roundoff in the exported point observations only.
        observations[i, boundary] = 0.

        if i < args.n_export:
            folder = output / "paraview" / f"sample_{i:05d}"
            folder.mkdir(parents=True, exist_ok=True)
            dl.File(str(folder / "m.pvd")) << m_field
            dl.File(str(folder / "u.pvd")) << u_field
        if i == 0 or (i + 1) % max(1, n // 20) == 0 or i + 1 == n:
            LOGGER.info("%s %d/%d | FE solve %.3fs | residual %.3e",
                        args.stage, i + 1, n, solve_seconds[i], residuals[i])

    splits = split_fields(n, args.stage, seed, args.validation_fraction)
    metadata = {
        "schema_version": 1, "architecture": "VB-DeepONet", "stage": args.stage,
        "layout": "Cartesian product: branch_inputs[i], trunk_inputs[j], observable[i,j]",
        "coordinate_order": "x outer, y inner", "domain": [[0., 1.], [0., 1.]],
        "nx": nx, "nsensors": args.nsensors, "ntargets": n_targets,
        "n_samples": n, "n_branch_inputs": len(sensors), "n_trunk_inputs": 2,
        "n_targets": len(targets), "parameter_space": "CG1", "state_space": "CG1",
        "prior": {"type": "BiLaplacian", "mean": args.m_mean,
                  "corr_len": corr_len, "std": std, "gamma": float(gamma),
                  "delta": float(delta), "robin_bc": True, "Theta": None},
        "boundary_condition": "homogeneous Dirichlet at y=0; otherwise original weak form",
        "root_seed": args.seed, "effective_seed": seed,
        "residual_atol": args.residual_atol, "residual_rtol": args.residual_rtol,
        "boundary_tolerance": args.bc_tol,
        "layout_sha256": array_digest(parameter_coords, state_coords, mesh_coords,
                                       mesh_cells, sensors, targets),
        "elapsed_seconds": time.perf_counter() - start,
        "split_sizes": {key: len(value) for key, value in splits.items()},
    }
    dataset = {
        "parameter": parameters, "state": states,
        "branch_inputs": branch_inputs, "trunk_inputs": targets,
        "observable": observations, "sensor_coordinates": sensors,
        "targets": targets, "parameter_dof_coordinates": parameter_coords,
        "state_dof_coordinates": state_coords, "mesh_coordinates": mesh_coords,
        "mesh_cells": mesh_cells, "boundary_dofs": boundary_dofs,
        "output_boundary_indices": np.flatnonzero(boundary),
        "output_free_indices": np.flatnonzero(~boundary),
        "split_indices": splits, "solve_seconds": solve_seconds,
        "residual_norm": residuals, "metadata": metadata,
    }
    atomic_pickle(path, dataset)
    atomic_json(output / "metadata.json", metadata)
    np.savez_compressed(output / "coordinates.npz", sensors=sensors, targets=targets,
                        parameter_dof_coordinates=parameter_coords,
                        state_dof_coordinates=state_coords,
                        mesh_coordinates=mesh_coords, mesh_cells=mesh_cells)
    LOGGER.info("Saved %s", path)
    LOGGER.info("Branch %s | trunk %s | observations %s | full FE parameter %s",
                branch_inputs.shape, targets.shape, observations.shape, parameters.shape)
    return path


def parse_args(argv=None):
    """Read and validate the command-line configuration."""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", choices=("pre", "fit", "test"), default="pre")
    parser.add_argument("--output_path", default="./data_deeponet")
    parser.add_argument("--n_samples", type=int, default=1024)
    parser.add_argument("--nx", type=int, default=None, help="FE elements per axis; default from nrd_settings.")
    parser.add_argument("--nsensors", type=int, default=40, help="Branch sensors per axis.")
    parser.add_argument("--ntargets", type=int, default=None, help="Trunk points per axis; default from nrd_settings.")
    parser.add_argument("--m_mean", type=float, default=0.)
    parser.add_argument("--corr_len", type=float, default=None, help="Override the original prior correlation length.")
    parser.add_argument("--std", type=float, default=None, help="Override the original prior standard deviation.")
    parser.add_argument("--seed", type=int, default=1234, help="Root seed; stage-specific streams are derived internally.")
    parser.add_argument("--validation_fraction", type=float, default=0.1)
    parser.add_argument("--residual_atol", type=float, default=1e-8)
    parser.add_argument("--residual_rtol", type=float, default=1e-6)
    parser.add_argument("--bc_tol", type=float, default=1e-8)
    parser.add_argument("--n_export", type=int, default=5, help="Number of ParaView field pairs; zero disables export.")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    if (args.n_samples < 1 or args.nsensors < 2 or args.n_export < 0 or args.seed < 0
            or (args.nx is not None and args.nx < 1)
            or (args.ntargets is not None and args.ntargets < 2)):
        parser.error("Invalid sample count, grid size, export count or seed.")
    numbers = [args.m_mean, args.validation_fraction, args.residual_atol,
               args.residual_rtol, args.bc_tol]
    if not np.isfinite(numbers).all() or not 0 <= args.validation_fraction < 1:
        parser.error("Validation fraction must be in [0, 1); numerical settings must be finite.")
    if min(args.residual_atol, args.residual_rtol) < 0 or args.bc_tol <= 0:
        parser.error("Residual tolerances must be nonnegative and BC tolerance positive.")
    return args


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    generate(parse_args())


if __name__ == "__main__":
    main()
