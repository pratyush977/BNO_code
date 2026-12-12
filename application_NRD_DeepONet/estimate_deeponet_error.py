"""Estimate VB-DeepONet inadequacy with a single linearized PDE solve.
"""
from __future__ import annotations

import argparse
import csv
import logging
import os
from pathlib import Path
import pickle
import time

import numpy as np
import torch

from generate_deeponet_data import (
    PointEvaluator, array_digest, atomic_json, build_problem,
    load_dependencies, residual_norm,
)
from train_vb_deeponet import load_vb_deeponet, predict_field

LOGGER = logging.getLogger(__name__)


def validation_seed(root_seed):
    """Use a separate random stream from pre/fit/test/error data generation."""
    return int(np.random.SeedSequence([root_seed, 9281]).generate_state(1)[0]) % (2**31 - 2) + 1


def checked_array(value, shape, name):
    """Check numerical data before transferring them into a FE vector."""
    array = np.asarray(value, dtype=np.float64)
    if array.shape != shape or not np.isfinite(array).all():
        raise ValueError(f"{name}: expected finite array of shape {shape}; got {array.shape}.")
    return array


def same_array(value, expected, name, tolerance=1e-10):
    """Reject incompatible coordinate or coefficient ordering."""
    array = checked_array(value, expected.shape, name)
    if not np.allclose(array, expected, atol=tolerance, rtol=0):
        raise ValueError(f"{name} does not match the reconstructed FE layout.")


def make_field(dl, space, coefficients, name):
    """Create a scalar FE function in the space's native coefficient order."""
    field = dl.Function(space, name=name)
    field.vector().set_local(checked_array(coefficients, (space.dim(),), name))
    field.vector().apply("insert")
    return field


def enforce_boundary(field, conditions, boundary_dofs, tolerance, strict=True):
    """Check homogeneous essential data and remove numerical boundary roundoff."""
    values = field.vector().get_local()
    maximum = float(np.max(np.abs(values[boundary_dofs])))
    scale = max(1.0, float(np.max(np.abs(values))))
    if strict and maximum > tolerance * scale:
        raise ValueError(f"{field.name()}: boundary violation {maximum:.3e}.")
    for condition in conditions:
        condition.apply(field.vector())
    field.vector().apply("insert")
    return maximum


def l2_norm(dl, field):
    """Physical L2 norm, not the Euclidean norm of nodal coefficients."""
    squared = float(dl.assemble(field * field * dl.dx))
    if not np.isfinite(squared) or squared < -1e-14:
        raise FloatingPointError("Invalid assembled L2 norm.")
    return float(np.sqrt(max(0., squared)))


def estimate_error(dl, hp, pde, space, u, m, bc0):
    """Compute one Newton correction at the surrogate, without a FE reference.

    assembles the state Jacobian at the supplied linearization point.
    Its incremental forward solver solves R_u e = -R. The zero adjoint is
    merely a placeholder required by setLinearizationPoint.
    """
    adjoint = pde.generate_state()
    adjoint.zero()
    point = [None] * 3
    point[hp.STATE] = u.vector().copy()
    point[hp.PARAMETER] = m.vector().copy()
    point[hp.ADJOINT] = adjoint
    pde.setLinearizationPoint(point, gauss_newton_approx=False)
    rhs = dl.assemble(pde.varf_handler(u, m, dl.TestFunction(space)))
    rhs *= -1.0
    for condition in bc0:
        condition.apply(rhs)
    correction = dl.Function(space, name="EstimatedError")
    pde.solveIncremental(correction.vector(), rhs, is_adj=False)
    correction.vector().apply("insert")
    checked_array(correction.vector().get_local(), (space.dim(),), "error correction")
    return correction


def predict_mean_on_mesh(model, branch, state_coordinates, n_samples, seed):
    """Return posterior mean and epistemic SE in physical solution units.

    Only conditional means are averaged: likelihood noise is not sampled.
    Reusing the same seed across parameters gives a fixed MC approximation
    of the preliminary posterior mean operator, useful for GP data generation.
    """
    prediction = predict_field(model, branch_input=branch,
                               coordinates=state_coordinates,
                               n_samples=n_samples, seed=seed,
                               full_covariance=False)
    mean = prediction["mean"].detach().cpu().numpy()
    epi = prediction["epistemic_variance"].detach().cpu().numpy()
    se = np.sqrt(np.maximum(epi, 0.0) / n_samples)
    return (checked_array(mean, (len(state_coordinates),), "posterior mean"),
            checked_array(se, mean.shape, "posterior mean Monte Carlo SE"))


def solve_reference(dl, hp, pde, V, m, bc, bc0, atol, rtol):
    """Solve the nonlinear PDE solely for validation; verify its residual."""
    reference = dl.Function(V, name="Reference")
    reference.vector().zero()
    for condition in bc:
        condition.apply(reference.vector())
    initial = residual_norm(dl, pde, V, reference, m, bc0)
    adjoint = pde.generate_state()
    adjoint.zero()
    point = [None] * 3
    point[hp.STATE] = reference.vector()
    point[hp.PARAMETER] = m.vector()
    point[hp.ADJOINT] = adjoint
    pde.solveFwd(reference.vector(), point)
    reference.vector().apply("insert")
    checked_array(reference.vector().get_local(), (V.dim(),), "FE reference")
    check_reference_residual(dl, pde, V, reference, m, bc0, initial, atol, rtol)
    return reference


def check_reference_residual(dl, pde, V, reference, m, bc0, initial, atol, rtol):
    """Do not report errors relative to an unconverged reference solution."""
    final = residual_norm(dl, pde, V, reference, m, bc0)
    if not np.isfinite([initial, final]).all() or final > atol + rtol * initial:
        raise RuntimeError(f"Reference FE residual {final:.3e} exceeds tolerance; check PDE convergence.")
    return final


def safe_ratio(numerator, denominator):
    """Return an undefined ratio as NaN for zero reference/error norm."""
    return float(numerator / denominator) if denominator > 1e-15 else float("nan")


def validation_metrics(dl, V, reference, prediction, correction, corrected):
    """Compare the residual correction with the actual surrogate inadequacy."""
    exact = make_field(dl, V, reference.vector().get_local() - prediction.vector().get_local(), "TrueError")
    remaining = make_field(dl, V, reference.vector().get_local() - corrected.vector().get_local(), "RemainingError")
    ne, nh, nr, nu = (l2_norm(dl, f) for f in (exact, correction, remaining, reference))
    metrics = dict(true_error_l2=ne, remaining_error_l2=nr, reference_l2=nu,
                   relative_prediction_error=safe_ratio(ne, nu),
                   relative_corrected_error=safe_ratio(nr, nu),
                   effectivity=safe_ratio(nh, ne),
                   relative_estimator_error=safe_ratio(nr, ne))
    return metrics, exact, remaining


def write_metrics(path, rows):
    """Atomically update the CSV after each completed realization."""
    temp = path.with_suffix(".csv.tmp")
    with temp.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temp, path)


def save_fields(dl, folder, fields, arrays, export_paraview):
    """Save native FE coefficient vectors and their pointwise counterparts."""
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(folder / "fields.npz", **arrays,
                        **{key: f.vector().get_local() for key, f in fields.items()})
    if export_paraview:
        for key, field in fields.items():
            dl.File(str(folder / f"{key}.pvd")) << field


def save_diagnostics(rows, output):
    """Plot measured error reduction, estimator effectivity and residual norms."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    x = np.arange(1, len(rows) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    if "relative_prediction_error" in rows[0]:
        for key, label in (("relative_prediction_error", "Preliminary"),
                           ("relative_corrected_error", "Residual corrected")):
            axes[0].semilogy(x, np.maximum([r[key] for r in rows], 1e-30), "o-", label=label)
        axes[0].set_ylabel("Relative FE L2 error")
    else:
        axes[0].semilogy(x, np.maximum([r["estimated_error_l2"] for r in rows], 1e-30), "o-", label="Estimated correction")
        axes[0].set_ylabel("FE L2 correction norm")
    for key, label in (("residual_before", "Preliminary"), ("residual_after", "Residual corrected")):
        axes[1].semilogy(x, np.maximum([r[key] for r in rows], 1e-30), "o-", label=label)
    axes[1].set_ylabel("Algebraic residual norm")
    for ax in axes:
        ax.set_xlabel("Sample")
        ax.grid(alpha=.25, which="both")
        ax.legend()
    fig.tight_layout()
    for extension in ("png", "pdf"):
        fig.savefig(output / f"error_diagnostics.{extension}", dpi=300)
    plt.close(fig)
    if "effectivity" in rows[0]:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(x, [r["effectivity"] for r in rows], "o-", label="Effectivity")
        ax.axhline(1., linestyle="--", label="Ideal")
        ax.set(xlabel="Sample", ylabel="Estimated / true L2 error")
        ax.grid(alpha=.25)
        ax.legend()
        fig.tight_layout()
        for extension in ("png", "pdf"):
            fig.savefig(output / f"effectivity.{extension}", dpi=300)
        plt.close(fig)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", default="./vb_deeponet_result/vb_deeponet.pt")
    parser.add_argument("--data_file", default=None, help="Optional independent FE dataset; reuse its stored parameter and state vectors.")
    parser.add_argument("--output_path", default="./deeponet_error_estimation/")
    parser.add_argument("--n_samples", type=int, default=512)
    parser.add_argument("--mc_samples", type=int, default=100)
    parser.add_argument("--mc_seed", type=int, default=1234, help="Shared posterior weight draws for all fields.")
    parser.add_argument("--seed", type=int, default=1234, help="Root seed for independent validation parameter sampling.")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--nx", type=int, default=None, help="Defaults to training mesh configuration.")
    parser.add_argument("--m_mean", type=float, default=None)
    parser.add_argument("--corr_len", type=float, default=None)
    parser.add_argument("--std", type=float, default=None)
    parser.add_argument("--bc_tol", type=float, default=1e-8)
    parser.add_argument("--residual_atol", type=float, default=1e-8)
    parser.add_argument("--residual_rtol", type=float, default=1e-6)
    parser.add_argument("--skip_reference", action="store_true")
    parser.add_argument("--skip_paraview", action="store_true")
    parser.add_argument("--overwrite", action="store_true", help="Allow replacing existing results (old unrelated files are not removed).")
    args = parser.parse_args(argv)
    if args.n_samples < 1 or args.mc_samples < 2 or min(args.seed, args.mc_seed) < 0:
        parser.error("Require positive sample count, >=2 MC samples and nonnegative seeds.")
    if args.nx is not None and args.nx < 1:
        parser.error("nx must be positive.")
    if not np.isfinite([args.bc_tol, args.residual_atol, args.residual_rtol]).all() or min(args.bc_tol, args.residual_atol, args.residual_rtol) < 0:
        parser.error("Tolerances must be finite and nonnegative.")
    return args


def main(argv=None):
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    dl, hp, nrd = load_dependencies()
    if dl.MPI.size(dl.MPI.comm_world) != 1:
        raise RuntimeError("Run in serial to preserve FE coefficient ordering.")
    dl.set_log_level(dl.LogLevel.ERROR)
    model, checkpoint = load_vb_deeponet(args.checkpoint, args.device)
    metadata = checkpoint.get("dataset_metadata", {})
    settings = nrd.nrd_settings()
    prior_settings = metadata.get("prior", {})
    nx = args.nx if args.nx is not None else int(metadata.get("nx", settings.get("nx", 26)))
    mean = args.m_mean if args.m_mean is not None else float(prior_settings.get("mean", 0.))
    corr = args.corr_len if args.corr_len is not None else float(prior_settings.get("corr_len", settings["corr_len"]))
    std = args.std if args.std is not None else float(prior_settings.get("std", settings["std"]))
    if nx < 1 or not np.isfinite([mean, corr, std]).all() or min(corr, std) <= 0:
        raise ValueError("Invalid mesh or prior configuration.")
    mesh, V, Vm, pde, prior, bc, bc0, _, _ = build_problem(dl, hp, nrd, nx, mean, corr, std)
    state_coords = V.tabulate_dof_coordinates().reshape(-1, 2).copy()
    param_coords = Vm.tabulate_dof_coordinates().reshape(-1, 2).copy()
    sensors = checked_array(checkpoint["sensor_coordinates"], (model.config["n_sensors"], 2), "checkpoint sensors")
    targets = np.asarray(checkpoint["targets"], dtype=np.float64)
    if targets.ndim != 2 or targets.shape[1] != 2 or not np.isfinite(targets).all() or not len(targets):
        raise ValueError("Invalid checkpoint targets.")
    if not all(np.all((a >= 0.) & (a <= 1.)) for a in (targets, sensors)):
        raise ValueError("Sensor and observation coordinates must lie in the unit square.")
    # Validate the reconstruction against the original dataset when the same
    # mesh resolution is used. Different resolutions are allowed for fresh fields.
    expected_digest = metadata.get("layout_sha256")
    if expected_digest and nx == metadata.get("nx"):
        digest = array_digest(param_coords, state_coords, mesh.coordinates(), mesh.cells(), sensors, targets)
        if digest != expected_digest:
            raise ValueError("Rebuilt mesh/coordinate fingerprint differs from training; inspect FEniCS DOF ordering.")
    boundary_dofs = np.array(sorted({int(k) for condition in bc0 for k in condition.get_boundary_values()}), dtype=int)
    if not len(boundary_dofs) or not np.allclose(state_coords[boundary_dofs, 1], 0., atol=1e-12, rtol=0):
        raise ValueError("Expected homogeneous bottom boundary DOFs.")
    sensor_eval = PointEvaluator(dl, hp, Vm, sensors)
    target_eval = PointEvaluator(dl, hp, V, targets)
    source_data = None
    if args.data_file:
        with open(args.data_file, "rb") as stream:
            source_data = pickle.load(stream)
        for key, expected in (("parameter_dof_coordinates", param_coords), ("state_dof_coordinates", state_coords),
                              ("sensor_coordinates", sensors), ("mesh_coordinates", mesh.coordinates()), ("mesh_cells", mesh.cells())):
            same_array(source_data[key], expected, key)
        n = len(source_data["parameter"])
        if args.n_samples > n:
            raise ValueError(f"Requested {args.n_samples} fields but only {n} are available.")
        if source_data.get("metadata", {}).get("stage") != "test":
            LOGGER.warning("Source dataset is not marked independent test data; check for training overlap.")
        # A saved split, when present, controls which fields can be validated.
        ids = np.asarray(source_data.get("split_indices", {}).get("test", []), dtype=int)
        if len(ids):
            if len(ids) < args.n_samples or np.any(ids < 0) or np.any(ids >= n) or len(np.unique(ids)) != len(ids):
                raise ValueError("Insufficient or invalid saved test indices.")
            selected = ids[:args.n_samples]
        else:
            selected = np.arange(args.n_samples)
    else:
        selected = np.arange(args.n_samples)
    seed = validation_seed(args.seed)
    rng = hp.Random(seed=seed)
    noise = dl.Vector(prior.R.mpi_comm())
    prior.init_vector(noise, "noise")
    mvec = dl.Vector(prior.R.mpi_comm())
    prior.init_vector(mvec, 0)
    output = Path(args.output_path)
    output.mkdir(parents=True, exist_ok=True)
    if (output / "metrics.csv").exists() and not args.overwrite:
        raise FileExistsError("Output already exists; use a new path or --overwrite.")
    atomic_json(output / "config.json", dict(vars(args), effective_parameter_seed=seed,
                effective_nx=nx, effective_prior={"mean": mean, "corr_len": corr, "std": std},
                linearization_point="MC posterior mean at state DOFs (CG1 interpolant)",
                correction="single incremental forward solve"))
    np.savez_compressed(output / "coordinates.npz", parameter_dof_coordinates=param_coords,
                        state_dof_coordinates=state_coords, sensor_coordinates=sensors,
                        targets=targets, boundary_dofs=boundary_dofs,
                        mesh_coordinates=mesh.coordinates(), mesh_cells=mesh.cells())
    rows = []
    for i, source_index in enumerate(selected):
        if source_data is None:
            rng.normal(1.0, noise)
            prior.sample(noise, mvec)
            parameter = mvec.get_local()
        else:
            parameter = source_data["parameter"][source_index]
        m = make_field(dl, Vm, parameter, "Parameter")
        t0 = time.perf_counter()
        branch = sensor_eval(m.vector())
        if i == 0:
            sensor_eval.verify_order(m, branch)
        if source_data is not None:
            same_array(source_data["branch_inputs"][source_index], branch, "saved branch inputs", tolerance=1e-8)
        prediction, mc_se = predict_mean_on_mesh(model, branch, state_coords, args.mc_samples, args.mc_seed)
        u = make_field(dl, V, prediction, "PosteriorMean")
        bc_violation = enforce_boundary(u, bc, boundary_dofs, args.bc_tol, strict=model.config["hard_bc"])
        if not model.config["hard_bc"] and bc_violation > args.bc_tol:
            LOGGER.warning("Sample %d: imposed essential BC on unconstrained surrogate (max %.3e).", i, bc_violation)
        t_pred = time.perf_counter() - t0
        before = residual_norm(dl, pde, V, u, m, bc0)
        t0 = time.perf_counter()
        e = estimate_error(dl, hp, pde, V, u, m, bc0)
        enforce_boundary(e, bc0, boundary_dofs, args.bc_tol)
        t_est = time.perf_counter() - t0
        corrected = make_field(dl, V, u.vector().get_local() + e.vector().get_local(), "CorrectedPrediction")
        after = residual_norm(dl, pde, V, corrected, m, bc0)
        if not np.isfinite([before, after]).all():
            raise FloatingPointError("Nonfinite nonlinear residual.")
        row = dict(sample=i, source_index=int(source_index), estimated_error_l2=l2_norm(dl, e),
                   residual_before=before, residual_after=after, residual_ratio=safe_ratio(after, before),
                   prediction_boundary_violation=bc_violation, posterior_mean_mc_se_rms=float(np.sqrt(np.mean(mc_se**2))),
                   prediction_seconds=t_pred, estimation_seconds=t_est)
        fields = dict(m=m, u_pred=u, error_estimated=e, u_corrected=corrected)
        if not args.skip_reference:
            t0 = time.perf_counter()
            if source_data is not None and "state" in source_data:
                ref = make_field(dl, V, source_data["state"][source_index], "Reference")
                enforce_boundary(ref, bc, boundary_dofs, args.bc_tol)
                zero = dl.Function(V)
                initial = residual_norm(dl, pde, V, zero, m, bc0)
                check_reference_residual(dl, pde, V, ref, m, bc0, initial, args.residual_atol, args.residual_rtol)
                row["reference_solved"] = 0
            else:
                ref = solve_reference(dl, hp, pde, V, m, bc, bc0, args.residual_atol, args.residual_rtol)
                enforce_boundary(ref, bc, boundary_dofs, args.bc_tol)
                row["reference_solved"] = 1
            row["reference_seconds"] = time.perf_counter() - t0
            scores, exact, remaining = validation_metrics(dl, V, ref, u, e, corrected)
            row.update(scores)
            fields.update(u_true=ref, error_true=exact, error_remaining=remaining)
        arrays = dict(branch_input=branch, posterior_mean_mc_se=mc_se, targets=targets)
        for key, field in fields.items():
            if key != "m":
                arrays[key + "_observable"] = target_eval(field.vector())
        if i == 0:
            target_eval.verify_order(e, arrays["error_estimated_observable"])
        save_fields(dl, output / f"sample_{i:04d}", fields, arrays, not args.skip_paraview)
        rows.append(row)
        write_metrics(output / "metrics.csv", rows)
        LOGGER.info("Sample %d/%d | estimator %.4e | residual %.4e -> %.4e%s", i+1, len(selected), row["estimated_error_l2"], before, after,
                    "" if args.skip_reference else f" | relative error {row['relative_prediction_error']:.3e} -> {row['relative_corrected_error']:.3e}")
    summary = {}
    for key in rows[0]:
        if key in ("sample", "source_index"):
            continue
        values = np.asarray([r[key] for r in rows], dtype=float)
        valid = values[np.isfinite(values)]
        summary[key] = {"mean": float(valid.mean()) if len(valid) else None,
                        "median": float(np.median(valid)) if len(valid) else None,
                        "n_valid": int(len(valid))}
    atomic_json(output / "summary.json", dict(n_samples=len(rows), metrics=summary))
    save_diagnostics(rows, output)
    LOGGER.info("Saved error estimates, metrics and diagnostics to %s", output)
    return output


if __name__ == "__main__":
    main()
