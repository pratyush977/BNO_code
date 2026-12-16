"""Generate residual-informed tumor error observations for GP training.

Input: physical (D, G) fields in a fixed CG1 DOF ordering, shape (N, 2, n_dof).
Output: e_est = one final-time residual correction, shape (N_err, n_dof).

Example:
    python generate_error_dataset.py --data-file data/tumor_dataset.npz \
        --training-dir training_result --output-dir error_data \
        --count 500 --dt 0.01 --K 0.025 --H 0.02 --same-training-pool

"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
from pathlib import Path
import time

import numpy as np

LOGGER = logging.getLogger(__name__)
TARGETS = ("u_T", "u_T_minus_1", "n_T")


def select_indices(n, count, seed, start=0, excluded=(), sequential=False):
    """Select distinct source indices reproducibly, without replacement."""
    if not 0 <= start < n or (count is not None and count <= 0):
        raise ValueError("Require 0 <= start < n and positive count.")
    available = np.setdiff1d(np.arange(start, n), np.asarray(excluded, dtype=int))
    if count is None:
        count = len(available)
    if not 0 < count <= len(available):
        raise ValueError(f"Requested {count} samples; only {len(available)} eligible.")
    if sequential:
        return available[:count]
    return np.random.default_rng(seed).choice(available, count, replace=False)


def excluded_indices(training_dir, n):
    """Union of train, validation and test indices for the SAME source pool.

    Index identity is meaningful only when the supplied archive has exactly
    the same sample ordering as the three surrogate training archives.
    """
    excluded = set()
    for target in TARGETS:
        path = Path(training_dir) / target / "test_predictions.npz"
        with np.load(path, allow_pickle=False) as data:
            for key in ("train_indices", "validation_indices", "test_indices"):
                if key not in data:
                    raise ValueError(f"Missing {key} in {path}.")
                idx = data[key]
                if idx.ndim != 1 or not np.issubdtype(idx.dtype, np.integer) or np.any((idx < 0) | (idx >= n)):
                    raise ValueError(f"Invalid {key} in {path}; verify source pool.")
                excluded.update(idx.tolist())
    return sorted(excluded)


def load_pool(path):
    """Load an input-only pool or a full FE dataset, without pickle."""
    with np.load(path, allow_pickle=False) as archive:
        data = {key: archive[key] for key in archive.files}
    if "inputs" not in data and "m" not in data:
        raise ValueError("Archive must contain inputs or m.")
    m = np.asarray(data.get("inputs", data.get("m")), dtype=np.float64)
    if m.ndim != 3 or m.shape[1] != 2 or min(m.shape) == 0:
        raise ValueError("Expected physical inputs with shape (N, 2, n_dof).")
    if not np.isfinite(m).all() or np.any(m < 0):
        raise ValueError("D and G must be finite and nonnegative physical fields.")
    if "input_names" in data and tuple(data["input_names"].astype(str)) != ("D", "G"):
        raise ValueError("Expected input channel order D, G.")
    if "formulation" in data and str(data["formulation"].item()) != "phase_field":
        raise ValueError("The estimator requires phase_field, not legacy, data.")
    return m, data


def sha256_file(path):
    """Fingerprint input data and checkpoints for reproducibility."""
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def atomic_savez(path, **arrays):
    """Publish the dataset only after its complete archive has been written."""
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    try:
        with tmp.open("wb") as handle:
            np.savez_compressed(handle, **arrays)
        tmp.replace(path)
    finally:
        if tmp.exists():
            tmp.unlink()


def save_mean_plot(path, mean_error):
    """Plot the mean error vector in dataset DOF order (not a spatial path)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 3.5), layout="constrained")
    ax.plot(np.arange(len(mean_error)), mean_error, linewidth=0.8)
    ax.axhline(0, color="0.5", linewidth=0.7)
    ax.set(xlabel="Spatial DOF index (dataset order)", ylabel="Mean estimated error",
           title="Mean residual-informed tumor error")
    fig.savefig(path, dpi=200)
    plt.close(fig)


def generate(args):
    """Generate observations using one reusable estimator and surrogate triplet."""
    import dolfin as df
    from pde_error import (ResidualConfig, TumorErrorEstimator, DofOrdering,
                           SurrogateTriplet, mesh_and_coordinates)

    if args.n_export < 0 or args.linear_tol <= 0 or not np.isfinite(args.linear_tol):
        raise ValueError("Require nonnegative n_export and finite positive linear_tol.")
    m, data = load_pool(args.data_file)
    config = ResidualConfig(args.dt, args.K, args.H, args.linear_solver,args.state_degree)
    for keys, expected in ((('dt',), args.dt), (('K', 'potential_coefficient'), args.K),
                           (('H', 'interface_length'), args.H)):
        for key in keys:
            if key in data and not np.isclose(float(data[key]), expected, rtol=1e-8, atol=1e-12):
                raise ValueError(f"Dataset {key} differs from residual configuration.")
    if "state_degree" in data and int(data["state_degree"]) != args.state_degree: raise ValueError("State-degree mismatch.")
    excluded = excluded_indices(args.training_dir, len(m)) if args.same_training_pool else []
    ids = select_indices(len(m), args.count, args.seed, args.start, excluded, args.sequential)
    if not args.same_training_pool:
        LOGGER.warning("No split exclusion requested. Ensure this pool is independent, or explicitly accept overlap.")
    mesh, coordinates = mesh_and_coordinates(data, args.mesh)
    V = df.FunctionSpace(mesh, "CG", 1)
    if V.dim() != m.shape[-1]:
        raise ValueError("Mesh and input DOF counts differ.")
    order = DofOrdering(V, coordinates)
    estimator = TumorErrorEstimator(V, config)
    surrogates = SurrogateTriplet(args.training_dir, V.dim(), args.device, coordinates, args.dt)

    # Require independent coordinate verification by default; older checkpoints
    # may not contain this metadata. Opt out only when ordering is known.
    for target in TARGETS:
        path = Path(args.training_dir) / target / "test_predictions.npz"
        verified = False
        if path.exists():
            with np.load(path, allow_pickle=False) as meta:
                verified = "coordinates" in meta or "dof_coordinates" in meta
                for key, expected in (("dt", args.dt), ("num_steps", data.get("num_steps"))):
                    if key in meta and expected is not None and not np.isclose(float(meta[key]), float(expected)):
                        raise ValueError(f"{target}: mismatched {key}.")
        if not verified and not args.allow_unverified_order:
            raise ValueError(f"{target}: missing training DOF coordinates; cannot verify ordering.")

    ref = data.get("outputs") if args.evaluate_reference else None
    if args.evaluate_reference:
        if ref is None or ref.shape != (len(m), 3, V.dim()):
            raise ValueError("Reference evaluation requires outputs (N, 3, n_dof).")
        if "output_names" in data and tuple(data["output_names"].astype(str)) != TARGETS:
            raise ValueError("Unexpected reference output channel order.")
        if not np.isfinite(ref[ids, 0]).all():
            raise ValueError("Selected reference fields contain nonfinite values.")

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    final = out / "error_dataset.npz"
    if final.exists() and not args.overwrite:
        raise FileExistsError(f"{final} exists; use a new output directory or --overwrite.")
    n, ndof = len(ids), V.dim()
    predictions = np.empty((n, 3, ndof), dtype=np.float64)
    errors = np.empty((n, ndof), dtype=np.float64)
    diagnostics = np.empty((n, 3), dtype=np.float64)
    start_time = time.perf_counter()
    LOGGER.info("Generating %d observations (%d DOFs each).", n, ndof)
    for row, i in enumerate(ids):
        try:
            pred = surrogates.predict(m[i])
            result = estimator.estimate(*order.to_fe(m[i]), *order.to_fe(pred))
            error = order.to_data(result.e_est.vector().get_local())
            diag = np.asarray([result.residual_before, result.residual_after,
                               result.linear_relative_residual])
            if not np.isfinite(error).all() or not np.isfinite(diag).all():
                raise RuntimeError("Nonfinite correction or diagnostics.")
            if diag[2] > args.linear_tol:
                raise RuntimeError(f"Linear relative residual {diag[2]:.3e} exceeds tolerance.")
        except Exception as exc:
            raise RuntimeError(f"Failed at source sample {i}; no new complete dataset published.") from exc
        predictions[row], errors[row], diagnostics[row] = pred, error, diag
        if diag[1] > diag[0]:
            LOGGER.warning("Sample %d: nonlinear residual increased; retaining observation.", i)
        LOGGER.info("%d/%d (source %d) | residual %.3e -> %.3e | linear defect %.3e",
                    row+1, n, i, *diag)
        if row < args.n_export:
            folder = out / "fields" / f"sample_{i:06d}"
            folder.mkdir(parents=True, exist_ok=True)
            for field in (result.u_pred, result.u_previous, result.nutrient,
                          result.e_est, result.u_corrected):
                df.File(str(folder / f"{field.name()}.pvd")) << field

    corrected = predictions[:, 0] + errors
    mean_error = errors.mean(axis=0)
    payload = dict(inputs=m[ids], e_est=errors, predictions=predictions,
                   u_T_pred=predictions[:, 0], u_T_minus_1_pred=predictions[:, 1],
                   n_T_pred=predictions[:, 2], u_T_corrected=corrected,
                   sample_indices=ids, dof_coordinates=coordinates,
                   mesh_coordinates=mesh.coordinates(), mesh_cells=mesh.cells(),
                   vertex_to_dof=order.to_fe_indices[df.vertex_to_dof_map(V)],
                   input_names=np.array(["D", "G"]), prediction_names=np.array(TARGETS),
                   target=np.array("e_est_u_T"), formulation=np.array("phase_field"),
                   dt=args.dt, K=args.K, H=args.H, state_degree=args.state_degree, mean_e_est=mean_error,
                   residual_before=diagnostics[:, 0], residual_after=diagnostics[:, 1],
                   linear_relative_residual=diagnostics[:, 2])
    if "num_steps" in data:
        payload["num_steps"] = data["num_steps"]
    summary = dict(n_samples=n, n_dof=ndof, n_excluded=len(excluded),
                   residual_decrease_fraction=float(np.mean(diagnostics[:, 1] < diagnostics[:, 0])),
                   max_linear_relative_residual=float(diagnostics[:, 2].max()),
                   elapsed_seconds=time.perf_counter()-start_time)
    if ref is not None:
        true = ref[ids, 0]
        actual_error = true - predictions[:, 0]
        denom = np.maximum(np.linalg.norm(true, axis=1), 1e-14)
        before = np.linalg.norm(actual_error, axis=1) / denom
        after = np.linalg.norm(true-corrected, axis=1) / denom
        payload.update(u_T_true=true, e_true=actual_error,
                       prediction_relative_l2=before, corrected_relative_l2=after)
        summary.update(mean_prediction_relative_l2=float(before.mean()),
                       mean_corrected_relative_l2=float(after.mean()))
    mean_field = estimator.field(order.to_fe(mean_error), "mean_e_est")
    df.File(str(out / "mean_e_est.pvd")) << mean_field
    save_mean_plot(out / "mean_e_est.png", mean_error)
    metadata = dict(config=vars(args), source_sha256=sha256_file(args.data_file),
                    mesh_sha256=sha256_file(args.mesh) if args.mesh else None,
                    checkpoints={target: sha256_file(Path(args.training_dir) / target /
                                 "surrogate_lrsfn_laplace.pt") for target in TARGETS},
                    summary=summary)
    atomic_savez(final, **payload)
    (out / "config.json").write_text(json.dumps(metadata, indent=2)+"\n")
    (out / "metrics.json").write_text(json.dumps(summary, indent=2)+"\n")
    LOGGER.info("Saved complete error dataset: %s", final)
    return final


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-file", required=True, help="NPZ parameter pool with mesh/DOF metadata")
    p.add_argument("--training-dir", default="training_result")
    p.add_argument("--output-dir", default="error_data")
    p.add_argument("--mesh", help="Original brain mesh XDMF, if not embedded")
    p.add_argument("--dt", type=float, default=1.0)
    p.add_argument("--K", type=float, default=0.025)
    p.add_argument("--H", type=float, default=0.01, help="Interface length H, not H squared")
    p.add_argument("--device", default="cpu")
    p.add_argument("--linear-solver", default="lu")
    p.add_argument("--state-degree",type=int,choices=(1,2),default=2)
    p.add_argument("--linear-tol", type=float, default=1e-7)
    p.add_argument("--count", type=int, default=512, help="Number of observations")
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--sequential", action="store_true", help="Select in source order, not randomly")
    p.add_argument("--same-training-pool", action="store_true", help="Exclude all three surrogates' train/validation/test indices; only if identical source sample ordering")
    p.add_argument("--evaluate-reference", action="store_true", help="Use FE outputs for diagnostics only")
    p.add_argument("--allow-unverified-order", action="store_true", help="Allow old checkpoints lacking coordinate metadata")
    p.add_argument("--n-export", type=int, default=5)
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args(argv)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    generate(parse_args())
