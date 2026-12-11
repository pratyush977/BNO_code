"""
Generate residual-informed training observations for a Gaussian process.
For each independent prior realization m, evaluate the pretrained MAP neural
operator and solve R_u(m, u_pred) e_est = -R(m, u_pred). Store both finite
element coefficients and pointwise observations of the correction. No reference
nonlinear forward solves are performed.
"""

import argparse
import json
import os
from pathlib import Path
import pickle
import time

import numpy as np
import torch
import dolfin as dl

from estimate_surrogate_error import (
    ObservationInterpolator,
    estimate_error,
    hp,
    load_surrogate,
    predict,
)
from nrd_model import (
    BottomBoundary,
    computeGammaDelta,
    make_source_term,
    nrd_settings,
    pde_varf,
)


def parse_args():
    """Read dataset generation and reproducibility settings."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data_file", default="./data/data.pkl")
    parser.add_argument("--checkpoint",
                        default="./training_result/surrogate_lrsfn_laplace.pt")
    parser.add_argument("--output_path", default="./error_data/")
    parser.add_argument("--n_samples", type=int, default=1000)
    parser.add_argument("--m_mean", type=float, default=0.0)
    parser.add_argument("--nx", type=int, default=26)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--n_output_bases", type=int, default=25,
                        help="Error POD rank; zero disables error POD.")
    parser.add_argument("--n_export", type=int, default=5,
                        help="Number of individual fields exported to ParaView.")
    parser.add_argument("--skip_paraview", action="store_true")
    args = parser.parse_args()
    if (args.n_samples < 1 or args.nx < 1 or args.n_output_bases < 0
            or args.n_export < 0 or not np.isfinite(args.m_mean)):
        parser.error("Invalid sample count, mesh size, mean, or basis count.")
    return args


def build_problem(nx, m_mean):
    """Construct the original PDE and prior without a nonlinear forward solve."""
    settings = nrd_settings()
    mesh = dl.RectangleMesh(dl.MPI.comm_world, dl.Point(0., 0.),
                            dl.Point(1., 1.), nx, nx)
    V = dl.FunctionSpace(mesh, "Lagrange", 1)
    Vm = dl.FunctionSpace(mesh, "Lagrange", 1)
    bc = [dl.DirichletBC(V, dl.Constant(0.), BottomBoundary())]
    bc0 = [dl.DirichletBC(V, dl.Constant(0.), BottomBoundary())]
    source = make_source_term(mesh)
    pde = hp.PDEVariationalProblem(
        [V, Vm, V], lambda u, m, p: pde_varf(u, m, p, source),
        bc, bc0, is_fwd_linear=False,
    )
    gamma, delta = computeGammaDelta(settings["corr_len"], settings["std"])
    mean = dl.interpolate(dl.Constant(m_mean), Vm).vector()
    prior = hp.BiLaplacianPrior(
        Vm, gamma, delta, mean=mean, Theta=None, robin_bc=True,
    )
    return pde, prior, V, Vm, bc, bc0


def error_pod(observations, bottom, rank):
    """Compute Euclidean POD on free observations with zero boundary rows."""
    free = ~bottom
    n = observations.shape[0]
    if rank == 0 or n < 2:
        return {}
    centered = observations[:, free] - observations[:, free].mean(axis=0)
    _, singular_values, vt = np.linalg.svd(centered, full_matrices=False)
    k = min(rank, n - 1, int(free.sum()))
    encoder = np.zeros((k, observations.shape[1]))
    encoder[:, free] = vt[:k]
    return dict(output_encoder=encoder, output_decoder=encoder.T.copy(),
                output_eigenvalues=singular_values[:k] ** 2 / (n - 1),
                n_output_bases=k)


def export_field(path, space, values, name):
    """Write a coefficient vector as a named finite element field."""
    field = dl.Function(space, name=name)
    field.vector().set_local(np.asarray(values))
    field.vector().apply("insert")
    dl.File(str(path)) << field


def save_dataset(path, result):
    """Atomically replace the dataset after successful generation."""
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as stream:
        pickle.dump(result, stream, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(temporary, path)


def main():
    args = parse_args()
    if dl.MPI.size(dl.MPI.comm_world) != 1:
        raise RuntimeError("Run in serial to preserve training DOF ordering.")
    output = Path(args.output_path)
    output.mkdir(parents=True, exist_ok=True)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    rng = hp.Random(seed=args.seed)

    # Restore the exact affine maps used during preliminary surrogate training.
    net, data, arrays, width = load_surrogate(args.data_file, args.checkpoint)
    encoder = arrays["input_encoder"]
    decoder = arrays["output_decoder"]
    center = arrays["parameter_mean"]
    shift = arrays["output_mean_shift"]
    nt = int(round(np.sqrt(shift.size)))
    if nt < 2 or nt * nt != shift.size:
        raise ValueError("Expected a square observation grid.")
    grid = np.linspace(0., 1., nt)
    targets = np.asarray(data.get("targets", [(x, y) for x in grid for y in grid]),
                         dtype=float)

    pde, prior, V, Vm, bc, bc0 = build_problem(args.nx, args.m_mean)
    if encoder.shape != (width[0], Vm.dim()) or center.shape != (Vm.dim(),):
        raise ValueError("Input reduction incompatible with parameter space.")
    if decoder.shape != (shift.size, width[-1]):
        raise ValueError("Output decoder incompatible with checkpoint.")
    interpolate = ObservationInterpolator(targets, V, nt)
    bottom = np.isclose(targets[:, 1], 0., atol=1e-12, rtol=0.)
    if not bottom.any() or bottom.all():
        raise ValueError("Missing boundary or interior observations.")
    if (not np.allclose(decoder[bottom], 0., atol=1e-12, rtol=0.)
            or not np.allclose(shift[bottom], 0., atol=1e-12, rtol=0.)):
        raise ValueError("Surrogate reconstruction violates bottom boundary.")
    parameter_coords = Vm.tabulate_dof_coordinates()
    if "parameter_dof_coordinates" in data:
        saved = np.asarray(data["parameter_dof_coordinates"])
        if saved.shape != parameter_coords.shape or not np.allclose(saved, parameter_coords):
            raise ValueError("Parameter DOF coordinates differ from training.")

    n = args.n_samples
    parameters = np.empty((n, Vm.dim()))
    errors = np.empty((n, V.dim()))
    observations = np.empty((n, targets.shape[0]))
    reduced = np.empty((n, width[0]))
    times = np.empty(n)
    boundary_dofs = np.array(sorted(bc0[0].get_boundary_values()), dtype=int)
    points = [dl.Point(float(x), float(y)) for x, y in targets]

    # Reuse prior vectors and interpolation space across independent samples.
    noise = dl.Vector(prior.R.mpi_comm())
    prior.init_vector(noise, "noise")
    mvec = dl.Vector(prior.R.mpi_comm())
    prior.init_vector(mvec, 0)
    start = time.perf_counter()

    for i in range(n):
        rng.normal(1.0, noise)
        prior.sample(noise, mvec)
        parameter = mvec.get_local()
        if not np.isfinite(parameter).all():
            raise FloatingPointError(f"Nonfinite parameter at sample {i}.")
        m = dl.Function(Vm, mvec)

        # Evaluate the MAP prediction, then perform one residual correction.
        t0 = time.perf_counter()
        values = predict(net, arrays, parameter)
        u = interpolate(values)
        for condition in bc:
            condition.apply(u.vector())
        e = estimate_error(pde, V, u, m, bc0)
        times[i] = time.perf_counter() - t0

        parameters[i] = parameter
        reduced[i] = encoder @ (parameter - center)
        errors[i] = e.vector().get_local()
        observations[i] = [e(point) for point in points]
        if not np.isfinite(errors[i]).all() or not np.isfinite(observations[i]).all():
            raise FloatingPointError(f"Nonfinite error at sample {i}.")
        # Reject substantive BC violations; eliminate only numerical roundoff.
        tolerance = 1e-12 + 1e-10 * np.max(np.abs(errors[i]))
        if (np.any(np.abs(errors[i, boundary_dofs]) > tolerance)
                or np.any(np.abs(observations[i, bottom]) > tolerance)):
            raise RuntimeError(f"Nonzero boundary correction at sample {i}.")
        errors[i, boundary_dofs] = 0.
        observations[i, bottom] = 0.

        if not args.skip_paraview and i < args.n_export:
            folder = output / f"sample_{i:04d}"
            folder.mkdir(exist_ok=True)
            export_field(folder / "m.pvd", Vm, parameters[i], "Parameter")
            export_field(folder / "e_est.pvd", V, errors[i], "EstimatedError")
        if (i + 1) % max(1, n // 20) == 0 or i + 1 == n:
            print(f"Sample {i+1}/{n} | prediction + estimate: {times[i]:.4f} s",
                  flush=True)

    # Preserve the training-time input origin. Store the new ensemble mean
    # separately so GP training and inference use identical coordinates.
    result = dict(
        parameter=parameters,
        error_estimated=errors,
        observable=observations,
        reduced_parameter=reduced,
        input_encoder=encoder,
        input_decoder=np.asarray(data.get("input_decoder", encoder.T)),
        n_input_bases=encoder.shape[0],
        parameter_mean=center,
        sampled_parameter_mean=parameters.mean(axis=0),
        observable_mean=observations.mean(axis=0),
        error_estimated_mean=errors.mean(axis=0),
        parameter_dof_coordinates=parameter_coords,
        error_dof_coordinates=V.tabulate_dof_coordinates(),
        targets=targets,
        boundary_dofs=boundary_dofs,
        output_boundary_indices=np.flatnonzero(bottom),
        output_free_indices=np.flatnonzero(~bottom),
        prediction_estimation_seconds=times,
        metadata=dict(**vars(args), ntargets=nt,
                      input_encoding="input_encoder @ (m - parameter_mean)",
                      error_definition="FE Newton correction at MAP surrogate"),
    )
    result.update(error_pod(observations, bottom, args.n_output_bases))
    save_dataset(output / "error_data.pkl", result)
    with (output / "config.json").open("w") as stream:
        json.dump(result["metadata"], stream, indent=2)
    np.save(output / "mean_error.npy", result["error_estimated_mean"])
    if not args.skip_paraview:
        export_field(output / "mean_error.pvd", V,
                     result["error_estimated_mean"], "MeanEstimatedError")

    print(f"Saved {output / 'error_data.pkl'}")
    print(f"Parameter: {parameters.shape}; FE error: {errors.shape}; "
          f"observed error: {observations.shape}; AS coordinates: {reduced.shape}")
    print(f"Mean prediction + estimation time: {times.mean():.4f} s")
    print(f"Total time: {time.perf_counter() - start:.2f} s")


if __name__ == "__main__":
    main()
