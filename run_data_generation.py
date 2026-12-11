"""
Generate reaction-diffusion training data and construct reduced bases.
Input reduction uses active subspace. Output reduction uses boundary-constrained POD.
"""

import os
import glob
import pickle
import time
import sys
import numpy as np
import dolfin as dl
dl.set_log_level(dl.LogLevel.ERROR)
from mpi4py import MPI

# Absolute paths setup
current_dir = os.path.dirname(os.path.abspath(__file__))
hippylib_path = os.environ.get("HIPPYLIB_PATH")
if hippylib_path and hippylib_path not in sys.path:
    sys.path.append(hippylib_path)
import hippylib as hp

sys.path.insert(0, os.path.join(current_dir, "learning_utilities"))

from data_generation import generate_data_serial, data_generation_settings
from nrd_model import nrd_model, nrd_settings


def split_mpi_comm(
    comm: MPI.Intracomm, size_1: int, size_2: int
) -> tuple[MPI.Intracomm, MPI.Intracomm]:
    """Split a communicator into mesh and sampling communicators."""
    if not comm.size == size_1 * size_2:
        raise Exception(
            "Communicator size is not divisible by product of size_1 and size_2"
        )
    key = comm.rank % size_1
    color = comm.rank // size_1
    comm_1 = comm.Split(color=color, key=key)
    comm_2 = comm.Split(color=key, key=color)
    return comm_1, comm_2


def constrained_output_pod(samples, targets, rank):
    """Compute a centered POD basis satisfying the homogeneous bottom BC."""
    samples = np.asarray(samples, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.float64)
    if samples.ndim != 2 or targets.shape != (samples.shape[1], 2):
        raise ValueError("Observation coordinates and snapshot columns do not match.")
    if samples.shape[0] < 2 or rank < 1 or not np.isfinite(samples).all():
        raise ValueError("Invalid snapshots or requested rank.")
    bottom = np.isclose(targets[:, 1], 0.0, atol=1e-12, rtol=0)
    free = ~bottom
    if not bottom.any() or not free.any():
        raise ValueError("Expected bottom boundary and free observation points.")
    violation = np.max(np.abs(samples[:, bottom]))
    print(f"Maximum original boundary value: {violation:.3e}")
    if violation > 1e-8 * max(1.0, np.max(np.abs(samples))):
        raise ValueError("Snapshots violate bottom BC: check observation ordering or noise.")
    mean = np.zeros(samples.shape[1])
    mean[free] = samples[:, free].mean(axis=0)
    _, s, vt = np.linalg.svd(samples[:, free] - mean[free], full_matrices=False)
    r = min(rank, samples.shape[0]-1, int(free.sum()))
    encoder = np.zeros((r, samples.shape[1]))
    encoder[:, free] = vt[:r]
    decoder = encoder.T.copy()
    assert np.all(decoder[bottom] == 0) and np.all(mean[bottom] == 0)
    assert np.allclose(encoder @ decoder, np.eye(r))
    print(f"Boundary points: {bottom.sum()}, free points: {free.sum()}, POD rank: {r}")
    return mean, encoder, decoder, s[:r]**2/(samples.shape[0]-1), bottom


def observation_targets(data, ntargets=26):
    """Return observation coordinates in the dataset ordering."""
    # Prefer saved coordinates; otherwise reproduce nrd_model.py ordering.
    if "targets" in data:
        return np.asarray(data["targets"])
    grid = np.linspace(0., 1., ntargets)
    return np.array([(x, y) for x in grid for y in grid])


def active_subspace(model, parameters, observables, targets, rank,
                    n_as_samples=100, n_probes=32, seed=42):
    
    
    parameters = np.asarray(parameters, dtype=float)
    observables = np.asarray(observables, dtype=float)
    if parameters.ndim != 2 or observables.shape != (len(parameters), len(targets)):
        raise ValueError("Inconsistent parameter and observation snapshot shapes.")
    if not np.isfinite(parameters).all() or not np.isfinite(observables).all():
        raise ValueError("Snapshots must be finite.")
    if min(rank, n_as_samples, n_probes) < 1:
        raise ValueError("Rank, sample count and probe count must be positive.")

    problem = getattr(model, "problem", model)
    required = ("generate_state", "generate_parameter", "solveFwd",
                "setLinearizationPoint", "apply_ij", "solveIncremental")
    if not all(callable(getattr(problem, name, None)) for name in required):
        raise TypeError("Adapt the PDE interface in active_subspace to nrd_model.")
    if not hasattr(problem, "Vh"):
        raise TypeError("The PDE problem must expose its finite element spaces as Vh.")

    # Assemble the observation operator in exactly the saved coordinate order.
    B = hp.assemblePointwiseObservation(problem.Vh[hp.STATE], targets)
    u = problem.generate_state()
    m = problem.generate_parameter()
    p = problem.generate_state()
    rhs = problem.generate_state()
    gradient = problem.generate_parameter()
    if m.local_size() != parameters.shape[1] or MPI.COMM_WORLD.size != 1:
        raise ValueError("Expected serial parameter vectors in dataset DOF ordering.")
    z = dl.Vector()
    B.init_vector(z, 0)
    predicted = dl.Vector()
    B.init_vector(predicted, 0)
    if z.local_size() != observables.shape[1]:
        raise ValueError("Observation operator and dataset dimensions differ.")

    rng = np.random.default_rng(seed)
    indices = rng.choice(len(parameters), min(n_as_samples, len(parameters)),
                         replace=False)
    n_rows = len(indices) * n_probes
    if rank > min(n_rows, parameters.shape[1]):
        raise ValueError("Requested rank exceeds the available sensitivity dimensions.")
    sensitivities = np.empty((n_rows, parameters.shape[1]), dtype=np.float64)
    row = 0
    for i, index in enumerate(indices):
        m.set_local(parameters[index])
        m.apply("insert")
        u.zero()
        p.zero()
        x = [u, m, p]
        problem.solveFwd(u, x)
        B.mult(u, predicted)
        # Detect incompatible observation operators, DOF ordering or noisy data.
        if not np.allclose(predicted.get_local(), observables[index],
                           rtol=1e-5, atol=1e-7):
            raise ValueError("Recomputed observations do not match saved snapshots. "
                             "Check the observation map, DOF ordering and noise.")
        problem.setLinearizationPoint(x, True)
        for _ in range(n_probes):
            z.set_local(rng.choice([-1.0, 1.0], size=z.local_size()))
            z.apply("insert")
            B.transpmult(z, rhs)
            p.zero()
            # A.T p = B.T z; J.T z = -C.T p, with A=R_u and C=R_m.
            problem.solveIncremental(p, rhs, True)
            problem.apply_ij(hp.PARAMETER, hp.ADJOINT, p, gradient)
            sensitivities[row] = -gradient.get_local()
            row += 1
        print(f"Active subspace: {i + 1}/{len(indices)} parameter samples")

    if not np.isfinite(sensitivities).all():
        raise ValueError("Non-finite adjoint sensitivities encountered.")
    # E[z z.T] = I; hence G.T G / n_rows estimates E[J.T J].
    _, singular_values, vt = np.linalg.svd(sensitivities, full_matrices=False)
    eigenvalues = singular_values**2 / n_rows
    if eigenvalues[0] <= 0 or singular_values[rank - 1] <= (
            np.finfo(float).eps * max(sensitivities.shape) * singular_values[0]):
        raise ValueError("Requested active subspace rank exceeds numerical rank.")
    encoder = vt[:rank].copy()
    decoder = encoder.T.copy()
    fraction = eigenvalues[:rank].sum() / eigenvalues.sum()
    print(f"Active sensitivity energy retained: {100 * fraction:.4f}%")
    return encoder, decoder, eigenvalues, indices


def run_reduction(output_path, model, n_input_bases=50, n_output_bases=50,
                  ntargets=26, n_as_samples=100, n_probes=32, seed=42):
    """
    Construct active-subspace input and POD output bases.
    """
    pkl_files = glob.glob(os.path.join(output_path, "*_data_set.pkl"))
    if not pkl_files:
        raise FileNotFoundError(f"No dataset pickle files found in {output_path}")
    latest_file = max(pkl_files, key=os.path.getmtime)
    print(f"Loading dataset for reduction from: {latest_file}")

    with open(latest_file, "rb") as f:
        data = pickle.load(f)

    param_samples = data["parameter"]       # Shape: (n_samples, num_dofs)
    observable_samples = data["observable"] # Shape: (n_samples, n_targets)
    n_samples = param_samples.shape[0]
    if n_samples < 2:
        raise ValueError(f"Need at least 2 samples for SVD reduction, got {n_samples}")

    k_in = min(n_input_bases, param_samples.shape[1])
    k_out = min(n_output_bases, n_samples)

    print(f"Running reduction on {n_samples} samples (input bases={k_in}, output bases={k_out})...")

    targets = observation_targets(data, ntargets)
    obs_mean, output_encoder, output_decoder, output_eigenvalues, bottom = constrained_output_pod(
        observable_samples, targets, k_out)
    k_out = output_encoder.shape[0]
    data["targets"] = targets
    data["output_boundary_indices"] = np.flatnonzero(bottom)
    data["output_free_indices"] = np.flatnonzero(~bottom)
    # Remove only numerical roundoff on the homogeneous boundary.
    data["observable"] = np.asarray(observable_samples).copy()
    data["observable"][:, bottom] = 0.0

    # Construct the input basis from PDE sensitivities, not input variance.
    param_mean = np.mean(param_samples, axis=0)
    input_encoder_matrix, input_decoder_matrix, input_eigenvalues, as_indices = (
        active_subspace(model, param_samples, observable_samples, targets, k_in,
                        n_as_samples=n_as_samples, n_probes=n_probes, seed=seed)
    )
    data["input_reduction_method"] = "adjoint_randomized_active_subspace"
    data["input_eigenvalues_full"] = input_eigenvalues
    data["active_subspace_sample_indices"] = as_indices
    data["active_subspace_n_probes"] = n_probes
    data["active_subspace_seed"] = seed

    # 3. Update dataset dictionary with reduction components
    data["input_eigenvalues"] = input_eigenvalues[:k_in]
    data["input_decoder"] = input_decoder_matrix
    data["input_encoder"] = input_encoder_matrix
    data["output_eigenvalues"] = output_eigenvalues[:k_out]
    data["output_decoder"] = output_decoder
    data["output_encoder"] = output_encoder
    data["observable_mean"] = obs_mean
    data["parameter_mean"] = param_mean
    data["n_input_bases"] = k_in
    data["n_output_bases"] = k_out

    # 4. Save updated dataset back to the pickle file
    with open(latest_file, "wb") as f:
        pickle.dump(data, f)

    print(f"Reduction complete! Bases, encoders, decoders, and eigenvalues saved to: {latest_file}")


if __name__ == "__main__":
    time0 = time.time()

    # Fixed prior mean for all independently sampled parameter fields.
    m_mean = 0.0

    model_settings = nrd_settings()
    # Keep the existing settings interface; equal bounds fix the prior mean.
    model_settings["m_mean_min"] = m_mean
    model_settings["m_mean_max"] = m_mean
    model_settings["output_path"] = "./data/"
    model_settings["save_setup"] = True

    data_settings = data_generation_settings()
    data_settings["n_samples"] = 5000
    data_settings["m_mean_min"] = m_mean
    data_settings["m_mean_max"] = m_mean
    data_settings["output_path"] = "./data/"
    data_settings["verbose"] = True

    comm_mesh, comm_sampler = split_mpi_comm(MPI.COMM_WORLD, 1, 1)

    # Step 1: Build the reaction-diffusion model and sample data at a fixed prior mean.
    model, _ = nrd_model(comm_mesh, model_settings)
    generate_data_serial(model, data_settings)

    # Step 2: Run input and output reduction on the generated dataset
    run_reduction(
        data_settings["output_path"], model,
        n_input_bases=25, n_output_bases=25,
        ntargets=model_settings["ntargets"],
        n_as_samples=100, n_probes=32, seed=42,
    )

    print(f"Total execution time: {time.time() - time0:.2f} seconds")
