"""Train the Sobolev-informed SVGP inadequacy model for RI-VB-DeepONet.

The product covariance combines a normalized H1 functional RBF kernel and a
spatial Matern-5/2 kernel. A whitened, full-covariance Gaussian variational
posterior is optimized by minibatch ELBO maximization in PyTorch. The model
uses the full, fixed CG1 finite element basis by default. The optional
active-subspace mode is retained for compatibility with the latent-space workflow.


Example:
    python train_gp_inadequacy.py --data_file deeponet_error_data/error_data.pkl \
        --output_path deeponet_gp_result --n_inducing 256 --epochs 100 \
        --enforce_bottom_bc

Only load trusted pickle files and checkpoints.
"""

import argparse
import csv
import json
import math
import os
import pickle
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def load_data(path):
    """Read the field-wise dataset and validate the observation ordering."""
    with open(path, "rb") as stream:
        data = pickle.load(stream)
    m = np.asarray(data["parameter"], dtype=np.float64)
    y = np.asarray(data["observable"], dtype=np.float64)
    x = np.asarray(data["targets"], dtype=np.float64)
    coords = np.asarray(data["parameter_dof_coordinates"], dtype=np.float64)
    if (m.ndim != 2 or y.ndim != 2 or x.shape != (y.shape[1], 2)
            or coords.shape != (m.shape[1], 2) or len(m) != len(y)
            or len(m) < 3 or not y.shape[1] or not m.shape[1]):
        raise ValueError("Expected aligned parameter, observable and coordinate arrays.")
    if not all(np.isfinite(a).all() for a in (m, y, x, coords)):
        raise ValueError("Dataset contains nonfinite values.")
    if np.any(x < -1e-10) or np.any(x > 1 + 1e-10):
        raise ValueError("This implementation assumes the unit-square domain.")
    if len(np.unique(x, axis=0)) != len(x) or len(np.unique(coords, axis=0)) != len(coords):
        raise ValueError("Spatial target and CG1 DOF coordinates must be unique.")
    return data, m, y, x, coords


def assemble_cg1_from_connectivity(vertices, cells, dof_coords):
    """Assemble exact P1 mass and stiffness matrices on saved triangles.

    The local mass matrix is A/12 * (I + 11^T). The local stiffness
    matrix is A * grad(phi) @ grad(phi).T. Vertex IDs are mapped to the
    original coefficient ordering using a checked coordinate bijection.
    No FEniCS installation or assumption about triangle diagonals is needed.
    """
    from scipy.spatial import cKDTree

    vertices = np.asarray(vertices, dtype=np.float64)
    cells = np.asarray(cells)
    if (vertices.shape != dof_coords.shape or not np.isfinite(vertices).all()
            or cells.ndim != 2 or cells.shape[1] != 3 or len(cells) == 0
            or not np.issubdtype(cells.dtype, np.integer)
            or np.any(cells < 0) or np.any(cells >= len(vertices))):
        raise ValueError("Expected a scalar CG1 triangular mesh and its connectivity.")
    distance, vertex_to_dof = cKDTree(dof_coords).query(vertices)
    if distance.max() > 1e-10 or len(np.unique(vertex_to_dof)) != len(vertices):
        raise ValueError("Mesh vertices and parameter DOFs do not form a bijection.")
    if len(np.unique(cells)) != len(vertices):
        raise ValueError("Mesh contains unused vertices.")
    if len(np.unique(np.sort(cells, axis=1), axis=0)) != len(cells):
        raise ValueError("Mesh contains duplicate triangles.")

    xy = vertices[cells]
    jac = np.stack((xy[:, 1] - xy[:, 0], xy[:, 2] - xy[:, 0]), axis=-1)
    areas = np.abs(np.linalg.det(jac)) / 2
    if np.any(areas <= 0) or not np.isfinite(areas).all():
        raise ValueError("Degenerate triangle in saved mesh.")
    reference_gradients = np.array([[-1., -1.], [1., 0.], [0., 1.]])
    gradients = reference_gradients[None, :, :] @ np.linalg.inv(jac)
    local_mass = areas[:, None, None] * (np.eye(3) + np.ones((3, 3))) / 12
    local_stiffness = areas[:, None, None] * (gradients @ gradients.transpose(0, 2, 1))
    dofs = vertex_to_dof[cells]
    mass = np.zeros((len(vertices), len(vertices)), dtype=np.float64)
    stiffness = np.zeros_like(mass)
    np.add.at(mass, (dofs[:, :, None], dofs[:, None, :]), local_mass)
    np.add.at(stiffness, (dofs[:, :, None], dofs[:, None, :]), local_stiffness)
    return mass, stiffness, float(areas.sum())


def assemble_gram_matrices(data, coords, gram_file=None):
    """Assemble exact CG1 mass/stiffness matrices in saved parameter DOF order.

    Prefer an explicitly supplied NPZ, then the saved mesh connectivity.
    Legacy datasets without connectivity can reconstruct the original mesh
    using FEniCS. No lumped mass or finite-difference approximation is used.
    """
    if gram_file:
        with np.load(gram_file) as saved:
            mass, stiffness = saved["W_L2"], saved["W_grad"]
            area = float(saved["area"].item())
            saved_coords = saved["parameter_dof_coordinates"]
        if saved_coords.shape != coords.shape or not np.allclose(saved_coords, coords,
                                                                 rtol=0, atol=1e-10):
            raise ValueError("Gram matrix DOF coordinates do not match dataset order.")
    elif "mesh_coordinates" in data and "mesh_cells" in data:
        mass, stiffness, area = assemble_cg1_from_connectivity(
            data["mesh_coordinates"], data["mesh_cells"], coords)
    else:
        try:
            import dolfin as dl
            from scipy.spatial import cKDTree
        except ImportError as exc:
            raise ImportError("Install legacy FEniCS (dolfin) and scipy, or supply --gram_file.") from exc
        if dl.MPI.size(dl.MPI.comm_world) != 1:
            raise RuntimeError("Assemble Gram matrices in serial.")
        nx = data.get("metadata", {}).get("nx")
        if nx is None:
            raise ValueError("Dataset metadata must specify nx; otherwise supply --gram_file.")
        mesh = dl.RectangleMesh(dl.MPI.comm_world, dl.Point(0., 0.),
                                dl.Point(1., 1.), int(nx), int(nx))
        space = dl.FunctionSpace(mesh, "Lagrange", 1)
        actual = space.tabulate_dof_coordinates().reshape(-1, 2)
        distance, perm = cKDTree(actual).query(coords)
        if len(actual) != len(coords) or len(np.unique(perm)) != len(coords) or distance.max() > 1e-10:
            raise ValueError("Reconstructed FE mesh does not match the dataset coordinates.")
        u, v = dl.TrialFunction(space), dl.TestFunction(space)
        mass = dl.assemble(u * v * dl.dx).array()[np.ix_(perm, perm)]
        stiffness = dl.assemble(dl.inner(dl.grad(u), dl.grad(v)) * dl.dx).array()[np.ix_(perm, perm)]
        area = float(dl.assemble(dl.Constant(1.) * dl.dx(domain=mesh)))
    mass = np.asarray(mass, dtype=np.float64)
    stiffness = np.asarray(stiffness, dtype=np.float64)
    d = len(coords)
    if (mass.shape != (d, d) or stiffness.shape != (d, d) or not np.isfinite(area)
            or area <= 0 or not np.isfinite(mass).all() or not np.isfinite(stiffness).all()
            or not np.allclose(mass, mass.T) or not np.allclose(stiffness, stiffness.T)):
        raise ValueError("Invalid Gram matrices or domain area.")
    mass, stiffness = (mass + mass.T) / 2, (stiffness + stiffness.T) / 2
    # Basic consistency checks for the unconstrained scalar CG1 parameter basis.
    if not np.isclose(mass.sum(), area, rtol=1e-7, atol=1e-10):
        raise ValueError("Mass matrix does not integrate the constant field to the domain area.")
    if not np.allclose(stiffness.sum(axis=1), 0., atol=1e-8, rtol=0):
        raise ValueError("Stiffness matrix must annihilate the constant parameter field.")
    np.linalg.cholesky(mass)
    if np.linalg.eigvalsh(stiffness)[0] < -1e-8 * max(1., np.linalg.norm(stiffness, ord=np.inf)):
        raise ValueError("Stiffness matrix is not positive semidefinite.")
    return mass, stiffness, area


def split_fields(n, validation_fraction, test_fraction, seed):
    """Split complete parameter realizations, never individual spatial points."""
    indices = np.random.default_rng(seed).permutation(n)
    nv = max(1, round(n * validation_fraction))
    nt = max(1, round(n * test_fraction))
    if nv + nt >= n:
        raise ValueError("Training split is empty.")
    return indices[nv + nt:], indices[:nv], indices[nv:nv + nt]


def functional_representation(data, parameters, train_indices, mass, stiffness, area, basis):
    """Construct a Euclidean embedding isometric to the normalized H1 metric.

    For a fixed basis B and origin m0, m ≈ m0 + B c. The distance between
    represented fields is (c-c')^T G (c-c'), with G = L L^T. Consequently,
    row-vector features c @ L implement the desired metric exactly.
    Normalization scales are training-only mean energies of full FE field
    fluctuations about their empirical ensemble mean.
    """
    d = parameters.shape[1]
    if basis == "active_subspace":
        encoder = np.asarray(data["input_encoder"], dtype=np.float64)
        decoder = np.asarray(data["input_decoder"], dtype=np.float64)
        origin = np.asarray(data["parameter_mean"], dtype=np.float64).reshape(-1)
    else:
        encoder = np.eye(d)
        decoder = np.eye(d)
        origin = parameters[train_indices].mean(axis=0)  # Translation leaves pair distances unchanged.
    if (encoder.ndim != 2 or encoder.shape[1] != d or decoder.shape != encoder.T.shape
            or origin.shape != (d,) or not np.allclose(encoder @ decoder, np.eye(len(encoder)), atol=1e-6)):
        raise ValueError("Invalid fixed basis or parameter origin.")
    c = parameters - origin if basis == "finite_element" else (parameters - origin) @ encoder.T
    if basis == "active_subspace" and "reduced_parameter" in data:
        if not np.allclose(c, data["reduced_parameter"], rtol=1e-6, atol=1e-8):
            raise ValueError("Saved reduced parameters do not match the affine input map.")
    fluct = parameters[train_indices] - parameters[train_indices].mean(axis=0)
    s_l2_sq = float(np.einsum("ni,ni->", fluct @ mass, fluct) / (len(fluct) * area))
    s_grad_sq = float(np.einsum("ni,ni->", fluct @ stiffness, fluct) / (len(fluct) * area))
    if min(s_l2_sq, s_grad_sq) <= 0 or not np.isfinite([s_l2_sq, s_grad_sq]).all():
        raise ValueError("Both empirical variance scales must be positive; check field diversity.")
    if basis == "finite_element":
        w_l2, w_grad = mass, stiffness
    else:
        w_l2 = decoder.T @ mass @ decoder
        w_grad = decoder.T @ stiffness @ decoder
    metric = w_l2 / (area * s_l2_sq) + w_grad / (area * s_grad_sq)
    metric = (metric + metric.T) / 2
    factor = np.linalg.cholesky(metric)
    features = c @ factor
    return features, dict(basis=basis, encoder=encoder, decoder=decoder, parameter_mean=origin,
                          W_L2=w_l2, W_grad=w_grad, metric=metric, factor=factor,
                          area=area, s_m_squared=s_l2_sq, s_grad_m_squared=s_grad_sq)


def inv_softplus(value):
    """Stable inverse of softplus for positive initialization."""
    return value + math.log(-math.expm1(-value))


class FunctionalSVGP(nn.Module):
    """Whitened SVGP with a separable functional/spatial covariance.

    For K_MM = L L^T and v = L^{-1} f_Z, q(v) = N(a, C C^T).
    The whitened prior is N(0, I). This is a change of coordinates, not a
    different variational family from q(f_Z) in the manuscript.
    """

    def __init__(self, inducing_features, inducing_coordinates, jitter=1e-6,
                 enforce_bottom_bc=False):
        super().__init__()
        self.inducing_features = nn.Parameter(inducing_features.clone())
        # Optimize unconstrained logits to keep spatial inducing locations in Ω.
        self.inducing_logits = nn.Parameter(torch.logit(inducing_coordinates.clamp(1e-5, 1 - 1e-5)))
        n = len(inducing_features)
        options = dict(dtype=inducing_features.dtype, device=inducing_features.device)
        self.q_mean = nn.Parameter(torch.zeros(n, **options))
        self.q_raw_tril = nn.Parameter(torch.eye(n, **options) * inv_softplus(1.0))
        self.raw_length_m = nn.Parameter(torch.tensor(inv_softplus(1.), **options))
        self.raw_length_x = nn.Parameter(torch.tensor(inv_softplus(.2), **options))
        self.raw_signal = nn.Parameter(torch.tensor(inv_softplus(1.), **options))
        self.raw_noise = nn.Parameter(torch.tensor(inv_softplus(.05), **options))
        self.jitter = float(jitter)
        self.enforce_bottom_bc = bool(enforce_bottom_bc)

    @property
    def length_m(self):
        return F.softplus(self.raw_length_m) + 1e-6

    @property
    def length_x(self):
        return F.softplus(self.raw_length_x) + 1e-6

    @property
    def signal_variance(self):
        return F.softplus(self.raw_signal) + 1e-8

    @property
    def noise_variance(self):
        return F.softplus(self.raw_noise) + 1e-7

    def variational_cholesky(self):
        return torch.tril(self.q_raw_tril, diagonal=-1) + torch.diag(
            F.softplus(self.q_raw_tril.diagonal()) + 1e-6)

    def kernel(self, m1, x1, m2, x2):
        """Evaluate σ_f² exp(-d_H1²/(2 ℓ_m²)) times Matern-5/2."""
        # GEMM-based squared distances are efficient in the full FE basis.
        # Centered features and float64 mitigate cancellation for close fields.
        # Do not take a square root: the RBF needs squared distance directly.
        dm_sq = (m1.square().sum(-1, keepdim=True)
                 + m2.square().sum(-1).unsqueeze(0) - 2 * (m1 @ m2.T)).clamp_min(0.)
        dx = torch.cdist(x1, x2, compute_mode="donot_use_mm_for_euclid_dist") / self.length_x
        r = math.sqrt(5.) * dx
        k = self.signal_variance * torch.exp(-.5 * dm_sq / self.length_m.square()) * (1 + r + r.square() / 3) * torch.exp(-r)
        if self.enforce_bottom_bc:
            # Optional modification of the manuscript kernel: f(m,x)=x_y g(m,x).
            k = k * x1[:, 1:2] * x2[:, 1].unsqueeze(0)
        return k

    def kernel_diagonal(self, x):
        return self.signal_variance * (x[:, 1].square() if self.enforce_bottom_bc else torch.ones_like(x[:, 0]))

    def inducing_factor(self):
        """Compute a stable Cholesky factor of the inducing covariance."""
        z_m, z_x = self.inducing_features, self.inducing_logits.sigmoid()
        k = self.kernel(z_m, z_x, z_m, z_x)
        k = (k + k.T) / 2
        identity = torch.eye(len(k), dtype=k.dtype, device=k.device)
        for multiplier in (1., 10., 100., 1000.):
            factor, info = torch.linalg.cholesky_ex(k + self.jitter * multiplier * identity)
            if int(info.item()) == 0:
                return z_m, z_x, factor
        raise RuntimeError("Inducing Cholesky failed; increase jitter or reduce inducing count.")

    def posterior(self, m, x, full_covariance=False, include_noise=False, cache=None):
        """Return latent (or noisy) mean and variance/covariance in scaled units."""
        z_m, z_x, factor = self.inducing_factor() if cache is None else cache
        cross = self.kernel(z_m, z_x, m, x)
        a = torch.linalg.solve_triangular(factor, cross, upper=False)
        b = self.variational_cholesky().T @ a
        mean = a.T @ self.q_mean
        if full_covariance:
            cov = self.kernel(m, x, m, x) - a.T @ a + b.T @ b
            cov = (cov + cov.T) / 2
            if include_noise:
                cov = cov + self.noise_variance * torch.eye(len(x), dtype=x.dtype, device=x.device)
            return mean, cov
        variance = (self.kernel_diagonal(x) - a.square().sum(0) + b.square().sum(0)).clamp_min(0.)
        if include_noise:
            variance = variance + self.noise_variance
        return mean, variance

    def kl_divergence(self):
        """KL[q(v)||N(0,I)] for the full-covariance Gaussian posterior."""
        c = self.variational_cholesky()
        return .5 * (c.square().sum() + self.q_mean.square().sum() - len(c) - 2 * c.diagonal().log().sum())

    def negative_elbo(self, m, x, y, n_total):
        """Unbiased minibatch estimate of negative ELBO per training point."""
        mean, variance = self.posterior(m, x)
        noise = self.noise_variance
        expected_nll = .5 * (math.log(2 * math.pi) + noise.log() + ((y - mean).square() + variance) / noise)
        return expected_nll.mean() + self.kl_divergence() / n_total


def tensor(value, device, dtype):
    return torch.as_tensor(value, dtype=dtype, device=device)


@torch.no_grad()
def evaluate(model, features, coords, errors, indices, scale, batch_size):
    """Compute field-level test metrics; noisy coverage targets error estimates."""
    model.eval()
    cache = model.inducing_factor()
    sums, rel, count, coverage, latent_coverage = 0., [], 0, 0, 0
    nll = 0.
    probabilistic_count = 0
    # Exact boundary values are excluded from likelihood/calibration scores,
    # but retained in whole-field reconstruction errors and baseline RMSEs.
    score_mask = (~torch.isclose(coords[:, 1], coords.new_zeros(()), atol=1e-12, rtol=0)
                  if model.enforce_bottom_bc else torch.ones(len(coords), dtype=torch.bool, device=coords.device))
    if not score_mask.any():
        raise ValueError("No unconstrained observations for probabilistic evaluation.")
    for i in indices:
        predictions, variances = [], []
        for x in coords.split(batch_size):
            mean, var = model.posterior(features[i].expand(len(x), -1), x, cache=cache)
            predictions.append(mean)
            variances.append(var)
        mean = torch.cat(predictions)
        var = torch.cat(variances)
        truth = errors[i]
        delta = mean - truth
        noisy_var = var + model.noise_variance
        sums += delta.square().sum().item()
        rel.append((torch.linalg.vector_norm(delta) / torch.linalg.vector_norm(truth).clamp_min(1e-12)).item())
        d, nv, lv = delta[score_mask], noisy_var[score_mask], var[score_mask]
        nll += (.5 * (math.log(2 * math.pi) + nv.log() + d.square() / nv)).sum().item()
        coverage += (d.abs() <= 1.95996398454 * nv.sqrt()).sum().item()
        latent_coverage += (d.abs() <= 1.95996398454 * lv.sqrt()).sum().item()
        count += len(truth)
        probabilistic_count += len(d)
    return dict(rmse=math.sqrt(sums / count) * scale, mean_relative_l2=float(np.mean(rel)),
                noisy_95_coverage=coverage / probabilistic_count, latent_95_coverage=latent_coverage / probabilistic_count,
                noisy_nll=nll / probabilistic_count + math.log(scale))


def save_checkpoint(path, model, transform, coords, scale, args, epoch, indices, metadata=None, targets=None):
    """Persist all learned parameters and fixed metric data for inference."""
    state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    payload = dict(state_dict=state, transform=transform, parameter_dof_coordinates=coords,
                   output_scale=scale, config=vars(args), best_epoch=epoch,
                   split_indices=indices, format_version=2,
                   dataset_metadata=metadata or {}, targets=targets)
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def load_gp(checkpoint, device="cpu"):
    """Load a trained GP and its basis/metric. Only load trusted checkpoints."""
    ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
    state = ckpt["state_dict"]
    config = ckpt["config"]
    model = FunctionalSVGP(state["inducing_features"], state["inducing_logits"].sigmoid(),
                           config["jitter"], config["enforce_bottom_bc"])
    model.load_state_dict(state)
    model.eval()
    return model, ckpt


def predict_field(model, checkpoint, parameter, coordinates, *, reduced=False,
                  full_covariance=True, include_noise=False):
    """Predict an error field on arbitrary coordinates in the unit square.

    ``parameter`` is either one full vector in saved FE ordering or, when
    reduced=True, its coefficients in the saved fixed affine basis. The return
    values are PyTorch tensors in physical error units. This routine retains
    autograd; use torch.no_grad() for ordinary offline inference.
    """
    dtype, device = model.q_mean.dtype, model.q_mean.device
    t = checkpoint["transform"]
    parameter = tensor(parameter, device, dtype).reshape(-1)
    x = tensor(coordinates, device, dtype)
    if x.ndim != 2 or x.shape[1] != 2 or len(x) == 0 or not torch.isfinite(x).all() or torch.any((x < 0) | (x > 1)):
        raise ValueError("Expected finite query coordinates of shape (n, 2) in [0,1]^2.")
    expected = t["encoder"].shape[0 if reduced else 1]
    if parameter.numel() != expected or not torch.isfinite(parameter).all():
        raise ValueError(f"Expected {expected} finite parameter coefficients.")
    if reduced:
        c = parameter
    else:
        centered = parameter - tensor(t["parameter_mean"], device, dtype)
        c = centered if t.get("basis") == "finite_element" else tensor(t["encoder"], device, dtype) @ centered
    feature = c @ tensor(t["factor"], device, dtype)
    mean, covariance = model.posterior(feature.expand(len(x), -1), x,
                                       full_covariance=full_covariance, include_noise=include_noise)
    scale = checkpoint["output_scale"]
    return mean * scale, covariance * scale**2


def plot_history(path, history):
    """Save publication-ready convergence figures without an interactive display."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    epochs = [r["epoch"] for r in history]
    for name, key, ylabel, log in (
        ("elbo_convergence", "negative_elbo", "Negative ELBO per observation", False),
        ("validation_convergence", "val_rmse", "Validation RMSE", True),
    ):
        fig, ax = plt.subplots(figsize=(6.0, 4.0))
        ax.plot(epochs, [r[key] for r in history], linewidth=1.5)
        if log and all(r[key] > 0 for r in history):
            ax.set_yscale("log")
        ax.set(xlabel="Epoch", ylabel=ylabel)
        ax.grid(alpha=.25)
        fig.tight_layout()
        fig.savefig(path / (name + ".png"), dpi=300)
        fig.savefig(path / (name + ".pdf"))
        plt.close(fig)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data_file", default="./deeponet_error_data/error_data.pkl")
    parser.add_argument("--output_path", default="./deeponet_gp_result")
    parser.add_argument("--gram_file", default=None, help="Optional preassembled FE Gram NPZ.")
    parser.add_argument("--basis", choices=("active_subspace", "finite_element"), default="finite_element")
    parser.add_argument("--n_inducing", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=2048)
    parser.add_argument("--lr", type=float, default=.005)
    parser.add_argument("--jitter", type=float, default=1e-6)
    parser.add_argument("--validation_fraction", type=float, default=.1)
    parser.add_argument("--test_fraction", type=float, default=.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", choices=("float32", "float64"), default="float64")
    parser.add_argument("--n_export", type=int, default=5, help="Number of test-field full covariance exports.")
    parser.add_argument("--enforce_bottom_bc", action="store_true", help="Modify kernel by x_y*x'_y for exact latent zero at bottom.")
    args = parser.parse_args(argv)
    if (min(args.n_inducing, args.epochs, args.batch_size) < 1 or args.n_export < 0
            or min(args.lr, args.jitter, args.validation_fraction, args.test_fraction) <= 0
            or args.validation_fraction + args.test_fraction >= 1):
        parser.error("Invalid training settings.")
    return args


def main():
    """Train, validate, checkpoint and export posterior field predictions."""
    args = parse_args()
    start = time.perf_counter()
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device(args.device)
    dtype = getattr(torch, args.dtype)
    output = Path(args.output_path)
    output.mkdir(parents=True, exist_ok=True)
    data, parameters, observed, coordinates, dof_coords = load_data(args.data_file)
    train, val, test = split_fields(len(parameters), args.validation_fraction, args.test_fraction, args.seed)
    if args.gram_file is None:
        sibling = Path(args.data_file).with_name("gram_matrices.npz")
        if sibling.is_file():
            args.gram_file = str(sibling)
    mass, stiffness, area = assemble_gram_matrices(data, dof_coords, args.gram_file)
    print("Gram matrices:", args.gram_file or ("saved mesh connectivity" if "mesh_cells" in data else "FEniCS reconstruction"))
    features, transform = functional_representation(data, parameters, train, mass, stiffness, area, args.basis)
    # Scale by training RMS without subtracting a mean: the GP prior stays zero.
    bottom = np.isclose(coordinates[:, 1], 0., atol=1e-12, rtol=0)
    fit_points = np.flatnonzero(~bottom) if args.enforce_bottom_bc else np.arange(len(coordinates))
    if not len(fit_points):
        raise ValueError("No unconstrained observations remain for GP training.")
    scale = float(np.sqrt(np.mean(observed[np.ix_(train, fit_points)] ** 2)))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Training residual errors must have nonzero RMS.")
    if args.enforce_bottom_bc:
        if bottom.any() and not np.allclose(observed[:, bottom], 0., rtol=0, atol=1e-10 * scale + 1e-14):
            raise ValueError("Cannot enforce a homogeneous bottom BC on nonzero observations.")
    features = tensor(features, device, dtype)
    coords = tensor(coordinates, device, dtype)
    errors = tensor(observed / scale, device, dtype)
    n_pts = len(coords)
    # Exact boundary observations are deterministic constraints, not noisy
    # measurements. Exclude them from fitting when the kernel enforces them.
    n_fit_pts = len(fit_points)
    n_total = len(train) * n_fit_pts
    # Initialize inducing fields using training realizations and spatial locations
    # independently sampled in the continuous domain, not selected grid points.
    chosen = rng.choice(train, size=args.n_inducing, replace=args.n_inducing > len(train))
    z_m = features[torch.as_tensor(chosen, device=device)]
    z_x = tensor(rng.uniform(.001, .999, (args.n_inducing, 2)), device, dtype)
    model = FunctionalSVGP(z_m, z_x, args.jitter, args.enforce_bottom_bc)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    print(f"Fields: train={len(train)}, val={len(val)}, test={len(test)} | training pairs={n_total:,}")
    print(f"Functional dimension={features.shape[1]} | inducing points={args.n_inducing} | device={device}")
    print(f"s_m²={transform['s_m_squared']:.6e}, s_grad²={transform['s_grad_m_squared']:.6e}, error RMS={scale:.6e}")
    history, best, best_epoch = [], float("inf"), -1
    checkpoint_path = output / "gp_inadequacy.pt"
    split = dict(train=train, validation=val, test=test)
    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.
        # Shuffle linear pair indices; no expanded input array is materialized.
        permutation = rng.permutation(n_total)
        for offset in range(0, n_total, args.batch_size):
            flat = permutation[offset:offset + args.batch_size]
            field = torch.as_tensor(train[flat // n_fit_pts], device=device)
            point = torch.as_tensor(fit_points[flat % n_fit_pts], device=device)
            optimizer.zero_grad(set_to_none=True)
            loss = model.negative_elbo(features[field], coords[point], errors[field, point], n_total)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite ELBO at epoch {epoch}.")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=100., error_if_nonfinite=True)
            optimizer.step()
            running += loss.item() * len(flat)
        validation = evaluate(model, features, coords, errors, val, scale, args.batch_size)
        row = dict(epoch=epoch, negative_elbo=running / n_total,
                   **{f"val_{k}": v for k, v in validation.items()},
                   length_m=model.length_m.item(), length_x=model.length_x.item(),
                   signal_variance=model.signal_variance.item() * scale**2,
                   noise_variance=model.noise_variance.item() * scale**2)
        history.append(row)
        if validation["noisy_nll"] < best:
            best, best_epoch = validation["noisy_nll"], epoch
            save_checkpoint(checkpoint_path, model, transform, dof_coords, scale, args, epoch, split,
                            data.get("metadata"), coordinates)
        print(f"Epoch {epoch:4d} | -ELBO/point {row['negative_elbo']:.5e} | "
              f"val RMSE {validation['rmse']:.5e} | val relative L2 {validation['mean_relative_l2']:.4f} | "
              f"ell_m {row['length_m']:.3f} | ell_x {row['length_x']:.3f}", flush=True)
        with (output / "training_history.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(row))
            writer.writeheader()
            writer.writerows(history)
    model, ckpt = load_gp(checkpoint_path, device)
    metrics = evaluate(model, features, coords, errors, test, scale, args.batch_size)
    baseline = observed[train].mean(axis=0)
    metrics["mean_field_baseline_rmse"] = float(np.sqrt(np.mean((observed[test] - baseline)**2)))
    metrics["zero_baseline_rmse"] = float(np.sqrt(np.mean(observed[test]**2)))
    metrics["best_epoch"] = best_epoch
    metrics["n_training_observations"] = n_total
    metrics["n_training_fields"] = len(train)
    metrics["n_validation_fields"] = len(val)
    metrics["n_test_fields"] = len(test)
    metrics["elapsed_seconds"] = time.perf_counter() - start
    with (output / "test_metrics.json").open("w") as stream:
        json.dump(metrics, stream, indent=2)
    with (output / "training_config.json").open("w") as stream:
        json.dump(vars(args), stream, indent=2)
    plot_history(output, history)
    # Export the variational parameters in the original, unwhitened notation.
    # The feature map is invertible within the chosen fixed basis.
    with torch.no_grad():
        z_m, z_x, chol = model.inducing_factor()
        factor = tensor(transform["factor"], device, dtype)
        inducing_coefficients = torch.linalg.solve_triangular(
            factor.T, z_m.T, upper=True).T
        unwhitened_factor = chol @ model.variational_cholesky()
        np.savez_compressed(
            output / "variational_posterior.npz",
            inducing_coefficients=inducing_coefficients.cpu().numpy(),
            parameter_origin=transform["parameter_mean"],
            inducing_parameter_fields=(transform["parameter_mean"] +
                                       inducing_coefficients.cpu().numpy() @ transform["decoder"].T),
            inducing_coordinates=z_x.cpu().numpy(),
            a=(scale * (chol @ model.q_mean)).cpu().numpy(),
            S=(scale**2 * (unwhitened_factor @ unwhitened_factor.T)).cpu().numpy(),
            length_m=model.length_m.item(), length_x=model.length_x.item(),
            signal_variance=model.signal_variance.item() * scale**2,
            noise_variance=model.noise_variance.item() * scale**2,
        )
    # Export latent mean and full covariance, plus the separately modeled noise.
    with torch.no_grad():
        for i in test[:args.n_export]:
            mean, cov = predict_field(model, ckpt, parameters[i], coordinates)
            mean, cov = mean.cpu().numpy(), cov.cpu().numpy()
            np.savez_compressed(output / f"test_field_{i:04d}.npz", parameter=parameters[i], targets=coordinates,
                                error_estimated=observed[i], mean=mean, covariance=cov,
                                std=np.sqrt(np.maximum(np.diag(cov), 0.)),
                                noise_variance=model.noise_variance.item() * scale**2)
    print(json.dumps(metrics, indent=2))
    print(f"Saved GP checkpoint: {checkpoint_path}")


if __name__ == "__main__":
    main()
