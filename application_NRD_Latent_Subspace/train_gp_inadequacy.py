"""Fit a GPyTorch sparse variational GP to residual-informed error observations.
The product covariance combines a normalized H1 functional RBF kernel and a
spatial Matern-5/2 kernel.
Requires GPyTorch 1.14-1.15 (pip install "gpytorch>=1.14,<1.16").
Only load trusted pickle datasets and checkpoints.
Example:
    python train_gp_inadequacy.py --data_file error_data/error_data.pkl \
        --output_path gp_result --n_inducing 128 --epochs 1000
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
from torch.nn.utils import parametrize
import gpytorch
from linear_operator.utils.cholesky import psd_safe_cholesky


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
            or len(m) < 3 or not y.shape[1]):
        raise ValueError("Expected aligned parameter, observable and coordinate arrays.")
    if not all(np.isfinite(a).all() for a in (m, y, x, coords)):
        raise ValueError("Dataset contains nonfinite values.")
    if np.any(x < -1e-10) or np.any(x > 1 + 1e-10):
        raise ValueError("This implementation assumes the unit-square domain.")
    return data, m, y, x, coords


def assemble_gram_matrices(data, coords, gram_file=None):
    """Assemble exact CG1 mass/stiffness matrices in saved parameter DOF order.

    The mesh construction matches generate_gp_error_dataset.py. Alternatively,
    supply an NPZ with W_L2, W_grad, area and parameter_dof_coordinates in
    dataset order. No lumped mass or finite-difference approximation is used.
    """
    if gram_file:
        with np.load(gram_file) as saved:
            mass, stiffness = saved["W_L2"], saved["W_grad"]
            area = float(saved["area"].item())
            saved_coords = saved["parameter_dof_coordinates"]
        if saved_coords.shape != coords.shape or not np.allclose(saved_coords, coords,
                                                                 rtol=0, atol=1e-10):
            raise ValueError("Gram matrix DOF coordinates do not match dataset order.")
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
    return (mass + mass.T) / 2, (stiffness + stiffness.T) / 2, area


def split_fields(n, validation_fraction, test_fraction, seed):
    """Split complete parameter realizations, never individual spatial points."""
    indices = np.random.default_rng(seed).permutation(n)
    nv = max(1, round(n * validation_fraction)) if validation_fraction else 0
    nt = max(1, round(n * test_fraction)) if test_fraction else 0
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
        origin = np.zeros(d)
    if (encoder.ndim != 2 or encoder.shape[1] != d or decoder.shape != encoder.T.shape
            or origin.shape != (d,) or not np.allclose(encoder @ decoder, np.eye(len(encoder)), atol=1e-6)):
        raise ValueError("Invalid fixed basis or parameter origin.")
    c = (parameters - origin) @ encoder.T
    if basis == "active_subspace" and "reduced_parameter" in data:
        if not np.allclose(c, data["reduced_parameter"], rtol=1e-6, atol=1e-8):
            raise ValueError("Saved reduced parameters do not match the affine input map.")
    fluct = parameters[train_indices] - parameters[train_indices].mean(axis=0)
    s_l2_sq = float(np.einsum("ni,ni->", fluct @ mass, fluct) / (len(fluct) * area))
    s_grad_sq = float(np.einsum("ni,ni->", fluct @ stiffness, fluct) / (len(fluct) * area))
    if min(s_l2_sq, s_grad_sq) <= 0 or not np.isfinite([s_l2_sq, s_grad_sq]).all():
        raise ValueError("Both empirical variance scales must be positive; check field diversity.")
    w_l2 = decoder.T @ mass @ decoder
    w_grad = decoder.T @ stiffness @ decoder
    metric = w_l2 / (area * s_l2_sq) + w_grad / (area * s_grad_sq)
    metric = (metric + metric.T) / 2
    factor = np.linalg.cholesky(metric)
    features = c @ factor
    return features, dict(basis=basis, encoder=encoder, decoder=decoder, parameter_mean=origin,
                          W_L2=w_l2, W_grad=w_grad, metric=metric, factor=factor,
                          area=area, s_m_squared=s_l2_sq, s_grad_m_squared=s_grad_sq)


class BoundedSpatialInducingPoints(nn.Module):
    """Leave functional features free and map spatial logits into (0, 1)^2.

    PyTorch parametrization lets GPyTorch optimize the inducing inputs through
    the same sigmoid parameterization as the original implementation.
    """

    def forward(self, raw):
        return torch.cat((raw[..., :-2], raw[..., -2:].sigmoid()), dim=-1)

    def right_inverse(self, physical):
        return torch.cat((physical[..., :-2],
                          torch.logit(physical[..., -2:].clamp(1e-5, 1 - 1e-5))), dim=-1)


class FunctionalSVGP(gpytorch.models.ApproximateGP):
    """Whitened GPyTorch SVGP with the original functional/spatial kernel.

    The input is [c @ L_H1, x], where L_H1 L_H1.T is the normalized
    Sobolev metric in the chosen fixed basis. The RBF acts only on the
    functional features, and Matern-5/2 acts only on the two coordinates.
    GPyTorch handles whitening, variational inference, and GP conditioning.
    """

    def __init__(self, inducing_features, inducing_coordinates, jitter=1e-6,
                 enforce_bottom_bc=False):
        if inducing_features.ndim != 2 or inducing_coordinates.shape != (len(inducing_features), 2):
            raise ValueError("Invalid inducing feature or coordinate shape.")
        d = inducing_features.shape[-1]
        z = torch.cat((inducing_features, inducing_coordinates), dim=-1)
        variational_distribution = gpytorch.variational.CholeskyVariationalDistribution(
            len(z), mean_init_std=0.0)
        strategy = gpytorch.variational.VariationalStrategy(
            self, z, variational_distribution, learn_inducing_locations=True,
            jitter_val=float(jitter))
        super().__init__(strategy)
        parametrize.register_parametrization(
            self.variational_strategy, "inducing_points", BoundedSpatialInducingPoints())
        self.jitter = float(jitter)
        self.enforce_bottom_bc = bool(enforce_bottom_bc)
        self.mean_module = gpytorch.means.ZeroMean()
        functional_kernel = gpytorch.kernels.RBFKernel(
            active_dims=tuple(range(d)),
            lengthscale_constraint=gpytorch.constraints.GreaterThan(1e-6))
        spatial_kernel = gpytorch.kernels.MaternKernel(
            nu=2.5, active_dims=(d, d+1),
            lengthscale_constraint=gpytorch.constraints.GreaterThan(1e-6))
        kernels = [functional_kernel, spatial_kernel]
        if self.enforce_bottom_bc:
            # Unit-variance linear kernel on y produces the factor y*y'.
            kernels.append(gpytorch.kernels.LinearKernel(active_dims=(d+1,)))
        self.covar_module = gpytorch.kernels.ScaleKernel(
            gpytorch.kernels.ProductKernel(*kernels),
            outputscale_constraint=gpytorch.constraints.GreaterThan(1e-8))
        self.likelihood = gpytorch.likelihoods.GaussianLikelihood(
            noise_constraint=gpytorch.constraints.GreaterThan(1e-7))
        self.to(device=z.device, dtype=z.dtype)
        functional_kernel.lengthscale = 1.0
        spatial_kernel.lengthscale = 0.2
        self.covar_module.outputscale = 1.0
        self.likelihood.noise = 0.05
        if self.enforce_bottom_bc:
            envelope = self.covar_module.base_kernel.kernels[-1]
            envelope.variance = 1.0
            envelope.raw_variance.requires_grad_(False)

    def forward(self, joint_inputs):
        """GP prior; calling model(joint_inputs) applies the variational strategy."""
        return gpytorch.distributions.MultivariateNormal(
            self.mean_module(joint_inputs), self.covar_module(joint_inputs))

    @property
    def q_mean(self):
        """Whitened mean, retained for compatibility with RI-BNO consumers."""
        return self.variational_strategy._variational_distribution.variational_mean

    @property
    def length_m(self):
        return self.covar_module.base_kernel.kernels[0].lengthscale.squeeze()

    @property
    def length_x(self):
        return self.covar_module.base_kernel.kernels[1].lengthscale.squeeze()

    @property
    def signal_variance(self):
        return self.covar_module.outputscale

    @property
    def noise_variance(self):
        return self.likelihood.noise.squeeze()

    def variational_cholesky(self):
        """Lower triangular factor of the whitened variational covariance."""
        return self.variational_strategy._variational_distribution.chol_variational_covar.tril()

    def inducing_factor(self):
        """Export helper: recover the inducing prior factor in whitened coordinates."""
        z = self.variational_strategy.inducing_points
        # GPyTorch's standard whitening uses K_ZZ plus strategy jitter.
        chol = psd_safe_cholesky(self.covar_module(z).add_jitter(self.jitter).to_dense().double())
        return z[..., :-2], z[..., -2:], chol.to(z.dtype)

    def posterior(self, m, x, full_covariance=False, include_noise=False):
        """Physical-feature posterior in normalized error units.

        GPyTorch 1.14/1.15 VariationalStrategy adds jitter to the predictive
        diagonal as well as K_ZZ. Remove only the predictive jitter here;
        the regularization of the inducing covariance remains intact.
        The likelihood's learned observation noise is optional and separate.
        """
        joint = torch.cat((m, x), dim=-1)
        with gpytorch.settings.fast_pred_var(False):
            latent = self(joint)
            distribution = self.likelihood(latent) if include_noise else latent
            mean = distribution.mean
            if full_covariance:
                cov = distribution.covariance_matrix
                cov = (cov + cov.T) / 2
                cov = cov - self.jitter * torch.eye(len(x), dtype=x.dtype, device=x.device)
            else:
                # Avoid MultivariateNormal.variance's artificial minimum variance.
                cov = (distribution.lazy_covariance_matrix.diagonal(dim1=-2, dim2=-1)
                       - self.jitter).clamp_min(0.)
        if self.enforce_bottom_bc:
            # Exact latent boundary, even in finite precision. If requested,
            # observation noise is still present on deterministic boundary points.
            mask = (x[:, 1] != 0).to(x.dtype)
            mean = mean * mask
            if full_covariance:
                cov = cov * mask[:, None] * mask[None, :]
                if include_noise:
                    cov = cov + torch.diag((1 - mask) * self.noise_variance)
            else:
                cov = cov * mask
                if include_noise:
                    cov = cov + (1 - mask) * self.noise_variance
        return mean, cov


def tensor(value, device, dtype):
    return torch.as_tensor(value, dtype=dtype, device=device)


@torch.no_grad()
def evaluate(model, features, coords, errors, indices, scale, batch_size):
    """Compute field-level test metrics; noisy coverage targets error estimates."""
    model.eval()
    sums, rel, count, coverage, latent_coverage = 0., [], 0, 0, 0
    nll = 0.
    for i in indices:
        predictions, variances = [], []
        for x in coords.split(batch_size):
            mean, var = model.posterior(features[i].expand(len(x), -1), x)
            predictions.append(mean)
            variances.append(var)
        mean = torch.cat(predictions)
        var = torch.cat(variances)
        truth = errors[i]
        delta = mean - truth
        noisy_var = var + model.noise_variance
        sums += delta.square().sum().item()
        rel.append((torch.linalg.vector_norm(delta) / torch.linalg.vector_norm(truth).clamp_min(1e-12)).item())
        nll += (.5 * (math.log(2 * math.pi) + noisy_var.log() + delta.square() / noisy_var)).sum().item()
        coverage += (delta.abs() <= 1.95996398454 * noisy_var.sqrt()).sum().item()
        latent_coverage += (delta.abs() <= 1.95996398454 * var.sqrt()).sum().item()
        count += len(truth)
    return dict(rmse=math.sqrt(sums / count) * scale, mean_relative_l2=float(np.mean(rel)),
                noisy_95_coverage=coverage / count, latent_95_coverage=latent_coverage / count,
                noisy_nll=nll / count + math.log(scale))


def save_checkpoint(path, model, transform, coords, scale, args, epoch, indices, metadata):
    """Persist all learned parameters and fixed metric data for inference."""
    state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    payload = dict(state_dict=state, transform=transform, parameter_dof_coordinates=coords,
                   output_scale=scale, config=vars(args), best_epoch=epoch,
                   split_indices=indices, format_version=2, backend="gpytorch",
                   gpytorch_version=gpytorch.__version__, dataset_metadata=metadata,
                   inducing_points=model.variational_strategy.inducing_points.detach().cpu().clone())
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def load_gp(checkpoint, device="cpu"):
    """Load a trained GP and its basis/metric. Only load trusted checkpoints."""
    ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
    if ckpt.get("backend") != "gpytorch":
        raise ValueError("Expected a GPyTorch checkpoint. Retrain with this script or use the original loader for native-PyTorch checkpoints.")
    state = ckpt["state_dict"]
    config = ckpt["config"]
    z = ckpt["inducing_points"]
    model = FunctionalSVGP(z[:, :-2], z[:, -2:],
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
        c = tensor(t["encoder"], device, dtype) @ (parameter - tensor(t["parameter_mean"], device, dtype))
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
        if key not in history[0]:
            continue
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


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data_file", default="./error_data/error_data.pkl")
    parser.add_argument("--output_path", default="./gp_result")
    parser.add_argument("--gram_file", default=None, help="Preassembled FE Gram NPZ; defaults to sibling gram_matrices.npz when present.")
    parser.add_argument("--basis", choices=("active_subspace", "finite_element"), default="active_subspace")
    parser.add_argument("--n_inducing", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=.005)
    parser.add_argument("--jitter", type=float, default=1e-6)
    parser.add_argument("--validation_fraction", type=float, default=0.0)
    parser.add_argument("--test_fraction", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", choices=("float32", "float64"), default="float64")
    parser.add_argument("--n_export", type=int, default=5, help="Number of test-field full covariance exports.")
    parser.add_argument("--enforce_bottom_bc", action="store_true", help="Modify kernel by x_y*x'_y for exact latent zero at bottom.")
    args = parser.parse_args()
    if (min(args.n_inducing, args.epochs, args.batch_size) < 1 or args.n_export < 0
            or min(args.lr, args.jitter) <= 0 or min(args.validation_fraction, args.test_fraction) < 0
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
    gram = args.gram_file or Path(args.data_file).with_name("gram_matrices.npz")
    mass, stiffness, area = assemble_gram_matrices(data, dof_coords, gram if Path(gram).exists() or args.gram_file else None)
    features, transform = functional_representation(data, parameters, train, mass, stiffness, area, args.basis)
    # Scale by RMS, without subtracting a mean: the physical GP prior stays zero.
    scale = float(np.sqrt(np.mean(observed[train] ** 2)))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Training residual errors must have nonzero RMS.")
    if args.enforce_bottom_bc:
        # As in the original script, boundary observations remain in the
        # Gaussian likelihood (and can inform its observation noise).
        bottom = np.isclose(coordinates[:, 1], 0., atol=1e-12)
        if bottom.any() and not np.allclose(observed[:, bottom], 0., rtol=0, atol=1e-10 * scale + 1e-14):
            raise ValueError("Cannot enforce a homogeneous bottom BC on nonzero observations.")
    features = tensor(features, device, dtype)
    coords = tensor(coordinates, device, dtype)
    errors = tensor(observed / scale, device, dtype)
    n_pts = len(coords)
    n_total = len(train) * n_pts
    # Initialize inducing fields using training realizations and spatial locations
    # independently sampled in the continuous domain, not selected grid points.
    chosen = rng.choice(train, size=args.n_inducing, replace=args.n_inducing > len(train))
    z_m = features[torch.as_tensor(chosen, device=device)]
    z_x = tensor(rng.uniform(.001, .999, (args.n_inducing, 2)), device, dtype)
    model = FunctionalSVGP(z_m, z_x, args.jitter, args.enforce_bottom_bc)
    # The likelihood is registered as a child module, so model.parameters()
    # already includes its trainable noise; do not add the parameters twice.
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    mll = gpytorch.mlls.VariationalELBO(model.likelihood, model, num_data=n_total)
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
            field = torch.as_tensor(train[flat // n_pts], device=device)
            point = torch.as_tensor(flat % n_pts, device=device)
            optimizer.zero_grad(set_to_none=True)
            joint = torch.cat((features[field], coords[point]), dim=-1)
            # VariationalELBO evaluates the Gaussian expected log likelihood
            # analytically and scales KL by the total number of training pairs.
            loss = -mll(model(joint), errors[field, point])
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite ELBO at epoch {epoch}.")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=100., error_if_nonfinite=True)
            optimizer.step()
            running += loss.item() * len(flat)
        validation = evaluate(model, features, coords, errors, val, scale, args.batch_size) if len(val) else {}
        row = dict(epoch=epoch, negative_elbo=running / n_total,
                   **{f"val_{k}": v for k, v in validation.items()},
                   length_m=model.length_m.item(), length_x=model.length_x.item(),
                   signal_variance=model.signal_variance.item() * scale**2,
                   noise_variance=model.noise_variance.item() * scale**2)
        history.append(row)
        if not len(val) or validation["noisy_nll"] < best:
            best, best_epoch = validation.get("noisy_nll", row["negative_elbo"]), epoch
            save_checkpoint(checkpoint_path, model, transform, dof_coords, scale, args, epoch, split, data.get("metadata", {}))
        print(f"Epoch {epoch:4d} | -ELBO/point {row['negative_elbo']:.5e} | " +
              (f"val RMSE {validation['rmse']:.5e} | " if len(val) else "all error fields used for fitting | ") + 
              f"ell_m {row['length_m']:.3f} | ell_x {row['length_x']:.3f}", flush=True)
        with (output / "training_history.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(row))
            writer.writeheader()
            writer.writerows(history)
    model, ckpt = load_gp(checkpoint_path, device)
    metrics = {"n_training_fields": len(train), "n_validation_fields": len(val), "n_test_fields": len(test)}
    if len(test):
        metrics.update(evaluate(model, features, coords, errors, test, scale, args.batch_size))
        baseline = observed[train].mean(axis=0)
        metrics["mean_field_baseline_rmse"] = float(np.sqrt(np.mean((observed[test] - baseline)**2)))
        metrics["zero_baseline_rmse"] = float(np.sqrt(np.mean(observed[test]**2)))
    metrics["best_epoch"] = best_epoch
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
