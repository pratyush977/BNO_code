"""Train a variational Bayesian DeepONet on Cartesian-product FE data.



Adaptations for the nonlinear reaction-diffusion example include a shared
spatial grid, training-only normalization, an optional hard bottom Dirichlet
condition, minibatch Adam, and separate epistemic/conditional uncertainty.

Example:
    python train_vb_deeponet.py --data_file data_deeponet/pre/data.pkl \
        --test_data_file data_deeponet/test/data.pkl --device cuda

Dependencies: numpy, torch, matplotlib. Legacy dolfin is optional for VTK
export. Only load trusted pickle datasets and PyTorch checkpoints.
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import pickle
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

LOGGER = logging.getLogger(__name__)
LOG_2PI = math.log(2.0 * math.pi)


class BayesianLinear(nn.Module):
    """Affine layer with independent Gaussian weights and biases.

    A draw represents a single function realization, so its weights must be
    reused across every field and spatial point in that realization.
    """

    def __init__(self, in_features, out_features, prior_std=1.0, init_std=0.02):
        super().__init__()
        self.prior_std = float(prior_std)
        rho = math.log(math.expm1(init_std))
        self.weight_mu = nn.Parameter(torch.empty(out_features, in_features))
        self.bias_mu = nn.Parameter(torch.empty(out_features))
        self.weight_rho = nn.Parameter(torch.full_like(self.weight_mu, rho))
        self.bias_rho = nn.Parameter(torch.full_like(self.bias_mu, rho))
        nn.init.xavier_uniform_(self.weight_mu)
        nn.init.zeros_(self.bias_mu)

    @staticmethod
    def std(rho):
        return F.softplus(rho) + 1e-8

    def draw(self, generator=None, sample=True):
        """Return reparameterized weights; sample=False uses posterior means."""
        def reparameterize(mu, rho):
            if not sample:
                return mu
            epsilon = torch.randn(mu.shape, device=mu.device, dtype=mu.dtype,
                                  generator=generator)
            return mu + self.std(rho) * epsilon
        return (reparameterize(self.weight_mu, self.weight_rho),
                reparameterize(self.bias_mu, self.bias_rho))

    def kl_divergence(self):
        """Analytic KL(q || p) for the independent Gaussian parameters."""
        result = self.weight_mu.new_zeros(())
        for mu, rho in ((self.weight_mu, self.weight_rho),
                        (self.bias_mu, self.bias_rho)):
            sigma = self.std(rho)
            result = result + (math.log(self.prior_std) - sigma.log()
                               + (sigma.square() + mu.square()) /
                               (2 * self.prior_std**2) - 0.5).sum()
        return result

    def forward(self, x, weights):
        return F.linear(x, *weights)


class BayesianMLP(nn.Module):
    """Bayesian feedforward network with configurable hidden activation."""

    def __init__(self, dimensions, prior_std, init_std, activation):
        super().__init__()
        self.layers = nn.ModuleList(BayesianLinear(a, b, prior_std, init_std)
                                    for a, b in zip(dimensions[:-1], dimensions[1:]))
        self.activation = nn.Tanh() if activation == "tanh" else nn.GELU()

    def forward(self, x, weights):
        for i, (layer, draw) in enumerate(zip(self.layers, weights)):
            x = layer(x, draw)
            if i < len(self.layers) - 1:
                x = self.activation(x)
        return x


class VBDeepONet(nn.Module):
    """Bayesian branch/trunk operator with physical-unit outputs.

    Inputs have shapes (B, n_sensors) and (Q, 2). Outputs have shape (B, Q).
    The heteroscedastic head maps the scalar branch/trunk dot product to a
    conditional mean and a positive standard deviation, as in the paper.
    The alternative fixed likelihood is useful for a controlled RI comparison.
    """

    def __init__(self, n_sensors, branch_width=128, trunk_width=128,
                 branch_depth=3, trunk_depth=3, latent_dim=64, activation="tanh",
                 prior_std=1.0, init_std=0.02, likelihood="heteroscedastic",
                 sigma_floor=1e-4, fixed_sigma=0.05, hard_bc=True):
        super().__init__()
        self.config = dict(n_sensors=n_sensors, branch_width=branch_width,
                           trunk_width=trunk_width, branch_depth=branch_depth,
                           trunk_depth=trunk_depth, latent_dim=latent_dim,
                           activation=activation, prior_std=prior_std,
                           init_std=init_std, likelihood=likelihood,
                           sigma_floor=sigma_floor, fixed_sigma=fixed_sigma,
                           hard_bc=hard_bc)
        self.branch = BayesianMLP([n_sensors] + [branch_width] * branch_depth
                                  + [latent_dim], prior_std, init_std, activation)
        self.trunk = BayesianMLP([2] + [trunk_width] * trunk_depth
                                 + [latent_dim], prior_std, init_std, activation)
        self.head = BayesianLinear(1, 2 if likelihood == "heteroscedastic" else 1,
                                   prior_std, init_std)
        # Initialize the conditional standard deviation to a modest value in
        # normalized solution units, without changing its Bayesian treatment.
        if likelihood == "heteroscedastic":
            with torch.no_grad():
                self.head.weight_mu[1].zero_()
                self.head.bias_mu[1] = math.log(math.expm1(0.1))
        self.register_buffer("branch_mean", torch.zeros(n_sensors))
        self.register_buffer("branch_std", torch.ones(n_sensors))
        self.register_buffer("output_scale", torch.ones(()))

    def draw_weights(self, generator=None, sample=True):
        """Draw one coherent weight realization, reusable on new query grids."""
        return {
            "branch": [layer.draw(generator, sample) for layer in self.branch.layers],
            "trunk": [layer.draw(generator, sample) for layer in self.trunk.layers],
            "head": self.head.draw(generator, sample),
        }

    def kl_divergence(self):
        return sum(layer.kl_divergence() for layer in self.modules()
                   if isinstance(layer, BayesianLinear))

    def forward(self, branch_inputs, coordinates, weights=None, sample=True):
        """Return conditional mean and standard deviation in physical units."""
        if weights is None:
            weights = self.draw_weights(sample=sample)
        b = self.branch((branch_inputs - self.branch_mean) / self.branch_std,
                        weights["branch"])
        t = self.trunk(2.0 * coordinates - 1.0, weights["trunk"])
        # Cartesian-product evaluation avoids repeating branch input vectors.
        h = b @ t.T
        outputs = self.head(h.unsqueeze(-1), weights["head"])
        mu = outputs[..., 0]
        if self.config["likelihood"] == "heteroscedastic":
            sigma = F.softplus(outputs[..., 1]) + self.config["sigma_floor"]
        else:
            sigma = torch.full_like(mu, self.config["fixed_sigma"])
        if self.config["hard_bc"]:
            # The unit-square problem has homogeneous Dirichlet data at y=0.
            # This makes every sampled field and conditional distribution
            # vanish on the boundary, rather than merely penalizing violations.
            envelope = coordinates[:, 1].unsqueeze(0)
            mu, sigma = envelope * mu, envelope * sigma
        return self.output_scale * mu, self.output_scale * sigma


def load_dataset(path):
    """Read and validate the schema produced by generate_deeponet_data.py."""
    with open(path, "rb") as stream:
        data = pickle.load(stream)
    for key in ("branch_inputs", "trunk_inputs", "observable", "sensor_coordinates"):
        if key not in data:
            raise KeyError(f"Missing dataset key: {key}")
    b, x, y, s = (np.asarray(data[k], dtype=np.float64) for k in
                  ("branch_inputs", "trunk_inputs", "observable", "sensor_coordinates"))
    if b.ndim != 2 or x.ndim != 2 or x.shape[1] != 2 or y.shape != (len(b), len(x)):
        raise ValueError("Invalid Cartesian-product dataset shapes.")
    if s.shape != (b.shape[1], 2) or not all(a.size and np.isfinite(a).all()
                                             for a in (b, x, y, s)):
        raise ValueError("Empty/nonfinite arrays or inconsistent branch sensors.")
    if np.any(x < 0) or np.any(x > 1) or np.any(s < 0) or np.any(s > 1):
        raise ValueError("This implementation expects coordinates in the unit square.")
    if "targets" in data and not np.array_equal(x, data["targets"]):
        raise ValueError("trunk_inputs and targets have inconsistent ordering.")
    if len(np.unique(s, axis=0)) != len(s) or len(np.unique(x, axis=0)) != len(x):
        raise ValueError("Duplicate sensor or trunk coordinates.")
    return data, b, x, y, s


def make_splits(data, n, seed, external_test, test_fraction):
    """Honor saved field-level splits; reserve an internal test set if needed."""
    rng = np.random.default_rng(seed)
    saved = data.get("split_indices")
    if saved is None:
        order = rng.permutation(n)
        n_val = max(1, round(0.1 * n))
        train, val, test = order[n_val:], order[:n_val], np.empty(0, dtype=int)
    else:
        train, val, test = (np.asarray(saved.get(k, []), dtype=np.int64).reshape(-1)
                            for k in ("train", "validation", "test"))
        all_indices = np.concatenate((train, val, test))
        if (np.any(all_indices < 0) or np.any(all_indices >= n)
                or len(np.unique(all_indices)) != len(all_indices)):
            raise ValueError("Dataset splits overlap or contain invalid indices.")
    if not len(val) and len(train) > 1:
        order = rng.permutation(train)
        n_val = max(1, round(0.1 * len(train)))
        train, val = order[n_val:], order[:n_val]
    if not external_test and not len(test):
        order = rng.permutation(train)
        n_test = max(1, round(test_fraction * n))
        if n_test >= len(train):
            raise ValueError("Not enough fields for separate training and testing.")
        train, test = order[n_test:], order[:n_test]
    if not len(train) or not len(val):
        raise ValueError("Nonempty, disjoint training and validation sets are required.")
    return train, val, test


def active_points(x, hard_bc):
    """Exclude deterministic boundary observations from a Gaussian density."""
    mask = x[:, 1] > 1e-12 if hard_bc else torch.ones_like(x[:, 1], dtype=torch.bool)
    if not mask.any():
        raise ValueError("No unconstrained observation points.")
    return mask


def verify_boundary(y, x, hard_bc):
    if hard_bc:
        bottom = x[:, 1] <= 1e-12
        if bottom.any() and np.max(np.abs(y[:, bottom])) > 1e-8 * max(1., np.max(np.abs(y))):
            raise ValueError("Solution data violate the homogeneous bottom boundary.")


def normal_nll(y, mean, std):
    """Elementwise Gaussian negative log-likelihood for positive std."""
    return 0.5 * LOG_2PI + torch.log(std) + 0.5 * ((y - mean) / std).square()


def train_epoch(model, optimizer, branch, coordinates, truth, batch_size,
                mc_samples, generator, grad_clip, kl_weight=1.0):
    """Minimize a minibatch estimate of the negative ELBO per scalar datum.

    The KL is divided by N_train * N_free (not the minibatch size). This is
    equivalent to scaling the minibatch likelihood to the full training set.
    Backpropagate each independent weight draw separately to bound memory.
    """
    model.train()
    n = len(branch)
    n_scalar = n * len(coordinates)
    indices = torch.randperm(n, device=branch.device, generator=generator)
    summed_nll, summed_kl = 0., 0.
    for idx in indices.split(batch_size):
        xb, yb = branch[idx], truth[idx] / model.output_scale
        optimizer.zero_grad(set_to_none=True)
        nll_value = 0.
        for _ in range(mc_samples):
            weights = model.draw_weights(generator)
            mu, std = model(xb, coordinates, weights=weights)
            nll = normal_nll(yb, mu / model.output_scale,
                             std / model.output_scale).mean()
            if not torch.isfinite(nll):
                raise FloatingPointError("Nonfinite likelihood; inspect initialization or learning rate.")
            (nll / mc_samples).backward()
            nll_value += float(nll.detach()) / mc_samples
        kl = model.kl_divergence() / n_scalar
        (kl_weight * kl).backward()
        if not torch.isfinite(kl):
            raise FloatingPointError("Nonfinite KL divergence.")
        if grad_clip > 0:
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip, error_if_nonfinite=True)
        else:
            if any(p.grad is not None and not torch.isfinite(p.grad).all()
                   for p in model.parameters()):
                raise FloatingPointError("Nonfinite variational gradient.")
        optimizer.step()
        summed_nll += len(idx) * nll_value
        summed_kl += len(idx) * float(kl.detach())
    return summed_nll / n, summed_kl / n


@torch.no_grad()
def evaluate(model, branch, coordinates, truth, mc_samples, batch_size, seed):
    """Evaluate predictive moments and pointwise mixture NLL on held-out fields.

    The same set of posterior draws is used across all field batches. A fixed
    validation seed makes model selection less sensitive to Monte Carlo noise.
    """
    model.eval()
    mask = active_points(coordinates, model.config["hard_bc"])
    means = torch.zeros_like(truth, dtype=torch.float64)
    m2 = torch.zeros_like(means)
    conditional = torch.zeros_like(means)
    log_mixture = torch.full((len(branch), int(mask.sum())), -torch.inf,
                             device=branch.device, dtype=torch.float64)
    gen = torch.Generator(device=branch.device).manual_seed(seed)
    for k in range(1, mc_samples + 1):
        weights = model.draw_weights(gen)
        for start in range(0, len(branch), batch_size):
            sl = slice(start, start + batch_size)
            mu, std = model(branch[sl], coordinates, weights=weights)
            mu, std = mu.double(), std.double()
            delta = mu - means[sl]
            means[sl] += delta / k
            m2[sl] += delta * (mu - means[sl])
            conditional[sl] += std.square() / mc_samples
            lp = -normal_nll(truth[sl, :][:, mask].double(), mu[:, mask], std[:, mask])
            log_mixture[sl] = torch.logaddexp(log_mixture[sl], lp)
    epistemic = (m2 / (mc_samples - 1)).clamp_min(0.)
    total = epistemic + conditional
    error = means - truth
    rel = torch.linalg.vector_norm(error, dim=1) / torch.linalg.vector_norm(truth.double(), dim=1).clamp_min(1e-15)
    covered = error[:, mask].abs() <= 1.95996398454 * total[:, mask].sqrt()
    metrics = {
        "relative_l2": float(rel.mean()), "rmse": float(error.square().mean().sqrt()),
        "predictive_nll": float(-(log_mixture - math.log(mc_samples)).mean()),
        "coverage_95_moment_matched": float(covered.double().mean()),
        "mean_epistemic_std": float(epistemic[:, mask].sqrt().mean()),
        "mean_conditional_std": float(conditional[:, mask].sqrt().mean()),
        "mean_total_std": float(total[:, mask].sqrt().mean()),
    }
    if not all(math.isfinite(v) for v in metrics.values()):
        raise FloatingPointError("Nonfinite predictive metrics.")
    return metrics, {"mean": means.cpu().numpy(), "epistemic_variance": epistemic.cpu().numpy(),
                     "conditional_variance": conditional.cpu().numpy(),
                     "variance": total.cpu().numpy(), "relative_l2": rel.cpu().numpy()}


@torch.no_grad()
def predict_field(model, branch_input, coordinates, n_samples=100, seed=1234,
                  full_covariance=False, return_samples=False):
    """Predict one field at arbitrary trunk points, in physical units.

    branch_input must use the fixed checkpoint sensor ordering. The conditional
    likelihood assumes independent errors across spatial coordinates. The
    epistemic covariance preserves spatial correlations through shared draws.
    This convenience function is detached; model.forward supports autograd.
    """
    if n_samples < 2:
        raise ValueError("At least two weight draws are required.")
    model.eval()
    device, dtype = model.branch_mean.device, model.branch_mean.dtype
    b = torch.as_tensor(branch_input, device=device, dtype=dtype).reshape(1, -1)
    x = torch.as_tensor(coordinates, device=device, dtype=dtype)
    if (b.shape[1] != model.config["n_sensors"] or x.ndim != 2 or x.shape[1] != 2
            or not len(x) or not torch.isfinite(b).all() or not torch.isfinite(x).all()
            or torch.any(x < 0) or torch.any(x > 1)):
        raise ValueError("Invalid branch vector or unit-square query coordinates.")
    gen = torch.Generator(device=device).manual_seed(seed)
    samples, variance = [], torch.zeros(len(x), device=device, dtype=torch.float64)
    for _ in range(n_samples):
        mu, sigma = model(b, x, weights=model.draw_weights(gen))
        samples.append(mu[0].double())
        variance += sigma[0].double().square() / n_samples
    samples = torch.stack(samples)
    mean = samples.mean(dim=0)
    centered = samples - mean
    epi = centered.square().sum(dim=0) / (n_samples - 1)
    out = {"mean": mean, "epistemic_variance": epi, "conditional_variance": variance,
           "variance": epi + variance, "std": (epi + variance).sqrt()}
    if full_covariance:
        cov = centered.T @ centered / (n_samples - 1)
        out.update(epistemic_covariance=cov, conditional_covariance=torch.diag(variance),
                   covariance=cov + torch.diag(variance))
    if return_samples:
        out["mean_samples"] = samples
    return out


def load_vb_deeponet(path, device="cpu"):
    """Restore the model, normalization buffers, and fixed sensor metadata."""
    # NumPy metadata are included; only trusted checkpoints may be loaded.
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model = VBDeepONet(**checkpoint["model_config"]).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, checkpoint


def write_json(path, payload):
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")


def atomic_checkpoint(path, payload):
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def save_convergence(history, output, best_epoch):
    """Save optimization and held-out accuracy diagnostics as CSV and figures."""
    with (output / "training_history.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    epochs = [h["epoch"] for h in history]
    specs = [
        ("elbo_convergence", "Negative ELBO / scalar datum", ["train_negative_elbo"], False),
        ("likelihood_convergence", "Predictive NLL (physical units)", ["train_predictive_nll", "validation_predictive_nll"], False),
        ("training_convergence", "Mean relative L2 error", ["train_relative_l2", "validation_relative_l2"], True),
        ("kl_convergence", "KL / scalar datum", ["train_kl_per_datum"], True),
    ]
    for name, ylabel, keys, log in specs:
        fig, ax = plt.subplots(figsize=(7, 4.5))
        for key in keys:
            values = np.asarray([h[key] for h in history])
            if log:
                ax.semilogy(epochs, np.maximum(values, 1e-30), label=key.replace("_", " "))
            else:
                ax.plot(epochs, values, label=key.replace("_", " "))
        ax.axvline(best_epoch, linestyle="--", label="Selected epoch")
        ax.set(xlabel="Epoch", ylabel=ylabel)
        ax.grid(True, alpha=.25)
        ax.legend()
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(output / f"{name}.{ext}", dpi=300)
        plt.close(fig)


def export_paraview(output, targets, fields):
    """Export fields on a tensor-product unit-square observation grid."""
    import dolfin as dl
    if dl.MPI.size(dl.MPI.comm_world) != 1:
        raise RuntimeError("ParaView export must run in serial.")
    xs, ys = np.unique(targets[:, 0]), np.unique(targets[:, 1])
    if (len(xs) < 2 or len(ys) < 2 or len(xs) * len(ys) != len(targets)
            or not np.allclose(xs, np.linspace(0, 1, len(xs)))
            or not np.allclose(ys, np.linspace(0, 1, len(ys)))):
        raise ValueError("ParaView export requires a uniform rectangular observation grid.")
    mesh = dl.RectangleMesh(dl.Point(0., 0.), dl.Point(1., 1.), len(xs)-1, len(ys)-1)
    V = dl.FunctionSpace(mesh, "Lagrange", 1)
    coords = V.tabulate_dof_coordinates().reshape(-1, 2)
    distances = np.linalg.norm(coords[:, None, :] - targets[None, :, :], axis=2)
    idx = distances.argmin(axis=1)
    if distances[np.arange(len(idx)), idx].max() > 1e-8 or len(np.unique(idx)) != len(targets):
        raise ValueError("Observation and ParaView DOF coordinates do not match.")
    for name, values in fields.items():
        u = dl.Function(V, name=name)
        u.vector().set_local(np.asarray(values)[idx])
        u.vector().apply("insert")
        dl.File(str(output / f"{name}.pvd")) << u


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data_file", default="./data_deeponet/pre/data.pkl")
    parser.add_argument("--test_data_file", default=None, help="Optional independent test dataset.")
    parser.add_argument("--output_path", default="./vb_deeponet_result")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--epochs", "--total_epochs", dest="epochs", type=int, default=5000)
    parser.add_argument("--batch_size", type=int, default=64, help="Number of complete parameter fields per batch.")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--branch_width", type=int, default=128)
    parser.add_argument("--trunk_width", type=int, default=128)
    parser.add_argument("--branch_depth", type=int, default=3)
    parser.add_argument("--trunk_depth", type=int, default=3)
    parser.add_argument("--latent_dim", type=int, default=64)
    parser.add_argument("--activation", choices=("tanh", "gelu"), default="tanh")
    parser.add_argument("--prior_std", type=float, default=1.)
    parser.add_argument("--init_std", type=float, default=.02)
    parser.add_argument("--likelihood", choices=("heteroscedastic", "fixed"), default="heteroscedastic")
    parser.add_argument("--sigma_floor", type=float, default=1e-4, help="Minimum conditional std before BC envelope (normalized units).")
    parser.add_argument("--fixed_sigma", type=float, default=.05, help="Fixed likelihood std before BC envelope (normalized units).")
    parser.add_argument("--no_hard_bc", action="store_true", help="Disable the bottom boundary envelope.")
    parser.add_argument("--mc_train", type=int, default=5, help="Weight draws per minibatch; paper used 25.")
    parser.add_argument("--mc_validation", type=int, default=20)
    parser.add_argument("--mc_test", type=int, default=100)
    parser.add_argument("--kl_weight", type=float, default=1., help="1 gives the standard ELBO; other values temper the KL.")
    parser.add_argument("--grad_clip", type=float, default=10., help="Zero disables gradient clipping.")
    parser.add_argument("--test_fraction", type=float, default=.1, help="Reserved from training if no test split/file is available.")
    parser.add_argument("--selection_metric", choices=("predictive_nll", "relative_l2"), default="predictive_nll")
    parser.add_argument("--train_eval_fields", type=int, default=128, help="Fixed training subset for predictive diagnostics; 0 uses all.")
    parser.add_argument("--n_export", type=int, default=5)
    parser.add_argument("--export_paraview", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    positive = (args.epochs, args.batch_size, args.branch_width, args.trunk_width,
                args.latent_dim, args.mc_train)
    numeric = (args.lr, args.prior_std, args.init_std, args.sigma_floor, args.fixed_sigma,
               args.kl_weight, args.grad_clip, args.test_fraction)
    if (min(positive) < 1 or min(args.mc_validation, args.mc_test) < 2
            or min(args.branch_depth, args.trunk_depth, args.n_export, args.seed, args.train_eval_fields) < 0
            or not np.isfinite(numeric).all() or min(numeric[:5]) <= 0
            or args.init_std > 10 or min(args.kl_weight, args.grad_clip) < 0
            or not 0 < args.test_fraction < 1):
        parser.error("Invalid architecture, sampling, or optimization configuration.")
    return args


def main(argv=None):
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable.")
    output = Path(args.output_path)
    output.mkdir(parents=True, exist_ok=True)
    start_time = time.perf_counter()
    data, b, x, y, sensors = load_dataset(args.data_file)
    if data.get("metadata", {}).get("stage") == "test":
        raise ValueError("A test-stage dataset cannot be used for training.")
    hard_bc = not args.no_hard_bc
    verify_boundary(y, x, hard_bc)
    train, val, test = make_splits(data, len(b), args.seed, bool(args.test_data_file), args.test_fraction)
    if args.test_data_file:
        if Path(args.data_file).resolve() == Path(args.test_data_file).resolve():
            raise ValueError("External test data must be a distinct file.")
        test_data, b_test, x_test, y_test, s_test = load_dataset(args.test_data_file)
        if not np.array_equal(sensors, s_test):
            raise ValueError("External test branch sensors must match training ordering exactly.")
        # Catch accidental reuse of the identical branch input fields.
        seen = {row.tobytes() for row in b[np.concatenate((train, val))]}
        if any(row.tobytes() in seen for row in b_test):
            raise ValueError("External test fields duplicate training/validation branch inputs.")
        saved_test = np.asarray(test_data.get("split_indices", {}).get("test", []), dtype=int)
        test_ids = saved_test if len(saved_test) else np.arange(len(b_test))
        if np.any(test_ids < 0) or np.any(test_ids >= len(b_test)) or len(np.unique(test_ids)) != len(test_ids):
            raise ValueError("Invalid external test indices.")
        b_test, y_test = b_test[test_ids], y_test[test_ids]
    else:
        b_test, x_test, y_test, test_ids = b[test], x, y[test], test
    verify_boundary(y_test, x_test, hard_bc)
    LOGGER.info("Fields: train=%d validation=%d test=%d", len(train), len(val), len(test_ids))
    model_keys = ("branch_width", "trunk_width", "branch_depth", "trunk_depth", "latent_dim",
                  "activation", "prior_std", "init_std", "likelihood", "sigma_floor", "fixed_sigma")
    model = VBDeepONet(n_sensors=b.shape[1], hard_bc=hard_bc,
                      **{k: getattr(args, k) for k in model_keys}).to(device)
    def tensor(a):
        return torch.as_tensor(a, dtype=torch.float32, device=device)
    # Fit normalization on training fields only. Do not shift the output by a
    # nonzero mean, which would interfere with the exact boundary constraint.
    branch_std = b[train].std(axis=0)
    branch_std[branch_std < max(1e-12, 1e-8 * branch_std.max())] = 1.
    coords = tensor(x)
    mask = active_points(coords, hard_bc)
    y_scale = np.sqrt(np.mean(y[train][:, mask.cpu().numpy()]**2))
    if not np.isfinite(y_scale) or y_scale <= 1e-15:
        raise ValueError("Training solution scale is zero or invalid.")
    with torch.no_grad():
        model.branch_mean.copy_(tensor(b[train].mean(axis=0)))
        model.branch_std.copy_(tensor(branch_std))
        model.output_scale.copy_(tensor(y_scale))
    bt, yt = tensor(b[train]), tensor(y[train])
    bv, yv = tensor(b[val]), tensor(y[val])
    bx, xx, yx = tensor(b_test), tensor(x_test), tensor(y_test)
    subset = np.random.default_rng(args.seed + 1).permutation(len(train))
    if args.train_eval_fields:
        subset = subset[:args.train_eval_fields]
    subset = torch.as_tensor(subset, device=device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    gen = torch.Generator(device=device).manual_seed(args.seed + 2)
    write_json(output / "training_config.json", vars(args))
    splits = {"train": train, "validation": val, "test": test_ids,
              "test_is_external": bool(args.test_data_file)}
    best_score, best_epoch, history = math.inf, 0, []
    save_path = output / "vb_deeponet.pt"
    LOGGER.info("Variational parameters: %d | weight variables: %d | active points: %d",
                sum(p.numel() for p in model.parameters()), sum(p.numel() for p in model.parameters())//2,
                int(mask.sum()))
    for epoch in range(1, args.epochs + 1):
        nll, kl = train_epoch(model, optimizer, bt, coords[mask], yt[:, mask],
                              args.batch_size, args.mc_train, gen, args.grad_clip, args.kl_weight)
        tm, _ = evaluate(model, bt[subset], coords, yt[subset], args.mc_validation,
                         args.batch_size, args.seed + 3)
        vm, _ = evaluate(model, bv, coords, yv, args.mc_validation,
                         args.batch_size, args.seed + 4)
        # Training ELBO is averaged across actual stochastic optimizer steps;
        # predictive diagnostics use the weights at the end of the epoch.
        row = {"epoch": epoch, "train_expected_nll_normalized": nll,
               "train_kl_per_datum": kl, "train_negative_elbo": nll + kl,
               "train_optimized_objective": nll + args.kl_weight * kl}
        row.update({f"train_{k}": v for k, v in tm.items()})
        row.update({f"validation_{k}": v for k, v in vm.items()})
        history.append(row)
        score = vm[args.selection_metric]
        if score < best_score:
            best_score, best_epoch = score, epoch
            atomic_checkpoint(save_path, {
                "schema_version": 1, "architecture": "VB-DeepONet",
                "model_config": model.config, "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "sensor_coordinates": sensors, "targets": x,
                "dataset_metadata": data.get("metadata", {}), "split_indices": splits,
                "training_config": vars(args), "best_epoch": epoch,
                "best_validation_score": score, "history": list(history),
            })
        if epoch == 1 or epoch % max(1, args.epochs // 20) == 0 or epoch == args.epochs:
            LOGGER.info("Epoch %d/%d | -ELBO %.4e | train rel L2 %.4e | val rel L2 %.4e | val NLL %.4e",
                        epoch, args.epochs, nll + kl, tm["relative_l2"], vm["relative_l2"], vm["predictive_nll"])
    save_convergence(history, output, best_epoch)
    model, checkpoint = load_vb_deeponet(save_path, device)
    checkpoint["history"] = history
    atomic_checkpoint(save_path, checkpoint)
    metrics, predictions = evaluate(model, bx, xx, yx, args.mc_test, args.batch_size, args.seed + 5)
    metrics.update(best_epoch=best_epoch, n_test=len(test_ids), elapsed_seconds=time.perf_counter() - start_time)
    write_json(output / "test_metrics.json", metrics)
    np.savez_compressed(output / "test_predictions.npz", **predictions, truth=y_test,
                        targets=x_test, test_indices=test_ids, branch_inputs=b_test,
                        sensor_coordinates=sensors, std=np.sqrt(predictions["variance"]))
    # Export a small set of full covariance matrices; all test fields retain
    # marginal uncertainties in test_predictions.npz.
    for i in range(min(args.n_export, len(test_ids))):
        # Use the same posterior draws as evaluate for consistent statistics.
        field = predict_field(model, b_test[i], x_test, args.mc_test, args.seed + 5, True)
        arrays = {k: v.cpu().numpy() for k, v in field.items()}
        folder = output / f"test_field_{i + 1:03d}"
        folder.mkdir(exist_ok=True)
        np.savez_compressed(folder / "field.npz", **arrays, truth=y_test[i],
                            targets=x_test, branch_input=b_test[i], test_index=test_ids[i])
        if args.export_paraview:
            try:
                export_paraview(folder, x_test, {
                    "u_true": y_test[i], "u_mean": arrays["mean"], "u_std": arrays["std"],
                    "u_epistemic_std": np.sqrt(arrays["epistemic_variance"]),
                    "u_conditional_std": np.sqrt(arrays["conditional_variance"]),
                })
            except ImportError:
                LOGGER.warning("dolfin is unavailable; skipping ParaView export.")
                args.export_paraview = False
    LOGGER.info("Selected epoch %d | test relative L2 %.6e | RMSE %.6e | 95%% coverage %.3f",
                best_epoch, metrics["relative_l2"], metrics["rmse"], metrics["coverage_95_moment_matched"])
    LOGGER.info("Saved checkpoint and diagnostics to %s", output)
    return save_path


if __name__ == "__main__":
    main()
