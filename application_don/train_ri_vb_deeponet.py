"""Train a residual-informed variational Bayesian DeepONet (RI-VB-DeepONet).

This final training stage uses a fixed, pretrained GP inadequacy posterior:
    u_i | w ~ N(F_w(m_i) + mu_GP(m_i), K_GP(m_i) + jitter * I).

The variational weight posterior is diagonal Gaussian; Adam minimizes a
Monte Carlo estimate of the negative ELBO. Spatial correlations within each
field are retained, while different training fields are treated as independent
likelihood blocks. No preliminary network weights, learned noise head, or
additional data noise are used. Numerical jitter is not predictive uncertainty.

Dependencies: numpy, scipy, torch, matplotlib; companion repository modules
train_vb_deeponet.py and train_gp_inadequacy.py. Optional dolfin for ParaView.
Only load trusted pickle datasets and PyTorch checkpoints.
"""
from __future__ import annotations

import argparse
import logging
import math
import shutil
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from scipy.spatial import cKDTree

from train_vb_deeponet import (
    VBDeepONet, load_dataset, make_splits, verify_boundary, active_points,
    write_json, atomic_checkpoint, save_convergence, export_paraview,
)
from train_gp_inadequacy import load_gp, predict_field as predict_gp_field

LOGGER = logging.getLogger(__name__)
LOG_2PI = math.log(2.0 * math.pi)


class RIVBDeepONet(VBDeepONet):
    """Mean-only Bayesian operator; the frozen GP supplies the likelihood."""

    def __init__(self, **config):
        # The companion class's fixed mode has a single Bayesian output node.
        # Its fixed standard deviation is zero and is deliberately unused.
        config.update(likelihood="fixed", fixed_sigma=0.0)
        super().__init__(**config)

    def forward(self, branch_inputs, coordinates, weights=None, sample=True):
        mean, _ = super().forward(branch_inputs, coordinates, weights, sample)
        return mean


def tensor(a, device, dtype=torch.float64):
    """Convert array-like input while retaining autograd for tensor inputs."""
    return torch.as_tensor(a, device=device, dtype=dtype)


def parameter_permutation(source, destination):
    """Return indices mapping a CG1 coefficient vector into GP DOF order.

    Coordinate matching handles permutations, not changes of FE basis or mesh.
    Both meshes must use the same CG1 triangulation and physical domain.
    """
    a, b = np.asarray(source, dtype=float), np.asarray(destination, dtype=float)
    if (a.ndim != 2 or a.shape != b.shape or a.shape[1] != 2
            or not len(a) or not np.isfinite(a).all() or not np.isfinite(b).all()):
        raise ValueError("GP and solution parameter coordinates must have matching (d_m, 2) shapes.")
    if len(np.unique(a, axis=0)) != len(a) or len(np.unique(b, axis=0)) != len(b):
        raise ValueError("Duplicate CG1 DOF coordinates.")
    distance, idx = cKDTree(a).query(b)
    if np.max(distance) > 1e-8 or len(np.unique(idx)) != len(a):
        raise ValueError("Parameter meshes differ; represent inputs in the fixed GP basis first.")
    return idx


def aligned_parameters(data, gp_checkpoint, n_fields):
    """Validate and reorder the full FE fields, never the branch sensor values."""
    m = np.asarray(data["parameter"], dtype=np.float64)
    source = np.asarray(data["parameter_dof_coordinates"])
    if m.shape != (n_fields, len(source)) or not np.isfinite(m).all():
        raise ValueError("Invalid or nonfinite FE parameter snapshots.")
    return m[:, parameter_permutation(source, gp_checkpoint["parameter_dof_coordinates"])]


@torch.no_grad()
def gp_field(gp, gp_checkpoint, parameter, coordinates, hard_bc, full_covariance=True):
    """Return the latent GP posterior in physical units and enforce its trace.

    If the original GP is not boundary constrained, this projects the predicted
    boundary entries to zero. Interior predictions are not conditioned anew.
    """
    mean, covariance = predict_gp_field(
        gp, gp_checkpoint, parameter=parameter, coordinates=coordinates,
        full_covariance=full_covariance, include_noise=False,
    )
    mean, covariance = mean.double(), covariance.double()
    if hard_bc:
        mask = tensor(coordinates, mean.device)[:, 1] > 1e-12
        mean = mean * mask
        covariance = covariance * (mask[:, None] * mask[None, :] if full_covariance else mask)
    if not torch.isfinite(mean).all() or not torch.isfinite(covariance).all():
        raise FloatingPointError("Nonfinite GP posterior.")
    if full_covariance:
        covariance = (covariance + covariance.T) / 2
    return mean, covariance


def stable_cholesky(covariance, relative_jitter, absolute_jitter):
    """Factor a covariance with a small, explicitly recorded diagonal jitter."""
    scale = float(covariance.diagonal().abs().max())
    jitter = max(relative_jitter * scale, absolute_jitter)
    eye = torch.eye(len(covariance), dtype=covariance.dtype, device=covariance.device)
    for _ in range(6):
        factor, info = torch.linalg.cholesky_ex(covariance + jitter * eye)
        if int(info.item()) == 0 and torch.isfinite(factor).all():
            return factor, jitter
        jitter *= 10
    raise RuntimeError("GP covariance factorization failed; inspect GP posterior and jitter.")


@dataclass
class FieldData:
    """One split, with CPU/disk covariance factors and device-resident fields."""
    branch: torch.Tensor
    coordinates: torch.Tensor
    truth: torch.Tensor
    gp_mean: torch.Tensor
    gp_variance: torch.Tensor
    mask: torch.Tensor
    factors: np.ndarray
    jitter: np.ndarray
    logdet: torch.Tensor
    parameters: np.ndarray
    indices: np.ndarray

    def __len__(self):
        return len(self.branch)

    @property
    def n_active(self):
        return int(self.mask.sum())

    def factor_batch(self, idx):
        # Advanced indexing makes a contiguous batch, not a full cache copy.
        return tensor(self.factors[idx.detach().cpu().numpy()], self.branch.device)


@torch.no_grad()
def prepare_split(name, branch, coords, truth, parameters, indices, gp, gp_ck,
                  model, args, output):
    """Precompute fixed per-field latent GP statistics and Cholesky factors.

    The dense factors are cached in .npy memory maps on disk by default. Only
    one minibatch is transferred to the training device at a time.
    """
    device, dtype = model.branch_mean.device, model.branch_mean.dtype
    x = tensor(coords, device, dtype)
    mask = active_points(x, model.config["hard_bc"])
    free = np.flatnonzero(mask.cpu().numpy())
    n, p = len(branch), len(free)
    shape = (n, p, p)
    if args.covariance_cache == "disk":
        folder = output / "gp_likelihood_cache"
        folder.mkdir(exist_ok=True)
        required = n * p * p * 8
        if shutil.disk_usage(folder).free < required + 1024**2:
            raise OSError(f"Insufficient disk space for {name} GP factors ({required / 1e9:.2f} GB).")
        factors = np.lib.format.open_memmap(folder / f"{name}_cholesky.npy", mode="w+",
                                             dtype=np.float64, shape=shape)
    else:
        factors = np.empty(shape, dtype=np.float64)
    means, variances = np.empty_like(truth), np.empty_like(truth)
    jitters, logdet = np.empty(n), np.empty(n)
    LOGGER.info("Precomputing %s GP likelihood: %d fields, %d free points, %.3f GB factors",
                name, n, p, n*p*p*8/1e9)
    for i in range(n):
        mu, cov = gp_field(gp, gp_ck, parameters[i], coords, model.config["hard_bc"])
        free_gp = torch.as_tensor(free, device=cov.device)
        factor, jitters[i] = stable_cholesky(cov[free_gp][:, free_gp], args.jitter, args.absolute_jitter)
        means[i], variances[i] = mu.cpu().numpy(), cov.diagonal().clamp_min(0).cpu().numpy()
        factors[i] = factor.cpu().numpy()
        logdet[i] = float(2 * factor.diagonal().log().sum())
        if (i + 1) % max(1, n // 10) == 0 or i + 1 == n:
            LOGGER.info("%s GP factors: %d/%d", name, i + 1, n)
    if isinstance(factors, np.memmap):
        factors.flush()
    if np.max(jitters) > 1.01 * max(args.absolute_jitter, args.jitter * np.max(variances)):
        LOGGER.warning("%s: adaptive jitter increased for at least one field.", name)
    np.savez_compressed(output / f"{name}_gp_statistics.npz", indices=indices,
                        targets=coords, gp_mean=means, gp_variance=variances,
                        active_indices=free, jitter=jitters, logdet=logdet)
    return FieldData(tensor(branch, device, dtype), x, tensor(truth, device),
                     tensor(means, device), tensor(variances, device), mask,
                     factors, jitters, tensor(logdet, device), parameters, indices)


def gaussian_field_nll(residual, factor, logdet):
    """Joint Gaussian NLL per field using triangular solves, never an inverse."""
    whitened = torch.linalg.solve_triangular(factor, residual.double().unsqueeze(-1), upper=False)
    return 0.5 * (whitened.square().sum(dim=(-2, -1)) + logdet + residual.shape[-1] * LOG_2PI)


def train_epoch(model, optimizer, data, args, generator):
    """Unbiased minibatch negative ELBO / (N_train * N_free).

    Each sampled set of Bayesian weights is shared across all coordinates in a
    field and across the fields of its minibatch. GP statistics are fixed.
    """
    model.train()
    order = torch.randperm(len(data), device=data.branch.device, generator=generator)
    total_nll = total_kl = 0.0
    p = data.n_active
    x = data.coordinates[data.mask]
    for idx in order.split(args.batch_size):
        factor = data.factor_batch(idx)
        target = (data.truth[idx] - data.gp_mean[idx])[:, data.mask]
        optimizer.zero_grad(set_to_none=True)
        batch_nll = 0.0
        for _ in range(args.mc_train):
            prediction = model(data.branch[idx], x, weights=model.draw_weights(generator))
            nll = gaussian_field_nll(target - prediction, factor, data.logdet[idx]).mean() / p
            if not torch.isfinite(nll):
                raise FloatingPointError("Nonfinite RI likelihood.")
            (nll / args.mc_train).backward()
            batch_nll += float(nll.detach()) / args.mc_train
        kl = model.kl_divergence() / (len(data) * p)
        if not torch.isfinite(kl):
            raise FloatingPointError("Nonfinite weight KL.")
        kl.backward()
        if args.grad_clip > 0:
            nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip, error_if_nonfinite=True)
        elif any(param.grad is not None and not torch.isfinite(param.grad).all() for param in model.parameters()):
            raise FloatingPointError("Nonfinite gradient.")
        optimizer.step()
        total_nll += len(idx) * batch_nll
        total_kl += len(idx) * float(kl.detach())
    return total_nll / len(data), total_kl / len(data)


@torch.no_grad()
def evaluate(model, data, mc_samples, batch_size, seed, subset=None):
    """Estimate predictive moments and joint-field mixture NLL per free point.

    Fixed seeds reuse the same coherent weight draws for each field batch.
    Coverage is a pointwise moment-matched diagnostic, not a joint region.
    """
    model.eval()
    device = data.branch.device
    ids = torch.arange(len(data), device=device) if subset is None else subset
    outputs = {k: [] for k in ("mean", "base_mean", "epistemic_variance", "gp_variance", "variance", "relative_l2", "joint_nll")}
    for idx in ids.split(batch_size):
        gen = torch.Generator(device=device).manual_seed(seed)
        factor = data.factor_batch(idx)
        truth, gp_mean = data.truth[idx], data.gp_mean[idx]
        means = torch.zeros_like(truth)
        m2 = torch.zeros_like(truth)
        log_mix = torch.full((len(idx),), -torch.inf, dtype=torch.float64, device=device)
        for k in range(1, mc_samples + 1):
            mu = model(data.branch[idx], data.coordinates, weights=model.draw_weights(gen)).double()
            delta = mu - means
            means += delta / k
            m2 += delta * (mu - means)
            residual = (truth - gp_mean - mu)[:, data.mask]
            log_mix = torch.logaddexp(log_mix, -gaussian_field_nll(residual, factor, data.logdet[idx]))
        epi = (m2 / (mc_samples - 1)).clamp_min(0)
        gp_var = data.gp_variance[idx]
        mean = means + gp_mean
        rel = torch.linalg.vector_norm(mean - truth, dim=1) / torch.linalg.vector_norm(truth, dim=1).clamp_min(1e-15)
        result = dict(mean=mean, base_mean=means, epistemic_variance=epi,
                      gp_variance=gp_var, variance=epi + gp_var, relative_l2=rel,
                      joint_nll=-(log_mix - math.log(mc_samples)) / data.n_active)
        for key, value in result.items():
            outputs[key].append(value.cpu().numpy())
    out = {k: np.concatenate(v) for k, v in outputs.items()}
    truth = data.truth[ids].cpu().numpy()
    mask = data.mask.cpu().numpy()
    err = out["mean"] - truth
    metrics = dict(relative_l2=float(out["relative_l2"].mean()),
                   rmse=float(np.sqrt(np.mean(err**2))),
                   predictive_nll=float(out["joint_nll"].mean()),
                   coverage_95_moment_matched=float(np.mean(np.abs(err[:, mask]) <= 1.95996398454 * np.sqrt(out["variance"][:, mask]))),
                   mean_epistemic_std=float(np.sqrt(out["epistemic_variance"][:, mask]).mean()),
                   mean_gp_std=float(np.sqrt(out["gp_variance"][:, mask]).mean()),
                   mean_total_std=float(np.sqrt(out["variance"][:, mask]).mean()))
    if not all(math.isfinite(v) for v in metrics.values()):
        raise FloatingPointError("Nonfinite RI predictive metrics.")
    return metrics, out


def load_ri_vb_deeponet(path, device="cpu"):
    """Restore final variational weights, normalization and sensor metadata."""
    ck = torch.load(path, map_location=device, weights_only=False)
    if ck.get("architecture") != "RI-VB-DeepONet":
        raise ValueError("Expected an RI-VB-DeepONet checkpoint.")
    dtype = ck["state_dict"]["branch_mean"].dtype
    model = RIVBDeepONet(**ck["model_config"]).to(device=device, dtype=dtype)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model, ck


@torch.no_grad()
def predict_ri_field(model, checkpoint, gp, gp_checkpoint, parameter, branch_input,
                     coordinates=None, n_samples=100, seed=1234, full_covariance=True,
                     parameter_dof_coordinates=None, return_samples=False):
    """Predict the latent RI solution at arbitrary coordinates in the unit square.

    Branch input must use the checkpoint's fixed sensor order. Parameter input
    defaults to the final training dataset's saved FE order; supply coordinates
    explicitly for a different DOF permutation. Both must describe the same field.
    Returns detached physical-unit tensors, with GP and weight uncertainty
    separated. The conditional GP observation noise and jitter are excluded.
    """
    if n_samples < 2:
        raise ValueError("At least two weight draws are required.")
    model.eval()
    device, dtype = model.branch_mean.device, model.branch_mean.dtype
    coords = checkpoint["targets"] if coordinates is None else coordinates
    x = tensor(coords, device, dtype)
    b = tensor(branch_input, device, dtype).reshape(1, -1)
    if (x.ndim != 2 or x.shape[1] != 2 or not len(x) or b.shape[1] != model.config["n_sensors"]
            or not torch.isfinite(x).all() or not torch.isfinite(b).all() or torch.any((x < 0) | (x > 1))):
        raise ValueError("Invalid branch vector or spatial query coordinates.")
    source = checkpoint["parameter_dof_coordinates"] if parameter_dof_coordinates is None else parameter_dof_coordinates
    idx = parameter_permutation(source, gp_checkpoint["parameter_dof_coordinates"])
    p = tensor(parameter, gp.q_mean.device, gp.q_mean.dtype).reshape(-1)
    if p.numel() != len(idx) or not torch.isfinite(p).all():
        raise ValueError("Invalid full parameter vector.")
    p = p[torch.as_tensor(idx, device=p.device)]
    # Use original double-precision query coordinates, not rounded network inputs.
    gm, gc = gp_field(gp, gp_checkpoint, p, coords, model.config["hard_bc"], full_covariance)
    gm, gc = gm.to(device), gc.to(device)
    gen = torch.Generator(device=device).manual_seed(seed)
    samples = torch.stack([model(b, x, weights=model.draw_weights(gen))[0].double()
                           for _ in range(n_samples)])
    base = samples.mean(0)
    centered = samples - base
    epi = centered.square().sum(0) / (n_samples - 1)
    gvar = (gc.diagonal() if full_covariance else gc).clamp_min(0)
    result = dict(mean=base + gm, base_mean=base, gp_mean=gm,
                  epistemic_variance=epi, gp_variance=gvar, variance=epi + gvar,
                  std=(epi + gvar).sqrt())
    if full_covariance:
        ec = centered.T @ centered / (n_samples - 1)
        result.update(epistemic_covariance=ec, gp_covariance=gc, covariance=ec + gc)
    if return_samples:
        # Conditional mean draws, not draws of GP inadequacy.
        result["mean_samples"] = samples + gm
    return result


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data_file", default="./data_deeponet/fit/data.pkl")
    parser.add_argument("--test_data_file", default=None)
    parser.add_argument("--gp_checkpoint", default="./deeponet_gp_result/gp_inadequacy.pt")
    parser.add_argument("--output_path", default="./ri_vb_deeponet_result/")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--gp_device", default=None, help="GP evaluation device; defaults to --device")
    parser.add_argument("--dtype", choices=("float32", "float64"), default="float32", help="Network precision; likelihood solves always float64")
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--branch_width", type=int, default=128)
    parser.add_argument("--trunk_width", type=int, default=128)
    parser.add_argument("--branch_depth", type=int, default=3)
    parser.add_argument("--trunk_depth", type=int, default=3)
    parser.add_argument("--latent_dim", type=int, default=64)
    parser.add_argument("--activation", choices=("tanh", "gelu"), default="tanh")
    parser.add_argument("--prior_std", type=float, default=1.0)
    parser.add_argument("--init_std", type=float, default=0.02)
    parser.add_argument("--mc_train", type=int, default=5)
    parser.add_argument("--mc_validation", type=int, default=20)
    parser.add_argument("--mc_test", type=int, default=100)
    parser.add_argument("--jitter", type=float, default=1e-6, help="Relative diagonal stabilization of the GP covariance")
    parser.add_argument("--absolute_jitter", type=float, default=1e-14, help="Minimum numerical jitter in squared physical units")
    parser.add_argument("--covariance_cache", choices=("disk", "memory"), default="disk")
    parser.add_argument("--grad_clip", type=float, default=10.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test_fraction", type=float, default=0.1)
    parser.add_argument("--n_train", type=int, default=None, help="Optional cap on saved training split")
    parser.add_argument("--n_validation", type=int, default=None)
    parser.add_argument("--n_test", type=int, default=None)
    parser.add_argument("--train_eval_fields", type=int, default=64, help="Fixed training diagnostic subset; 0 uses all")
    parser.add_argument("--selection_metric", choices=("predictive_nll", "relative_l2"), default="predictive_nll")
    parser.add_argument("--n_export", type=int, default=5)
    parser.add_argument("--export_paraview", action="store_true")
    parser.add_argument("--no_hard_bc", action="store_true")
    args = parser.parse_args(argv)
    for key in ("epochs", "batch_size", "branch_width", "trunk_width", "latent_dim", "mc_train"):
        if getattr(args, key) < 1:
            parser.error(f"--{key} must be positive")
    if min(args.mc_validation, args.mc_test) < 2 or min(args.branch_depth, args.trunk_depth, args.n_export, args.train_eval_fields, args.seed) < 0:
        parser.error("Invalid Monte Carlo, architecture, export or seed setting")
    for key in ("n_train", "n_validation", "n_test"):
        if getattr(args, key) is not None and getattr(args, key) < 1:
            parser.error(f"--{key} must be positive")
    if (not all(math.isfinite(v) and v > 0 for v in (args.lr, args.prior_std, args.init_std, args.jitter, args.absolute_jitter))
            or not 0 < args.test_fraction < 1 or not math.isfinite(args.grad_clip) or args.grad_clip < 0):
        parser.error("Invalid optimizer, prior, jitter or split settings")
    return args


def cap(indices, count):
    if count is not None and count > len(indices):
        raise ValueError(f"Requested {count} fields from a split with only {len(indices)}.")
    return indices if count is None else indices[:count]


def main(argv=None):
    """Train, select, evaluate and export the final inadequacy-aware operator."""
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)
    gp_device = torch.device(args.gp_device or args.device)
    if any(d.type == "cuda" for d in (device, gp_device)) and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable.")
    dtype = getattr(torch, args.dtype)
    output = Path(args.output_path)
    output.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    gp, gp_ck = load_gp(args.gp_checkpoint, device=gp_device)
    gp.requires_grad_(False)
    if gp_ck["transform"].get("basis") != "finite_element":
        LOGGER.warning("GP uses a reduced basis; full FE parameters will be encoded using its saved transform.")
    data, b, x, y, sensors = load_dataset(args.data_file)
    if data.get("metadata", {}).get("stage") == "test":
        raise ValueError("A test-stage dataset cannot be used for training.")
    if data.get("metadata", {}).get("stage") == "pre":
        LOGGER.warning("Reusing preliminary solution data; use independent fit data for research evaluation.")
    m = aligned_parameters(data, gp_ck, len(b))
    hard_bc = not args.no_hard_bc
    verify_boundary(y, x, hard_bc)
    train, val, test = make_splits(data, len(b), args.seed, bool(args.test_data_file), args.test_fraction)
    train, val = cap(train, args.n_train), cap(val, args.n_validation)
    if args.test_data_file:
        if Path(args.test_data_file).resolve() == Path(args.data_file).resolve():
            raise ValueError("External test data must be a separate file.")
        test_data, bx, xx, yx, sx = load_dataset(args.test_data_file)
        if not np.array_equal(sensors, sx):
            raise ValueError("Training and test branch sensors must match in order.")
        mx = aligned_parameters(test_data, gp_ck, len(bx))
        test = np.asarray(test_data.get("split_indices", {}).get("test", []), dtype=int)
        if not len(test):
            test = np.arange(len(bx))
        if np.any(test < 0) or np.any(test >= len(bx)) or len(np.unique(test)) != len(test):
            raise ValueError("Invalid external test indices.")
        test = cap(test, args.n_test)
        seen = {row.tobytes() for row in m[np.concatenate((train, val))]}
        if any(row.tobytes() in seen for row in mx[test]):
            raise ValueError("External test data duplicate training/validation parameter fields.")
        original_test_parameters = np.asarray(test_data["parameter"])[test]
        test_parameter_coords = np.asarray(test_data["parameter_dof_coordinates"])
    else:
        test = cap(test, args.n_test)
        bx, xx, yx, mx = b, x, y, m
        original_test_parameters = np.asarray(data["parameter"])[test]
        test_parameter_coords = np.asarray(data["parameter_dof_coordinates"])
    verify_boundary(yx[test], xx, hard_bc)
    # Random initialization: no preliminary neural operator is loaded.
    model = RIVBDeepONet(n_sensors=b.shape[1], hard_bc=hard_bc,
                        **{k: getattr(args, k) for k in ("branch_width", "trunk_width", "branch_depth", "trunk_depth", "latent_dim", "activation", "prior_std", "init_std")}).to(device=device, dtype=dtype)
    branch_std = b[train].std(axis=0)
    branch_std[branch_std < max(1e-12, 1e-8 * branch_std.max())] = 1.0
    active = x[:, 1] > 1e-12 if hard_bc else np.ones(len(x), dtype=bool)
    if not active.any():
        raise ValueError("No unconstrained training observations.")
    scale = float(np.sqrt(np.mean(y[train][:, active]**2)))
    if not math.isfinite(scale) or scale <= 1e-15:
        raise ValueError("Invalid training solution scale.")
    with torch.no_grad():
        model.branch_mean.copy_(tensor(b[train].mean(0), device, dtype))
        model.branch_std.copy_(tensor(branch_std, device, dtype))
        model.output_scale.copy_(tensor(scale, device, dtype))
    write_json(output / "training_config.json", vars(args))
    tr = prepare_split("train", b[train], x, y[train], m[train], train, gp, gp_ck, model, args, output)
    va = prepare_split("validation", b[val], x, y[val], m[val], val, gp, gp_ck, model, args, output)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    gen = torch.Generator(device=device).manual_seed(args.seed + 2)
    subset = np.random.default_rng(args.seed + 1).permutation(len(train))
    if args.train_eval_fields:
        subset = subset[:args.train_eval_fields]
    subset = torch.as_tensor(subset, device=device)
    save_path = output / "ri_vb_deeponet.pt"
    best_score, best_epoch, history = math.inf, 0, []
    for epoch in range(1, args.epochs + 1):
        nll, kl = train_epoch(model, optimizer, tr, args, gen)
        tm, _ = evaluate(model, tr, args.mc_validation, args.batch_size, args.seed + 3, subset)
        vm, _ = evaluate(model, va, args.mc_validation, args.batch_size, args.seed + 4)
        row = dict(epoch=epoch, train_expected_nll=nll, train_kl_per_datum=kl,
                   train_negative_elbo=nll + kl)
        row.update({f"train_{k}": v for k, v in tm.items()})
        row.update({f"validation_{k}": v for k, v in vm.items()})
        history.append(row)
        score = vm[args.selection_metric]
        if score < best_score:
            best_score, best_epoch = score, epoch
            atomic_checkpoint(save_path, dict(
                schema_version=1, architecture="RI-VB-DeepONet", model_config=model.config,
                state_dict={k: v.detach().cpu() for k, v in model.state_dict().items()},
                sensor_coordinates=sensors, targets=x,
                parameter_dof_coordinates=np.asarray(data["parameter_dof_coordinates"]),
                gp_checkpoint=str(Path(args.gp_checkpoint).resolve()),
                likelihood="fixed latent GP mean and block-diagonal GP covariance plus numerical jitter",
                dataset_metadata=data.get("metadata", {}), training_config=vars(args),
                split_indices=dict(train=train, validation=val, test=test, test_is_external=bool(args.test_data_file)),
                best_epoch=epoch, best_validation_score=score, history=list(history)))
        if epoch == 1 or epoch % max(1, args.epochs // 20) == 0 or epoch == args.epochs:
            LOGGER.info("Epoch %d/%d | -ELBO %.5e | train rel L2 %.5e | val rel L2 %.5e | val NLL %.5e",
                        epoch, args.epochs, nll + kl, tm["relative_l2"], vm["relative_l2"], vm["predictive_nll"])
    save_convergence(history, output, best_epoch)
    model, ck = load_ri_vb_deeponet(save_path, device)
    ck["history"] = history
    atomic_checkpoint(save_path, ck)
    te = prepare_split("test", bx[test], xx, yx[test], mx[test], test, gp, gp_ck, model, args, output)
    metrics, predictions = evaluate(model, te, args.mc_test, args.batch_size, args.seed + 5)
    metrics.update(best_epoch=best_epoch, n_test=len(test), elapsed_seconds=time.perf_counter()-start)
    write_json(output / "test_metrics.json", metrics)
    np.savez_compressed(output / "test_predictions.npz", **predictions, truth=yx[test],
                        targets=xx, test_indices=test, gp_mean=te.gp_mean.cpu().numpy(),
                        branch_inputs=bx[test], parameter=original_test_parameters,
                        parameter_dof_coordinates=test_parameter_coords, std=np.sqrt(predictions["variance"]))
    for i in range(min(args.n_export, len(test))):
        pred = predict_ri_field(model, ck, gp, gp_ck, original_test_parameters[i], bx[test[i]],
                               coordinates=xx, n_samples=args.mc_test, seed=args.seed + 5,
                               full_covariance=True, parameter_dof_coordinates=test_parameter_coords)
        arrays = {k: v.cpu().numpy() for k, v in pred.items()}
        folder = output / f"test_field_{i+1:03d}"
        folder.mkdir(exist_ok=True)
        np.savez_compressed(folder / "field.npz", **arrays, truth=yx[test[i]], targets=xx,
                            parameter=original_test_parameters[i], parameter_dof_coordinates=test_parameter_coords,
                            branch_input=bx[test[i]], test_index=test[i])
        if args.export_paraview:
            try:
                export_paraview(folder, xx, dict(u_true=yx[test[i]], u_mean=arrays["mean"],
                    u_base_mean=arrays["base_mean"], gp_mean=arrays["gp_mean"], u_std=arrays["std"],
                    u_epistemic_std=np.sqrt(arrays["epistemic_variance"]), gp_std=np.sqrt(arrays["gp_variance"])))
            except ImportError:
                LOGGER.warning("dolfin unavailable; skipping ParaView exports.")
                args.export_paraview = False
    LOGGER.info("Selected epoch %d | test relative L2 %.6e | RMSE %.6e | coverage %.3f",
                best_epoch, metrics["relative_l2"], metrics["rmse"], metrics["coverage_95_moment_matched"])
    LOGGER.info("Saved final RI-VB-DeepONet to %s", save_path)
    return save_path


if __name__ == "__main__":
    main()
