"""
Train a latent subspace neural operator with LRSFN and Laplace curvature.
The input encoder is active subspace, and the output decoder is a POD basis.
Training minimizes the mean relative squared coefficient error, optionally with a quadratic weight penalty.
The final Gaussian approximation uses stabilized low-rank Hessian curvature.
"""

import os
import time
import pickle
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.utils.data
import csv
import json
import matplotlib
matplotlib.use("Agg")  # Support headless compute nodes.
import matplotlib.pyplot as plt

try:
    from torch.func import functional_call
except ImportError:
    from torch.nn.utils.stateless import functional_call

DTYPE = torch.float32


# ==========================================
# 1. Feedforward Network Architecture
# ==========================================
class FFN(nn.Module):
    """Fully connected map from reduced input to reduced output coefficients."""
    def __init__(self, width, activation=None):
        super().__init__()
        if activation is None:
            activation = nn.GELU()
        layers = []
        for ii in range(len(width) - 1):
            layers.append(nn.Linear(width[ii], width[ii + 1]))
            if ii < len(width) - 2:
                layers.append(activation)
        self.model = nn.Sequential(*layers)

    def forward(self, x):
        return self.model(x)


# ==========================================
# 2. Data processing (parameter m only)
# ==========================================
def data_processing(data_file, partition, output_mean_shift):
    """Center and project contiguous dataset partitions into latent coordinates."""
    parameter_mean = np.asarray(data_file["parameter_mean"])
    dataset, start = [], 0
    for n_samples in partition:
        end = start + n_samples
        xi = np.einsum("jk,ik->ij", data_file["input_encoder"], data_file["parameter"][start:end] - parameter_mean[None, :])
        y_shifted = data_file["observable"][start:end] - output_mean_shift[None, :]
        y = np.einsum("jk,ik->ij", data_file["output_encoder"], y_shifted)
        dataset.append(torch.utils.data.TensorDataset(
            torch.from_numpy(xi).to(dtype=DTYPE), torch.from_numpy(y).to(dtype=DTYPE)))
        start = end
    return tuple(dataset)


def mean_relative_error(y_pred, y):
    """Return the mean of squared samplewise relative Euclidean errors."""
    dim = tuple(range(1, y.dim()))
    num = torch.norm(y_pred - y, dim=dim) ** 2
    den = torch.norm(y, dim=dim) ** 2 + 1e-12
    return torch.mean(num / den)


# ==========================================
# 3. Flat parameter utilities
# ==========================================
def get_param_layout(model):
    layout, total = [], 0
    for name, p in model.named_parameters():
        n = p.numel()
        layout.append((name, tuple(p.shape), total, total + n))
        total += n
    return layout, total



def flat_to_parameter_dict(w_flat, layout):
    return {name: w_flat[start:end].reshape(shape)
            for name, shape, start, end in layout}



def copy_flat_to_model(w_flat, model, layout):
    with torch.no_grad():
        for name, shape, start, end in layout:
            dict(model.named_parameters())[name].copy_(w_flat[start:end].reshape(shape))


def functional_forward(model, w_flat, layout, x):
    params = flat_to_parameter_dict(w_flat, layout)
    return functional_call(model, params, (x,))


def full_loss(w_flat, model, layout, x, y, prior_precision=0.0, prior_center=None,
              chunk_size=0):
    """Mean per-sample relative squared error plus optional Gaussian prior penalty."""
    n = x.shape[0]
    if chunk_size is None or chunk_size <= 0 or chunk_size >= n:
        pred = functional_forward(model, w_flat, layout, x)
        data_loss = mean_relative_error(pred, y)
    else:
        # Weighted chunk accumulation preserves the full-data sample mean.
        data_loss = w_flat.new_zeros(())
        for start in range(0, n, chunk_size):
            end = min(start + chunk_size, n)
            pred = functional_forward(model, w_flat, layout, x[start:end])
            data_loss = data_loss + mean_relative_error(pred, y[start:end]) * ((end-start)/n)
    if prior_precision > 0.0:
        if prior_center is None:
            prior_center = torch.zeros_like(w_flat)
        data_loss = data_loss + 0.5 * prior_precision * torch.sum((w_flat-prior_center)**2)
    return data_loss


def grad_flat(w_flat, model, layout, x, y, prior_precision, prior_center, chunk_size):
    w = w_flat.detach().clone().requires_grad_(True)
    loss = full_loss(w, model, layout, x, y, prior_precision, prior_center, chunk_size)
    grad = torch.autograd.grad(loss, w)[0]
    return loss.detach(), grad.detach()


# ==========================================
# 4. Hessian-vector products and LRSFN
# ==========================================
def hvp_exact(w_flat, vector, model, layout, x, y, prior_precision, prior_center,
              chunk_size):
    """Exact Hessian-vector product of the full objective """
    w = w_flat.detach().clone().requires_grad_(True)
    loss = full_loss(w, model, layout, x, y, prior_precision, prior_center, chunk_size)
    g = torch.autograd.grad(loss, w, create_graph=True)[0]
    hv = torch.autograd.grad(torch.dot(g, vector), w, retain_graph=False)[0]
    return hv.detach()


def randomized_hessian_subspace(w_flat, model, layout, x, y, rank, power_iter,
                               prior_precision, prior_center, chunk_size, seed=1234):
    """Randomized range finding for dominant-magnitude Hessian directions."""
    n_params = w_flat.numel()
    rank = min(max(1, rank), n_params)
    gen = torch.Generator(device=w_flat.device)
    gen.manual_seed(seed)
    Omega = torch.randn(n_params, rank, generator=gen, device=w_flat.device, dtype=w_flat.dtype)
    Q, _ = torch.linalg.qr(Omega, mode="reduced")

    # Subspace iteration using H-vector products. Captures large-magnitude curvature.
    for _ in range(max(0, power_iter)):
        HQ = torch.stack([
            hvp_exact(w_flat, Q[:, j], model, layout, x, y,
                     prior_precision, prior_center, chunk_size)
            for j in range(Q.shape[1])
        ], dim=1)
        Q, _ = torch.linalg.qr(HQ, mode="reduced")

    HQ = torch.stack([
        hvp_exact(w_flat, Q[:, j], model, layout, x, y,
                 prior_precision, prior_center, chunk_size)
        for j in range(Q.shape[1])
    ], dim=1)
    B = Q.T @ HQ
    B = 0.5 * (B + B.T)
    evals, evecs = torch.linalg.eigh(B)
    V = Q @ evecs
    order = torch.argsort(torch.abs(evals), descending=True)
    evals, V = evals[order], V[:, order]
    return evals.detach(), V.detach()



def lrsfn_update(w, grad, eigvals, eigvecs, lr, damping, trust_radius):
    """Low-rank saddle-free Newton update """
    # SFN uses curvature magnitudes in the retained subspace.
    proj = eigvecs.T @ grad
    coeff = proj / (torch.abs(eigvals) + damping)
    lowrank_step = eigvecs @ coeff
    # Complement is handled by an unpreconditioned first-order step.
    complement_grad = grad - eigvecs @ proj
    step = -lr * (lowrank_step + complement_grad)
    norm = torch.linalg.norm(step)
    if trust_radius > 0 and norm > trust_radius:
        step = step * (trust_radius / (norm + 1e-12))
    return step


# ==========================================
# 5. Evaluation utilities
# ==========================================
def evaluate_loss(model, loader, device):
    model.eval()
    total, n = 0.0, 0
    with torch.no_grad():
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            loss = mean_relative_error(model(xb), yb)
            total += loss.item() * xb.shape[0]
            n += xb.shape[0]
    return total / max(n, 1)


# ==========================================
# 6. Main
# ==========================================
def save_convergence(history, best_epoch, output_path):
    """Save loss and optimizer diagnostics."""
    columns = ["epoch", "train_relative_mse", "validation_relative_mse",
               "gradient_norm", "step_norm", "train_objective"]
    with open(os.path.join(output_path, "training_history.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(columns)
        writer.writerows(history)
    h = np.asarray(history, dtype=float)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.semilogy(h[:, 0], np.maximum(h[:, 1], 1e-30), label="Training")
    ax.semilogy(h[:, 0], np.maximum(h[:, 2], 1e-30), label="Validation")
    ax.axvline(best_epoch, linestyle="--", label="Best validation epoch")
    ax.set(xlabel="Epoch", ylabel="Mean relative squared error")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(output_path, f"training_convergence.{ext}"), dpi=300)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.semilogy(h[:, 0], np.maximum(h[:, 3], 1e-30), label="Gradient norm (before update)")
    ax.semilogy(h[:, 0], np.maximum(h[:, 4], 1e-30), label="Step norm")
    ax.set(xlabel="Epoch", ylabel="Euclidean norm")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(output_path, "optimizer_convergence.png"), dpi=300)
    plt.close(fig)


def main():
    """Parse configuration, train, evaluate, and export the surrogate."""
    parser = argparse.ArgumentParser(description="Train FFN with low-rank saddle-free Newton and compute Laplace curvature")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--data_file", default="./data/data.pkl")
    parser.add_argument("--output_path", default="./training_result/")
    parser.add_argument("--total_epochs", type=int, default=300)
    parser.add_argument("--lr", type=float, default=0.05, help="LRSFN step multiplier")
    parser.add_argument("--damping", type=float, default=1e-2, help="Curvature damping for LRSFN")
    parser.add_argument("--prior_precision", type=float, default=0.0, help="Gaussian prior precision in objective; 0 disables prior penalty")
    parser.add_argument("--batch_size", type=int, default=128, help="Full-loss chunk size for memory control")
    parser.add_argument("--n_train", type=int, default=1024)
    parser.add_argument("--n_validation", type=int, default=128)
    parser.add_argument("--n_test", type=int, default=128)
    parser.add_argument("--width", type=int, default=50)
    parser.add_argument("--depth", type=int, default=10)
    parser.add_argument("--lrsfn_rank", type=int, default=30, help="Retained Hessian subspace dimension")
    parser.add_argument("--power_iter", type=int, default=1, help="Randomized Hessian subspace iterations")
    parser.add_argument("--hessian_update_every", type=int, default=5, help="Refresh LRSFN curvature every N epochs")
    parser.add_argument("--hessian_rank", type=int, default=30, help="Rank used for final Laplace Hessian approximation")
    parser.add_argument("--hessian_power_iter", type=int, default=3)
    parser.add_argument("--posterior_floor", type=float, default=1e-4, help="Minimum retained positive curvature for Laplace covariance")
    parser.add_argument("--background_precision", type=float, default=1.0, help="Precision in omitted Hessian subspace")
    parser.add_argument("--trust_radius", type=float, default=0.1, help="Maximum LRSFN parameter step norm; 0 disables")
    parser.add_argument("--verbose", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0, help="Random seed")
    parser.add_argument("--skip_paraview", action="store_true", help="Disable FEniCS field export")
    args = parser.parse_args()
    for key in ("total_epochs", "batch_size", "n_train", "n_validation", "n_test",
                "width", "lrsfn_rank", "hessian_rank", "hessian_update_every"):
        if getattr(args, key) <= 0:
            parser.error(f"--{key} must be positive")
    if args.depth < 0 or args.power_iter < 0 or args.hessian_power_iter < 0:
        parser.error("Depth and power iteration counts must be nonnegative")
    if min(args.lr, args.damping, args.posterior_floor, args.background_precision) <= 0:
        parser.error("Learning rate, damping, posterior floor and background precision must be positive")
    if args.prior_precision < 0 or args.trust_radius < 0:
        parser.error("Prior precision and trust radius must be nonnegative")


    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available")
    device = torch.device(args.device)
    os.makedirs(args.output_path, exist_ok=True)


    with open(args.data_file, "rb") as f:
        data_file = pickle.load(f)
    # The saved reduction bases must use the same coordinate conventions as training.
    for key in ("parameter", "observable", "parameter_mean", "input_encoder",
                "output_encoder", "output_decoder", "n_input_bases", "n_output_bases"):
        if key not in data_file:
            raise KeyError(f"Missing dataset entry: {key}")
    m = np.asarray(data_file["parameter"])
    u = np.asarray(data_file["observable"])
    if m.ndim != 2 or u.ndim != 2 or len(m) != len(u):
        raise ValueError("Parameter and observable snapshots must be aligned matrices")
    if np.shape(data_file["parameter_mean"]) != (m.shape[1],):
        raise ValueError("Invalid parameter mean shape")
    for key, shape in (("input_encoder", (int(data_file["n_input_bases"]), m.shape[1])),
                       ("output_encoder", (int(data_file["n_output_bases"]), u.shape[1]))):
        if np.shape(data_file[key]) != shape:
            raise ValueError(f"Invalid {key} shape; expected {shape}")
    if not np.isfinite(m).all() or not np.isfinite(u).all():
        raise ValueError("Dataset contains nonfinite snapshots")
    print("Input reduction:", data_file.get("input_reduction_method", "unspecified"))
    with open(os.path.join(args.output_path, "training_config.json"), "w") as f:
        json.dump(vars(args), f, indent=2)
    total_needed = args.n_train + args.n_validation + args.n_test
    n_avail = data_file["parameter"].shape[0]
    if total_needed > n_avail:
        raise ValueError(f"Requested {total_needed} samples, but only {n_avail} are available.")


    input_dim = int(data_file["n_input_bases"])
    output_dim = int(data_file["n_output_bases"])
    width = [input_dim] + [args.width] * args.depth + [output_dim]
    print(f"Initializing FFN with architecture: {width}")
    model = FFN(width=width).to(device)
    output_mean_shift = np.mean(data_file["observable"][:args.n_train], axis=0)
    train_ds, val_ds, test_ds = data_processing(data_file,
        [args.n_train, args.n_validation, args.n_test], output_mean_shift)
    val_loader = torch.utils.data.DataLoader(val_ds, batch_size=min(256,args.n_validation), shuffle=False)
    test_loader = torch.utils.data.DataLoader(test_ds, batch_size=min(256,args.n_test), shuffle=False)
    # Use the underlying dataset tensors directly to guarantee input/target alignment.
    # Iterating a shuffled loader twice would produce different sample orders.
    x_train, y_train = train_ds.tensors
    x_train, y_train = x_train.to(device), y_train.to(device)

    layout, n_params = get_param_layout(model)
    w = torch.cat([p.detach().reshape(-1) for p in model.parameters()]).to(device).clone()
    prior_center = torch.zeros_like(w)  # zero-mean Gaussian prior; configurable precision
    print(f"Trainable parameter count: {n_params:,}")
    print("Starting LRSFN training...")
    start_time = time.time()
    history = []
    best_val = np.inf
    best_w = w.clone()
    best_epoch = -1
    cached_eigvals, cached_eigvecs = None, None

    for epoch in range(args.total_epochs):
        loss, grad = grad_flat(w, model, layout, x_train, y_train,
                              args.prior_precision, prior_center, args.batch_size)
        if cached_eigvals is None or epoch % max(1, args.hessian_update_every) == 0:
            cached_eigvals, cached_eigvecs = randomized_hessian_subspace(
                w, model, layout, x_train, y_train, args.lrsfn_rank, args.power_iter,
                args.prior_precision, prior_center, args.batch_size, seed=args.seed+epoch+11)
        step = lrsfn_update(w, grad, cached_eigvals, cached_eigvecs,
                            args.lr, args.damping, args.trust_radius)
        w = (w + step).detach()
        copy_flat_to_model(w, model, layout)
        val_loss = evaluate_loss(model, val_loader, device)
        # Record both losses at the same (updated) weights. The gradient and
        # step norms describe the update that produced these weights.
        with torch.no_grad():
            train_loss = full_loss(w, model, layout, x_train, y_train,
                                   0.0, None, args.batch_size).item()
            train_objective = train_loss + 0.5 * args.prior_precision * torch.sum(w**2).item()
        if not np.isfinite([train_loss, val_loss, train_objective]).all():
            raise FloatingPointError(f"Nonfinite loss at epoch {epoch + 1}")
        history.append((epoch+1, train_loss, val_loss, float(torch.linalg.norm(grad).item()), float(torch.linalg.norm(step).item()), train_objective))
        if val_loss < best_val:
            best_val, best_w, best_epoch = val_loss, w.clone(), epoch+1
        if args.verbose and ((epoch+1) % max(1,args.total_epochs//10)==0 or epoch==0):
            print(f"Epoch [{epoch+1}/{args.total_epochs}] | Train Rel. MSE: {train_loss:.6e} | Val Rel. MSE: {val_loss:.6e} | ||g||: {torch.linalg.norm(grad).item():.3e} | ||step||: {torch.linalg.norm(step).item():.3e}")

    save_convergence(history, best_epoch, args.output_path)
    w = best_w
    copy_flat_to_model(w, model, layout)
    print(f"Training finished in {time.time()-start_time:.2f}s. Best validation epoch: {best_epoch}")

    # ==========================================
    # 7. Final low-rank Hessian at selected MAP weights
    # ==========================================
    print("Computing low-rank Hessian approximation at selected MAP weights...")
    final_evals, final_evecs = randomized_hessian_subspace(
        w, model, layout, x_train, y_train, args.hessian_rank,
        args.hessian_power_iter, args.prior_precision, prior_center,
        args.batch_size, seed=args.seed+777)
    # Laplace precision uses positive curvature. Negative/near-zero eigenvalues
    # are stabilized; the raw eigenvalues are retained for diagnostics.
    positive_curvature = torch.clamp(final_evals, min=args.posterior_floor)
    laplace_evals = positive_curvature
    print(f"Retained Hessian eigenvalue range (raw): [{final_evals.min().item():.3e}, {final_evals.max().item():.3e}]")
    print(f"Laplace retained curvature range: [{laplace_evals.min().item():.3e}, {laplace_evals.max().item():.3e}]")

    # Posterior covariance is represented in low rank plus isotropic complement.
    # Sigma = V diag(1/lambda) V^T + (1/background_precision)(I - VV^T).
    # Store the factors; do not construct the dense N_params x N_params covariance.
    posterior_variances = 1.0 / laplace_evals
    test_loader_list = list(test_loader)
    x_test_all = torch.cat([xb for xb, _ in test_loader_list], dim=0).to(device)
    y_test_all = torch.cat([yb for _, yb in test_loader_list], dim=0).cpu().numpy()
    model.eval()
    with torch.no_grad():
        pred_coeffs = model(x_test_all).cpu().numpy()
    coeff_rel_l2 = np.linalg.norm(pred_coeffs-y_test_all,axis=1)/(np.linalg.norm(y_test_all,axis=1)+1e-12)
    print(f"\nTest reduced-space mean Rel. L2: {np.mean(coeff_rel_l2):.6e} (median {np.median(coeff_rel_l2):.6e})")

    # Save MAP, curvature, and low-rank Laplace representation.
    save_path = os.path.join(args.output_path, "surrogate_lrsfn_laplace.pt")
    torch.save({
        "state_dict": {k:v.detach().cpu() for k,v in model.state_dict().items()},
        "width": width,
        "output_mean_shift": output_mean_shift,
        "parameter_mean": np.asarray(data_file["parameter_mean"]),
        "input_encoder": np.asarray(data_file["input_encoder"]),
        "output_decoder": np.asarray(data_file["output_decoder"]),
        "input_reduction_method": data_file.get("input_reduction_method", "unspecified"),
        "training_config": vars(args),
        "history_columns": ["epoch", "train_relative_mse", "validation_relative_mse",
                            "gradient_norm", "step_norm", "train_objective"],
        "map_flat": w.detach().cpu(),
        "parameter_layout": layout,
        "hessian_eigenvalues_raw": final_evals.detach().cpu(),
        "hessian_eigenvectors": final_evecs.detach().cpu(),
        "laplace_curvature_eigenvalues": laplace_evals.detach().cpu(),
        "laplace_covariance_eigenvalues": posterior_variances.detach().cpu(),
        "background_precision": args.background_precision,
        "prior_precision": args.prior_precision,
        "best_validation_loss": best_val,
        "best_epoch": best_epoch,
        "history": history,
        "laplace_approximation": "low-rank positive-curvature approximation plus isotropic complement",
    }, save_path)
    print(f"Saved MAP and low-rank Laplace representation: {save_path}")

    # ==========================================
    # 8. Full-space reconstruction and ParaView export
    # ==========================================
    output_decoder = np.asarray(data_file["output_decoder"])
    if output_decoder.shape[0] != pred_coeffs.shape[-1] and output_decoder.shape[1] == pred_coeffs.shape[-1]:
        output_decoder = output_decoder.T
    obs_pred = np.einsum("ni,ij->nj", pred_coeffs, output_decoder) + output_mean_shift[None,:]
    obs_true = data_file["observable"][args.n_train+args.n_validation:args.n_train+args.n_validation+args.n_test]
    obs_rel_l2_all = np.linalg.norm(obs_pred-obs_true,axis=1)/(np.linalg.norm(obs_true,axis=1)+1e-12)
    print(f"Test full-observable mean Rel. L2: {np.mean(obs_rel_l2_all):.6e} (median {np.median(obs_rel_l2_all):.6e})")

    np.savez_compressed(os.path.join(args.output_path, "test_predictions.npz"),
                        observable_true=obs_true, observable_pred=obs_pred,
                        relative_l2=obs_rel_l2_all, coefficient_relative_l2=coeff_rel_l2)
    if args.skip_paraview:
        return
    try:
        import dolfin as dl
    except ImportError:
        print("ParaView export skipped: dolfin is not installed; NumPy predictions are saved.")
        return
    dl.set_log_level(dl.LogLevel.ERROR)
    n_export = min(5,args.n_test)
    print(f"\n--- Exporting first {n_export} true/predicted fields ---")
    ntargets = int(np.sqrt(obs_pred.shape[1]))
    if ntargets*ntargets != obs_pred.shape[1]:
        raise ValueError("Observable dimension is not a square grid; cannot use the original RectangleMesh export.")
    mesh_obs = dl.RectangleMesh(dl.Point(0.,0.),dl.Point(1.,1.),ntargets-1,ntargets-1)
    Vh_obs = dl.FunctionSpace(mesh_obs,"Lagrange",1)
    dof_coords = Vh_obs.tabulate_dof_coordinates()
    x_targets, y_targets = np.linspace(0.,1.,ntargets), np.linspace(0.,1.,ntargets)
    targets = np.asarray(data_file.get("targets", [(x, y) for x in x_targets for y in y_targets]))
    if targets.shape != (obs_pred.shape[1], 2):
        raise ValueError("Invalid observation coordinates")
    distances = np.linalg.norm(dof_coords[:, None, :] - targets[None, :, :], axis=2)
    indices = np.argmin(distances, axis=1)
    if np.max(distances[np.arange(len(indices)), indices]) > 1e-8 or len(np.unique(indices)) != len(targets):
        raise ValueError("Observation coordinates do not match the export mesh")

    def map_grid_to_dofs(flat_obs_vector):
        return flat_obs_vector[indices]
    for i in range(n_export):
        rel_err=obs_rel_l2_all[i]; rmse=np.sqrt(np.mean((obs_pred[i]-obs_true[i])**2))
        print(f"Sample {i+1} | Rel. L2: {rel_err:.6e} | RMSE: {rmse:.6e}")
        u_true=dl.Function(Vh_obs,name="TrueState"); u_pred=dl.Function(Vh_obs,name="PredictedState")
        u_true.vector().set_local(map_grid_to_dofs(obs_true[i])); u_true.vector().apply("insert")
        u_pred.vector().set_local(map_grid_to_dofs(obs_pred[i])); u_pred.vector().apply("insert")
        dl.File(os.path.join(args.output_path,f"sample_{i+1}_true.pvd")) << u_true
        dl.File(os.path.join(args.output_path,f"sample_{i+1}_pred.pvd")) << u_pred
    print(f"ParaView files saved to: {args.output_path}")


if __name__ == "__main__":
    main()
