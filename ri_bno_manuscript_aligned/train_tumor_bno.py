"""Train a single-output reduced neural operator using LRSFN and optional Laplace.

Input NPZ: inputs (N,2,n_dof), outputs (N,3,n_dof), in CG1 DOF order.
Channels: D,G and u_T,u_T_minus_1,n_T.
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.func import functional_call

LOGGER = logging.getLogger(__name__)
TARGETS = ("u_T", "u_T_minus_1", "n_T")


class FFN(nn.Module):
    """GELU feedforward network in the reduced parameter/solution spaces."""

    def __init__(self, width):
        super().__init__()
        layers = []
        for i, (n_in, n_out) in enumerate(zip(width[:-1], width[1:])):
            layers.append(nn.Linear(n_in, n_out))
            if i < len(width) - 2:
                layers.append(nn.GELU())
        self.model = nn.Sequential(*layers)

    def forward(self, x):
        return self.model(x)


class ResidualNetwork(nn.Module):
    """One input projection, residual hidden layers, and one output projection.

    Depth counts hidden affine layers; the paper does not specify block wiring.
    """
    def __init__(self, width):
        super().__init__()
        self.input = nn.Linear(width[0],width[1])
        self.blocks = nn.ModuleList(nn.Linear(a,b) for a,b in zip(width[1:-2],width[2:-1]))
        self.output = nn.Linear(width[-2],width[-1])
    def forward(self,x):
        x=torch.nn.functional.gelu(self.input(x))
        for layer in self.blocks: x=x+torch.nn.functional.gelu(layer(x))
        return self.output(x)


def fit_pod(snapshots, rank, energy=0.999):
    """Centered Euclidean POD; retain energy threshold subject to rank cap.

    Uses a thin SVD, not a full spatial covariance matrix. Fit on train only.
    Returns mean, row-oriented encoder, row-oriented decoder, retained energy.
    """
    mean = snapshots.mean(axis=0)
    _, s, vh = np.linalg.svd(snapshots - mean, full_matrices=False)
    eig = s**2
    if eig.sum() == 0:
        raise ValueError("Cannot fit POD to constant snapshots.")
    numerical_rank = int(np.sum(s > np.finfo(s.dtype).eps * max(snapshots.shape) * s[0]))
    required = int(np.searchsorted(np.cumsum(eig) / eig.sum(), energy) + 1)
    r = min(rank, required, numerical_rank)
    if r < 1:
        raise ValueError("POD rank must be positive.")
    basis = vh[:r].copy()
    return mean, basis, basis.copy(), float(eig[:r].sum() / eig.sum())


def load_dataset(path, target, log_inputs=False):
    """Load physical fields and select exactly one output channel."""
    with np.load(path, allow_pickle=False) as data:
        m = np.asarray(data["inputs"], dtype=np.float64)
        u = np.asarray(data["outputs"], dtype=np.float64)
        if m.ndim != 3 or m.shape[1] != 2:
            raise ValueError("inputs must have shape (N,2,n_dof).")
        if u.shape != (m.shape[0], 3, m.shape[2]):
            raise ValueError("outputs must have shape (N,3,n_dof).")
        for key, expected in (("input_names", ("D", "G")), ("output_names", TARGETS)):
            if key in data and tuple(data[key].astype(str)) != expected:
                raise ValueError(f"Unexpected {key}; expected {expected}.")
        meta = {key: data[key] for key in (
            "coordinates", "dof_coordinates", "mesh_coordinates", "mesh_cells",
            "vertex_to_dof", "dt", "num_steps", "formulation", "state_degree", "K", "H", "M", "R", "nutrient_boundary", "u_0", "n_0", "pixel_spacing") if key in data}
    if not np.isfinite(m).all() or not np.isfinite(u).all():
        raise ValueError("Dataset contains NaN or infinity.")
    if log_inputs:
        if np.any(m <= 0):
            raise ValueError("Log-input transformation requires positive physical D and G.")
        m = np.log(m)
    return m.reshape(m.shape[0], -1), u[:, TARGETS.index(target), :].copy(), meta


def get_param_layout(model):
    layout, start = [], 0
    for name, p in model.named_parameters():
        end = start + p.numel()
        layout.append((name, tuple(p.shape), start, end))
        start = end
    return layout


def flat_to_parameter_dict(w, layout):
    return {name: w[a:b].reshape(shape) for name, shape, a, b in layout}


def functional_forward(model, w, layout, x):
    return functional_call(model, flat_to_parameter_dict(w, layout), (x,))


def copy_flat_to_model(w, model, layout):
    with torch.no_grad():
        for name, p in model.named_parameters():
            p.copy_(flat_to_parameter_dict(w, layout)[name])


def relative_loss(pred, y, floor):
    """Mean relative squared coefficient error, as in the original trainer."""
    return ((pred - y).square().sum(-1) / y.square().sum(-1).clamp_min(floor)).mean()


class Objective:
    """Full-data objective with chunkwise gradients and exact Hessian products.

    Chunking is memory control only; every update uses all training samples.
    The prior term is added once, not once per chunk.
    """

    def __init__(self, model, layout, x, y, prior_precision, chunk_size, floor):
        self.model, self.layout, self.x, self.y = model, layout, x, y
        self.prior_precision = prior_precision
        self.chunk_size = chunk_size
        self.floor = floor

    def chunks(self):
        n = len(self.x)
        for a in range(0, n, self.chunk_size):
            b = min(a + self.chunk_size, n)
            yield self.x[a:b], self.y[a:b], (b-a)/n

    def chunk_loss(self, w, x, y, weight):
        return weight * relative_loss(functional_forward(self.model, w, self.layout, x), y, self.floor)

    @torch.no_grad()
    def value(self, w):
        loss = sum(self.chunk_loss(w, x, y, a) for x, y, a in self.chunks())
        return loss + 0.5 * self.prior_precision * w.square().sum()

    def value_grad(self, w):
        w = w.detach().requires_grad_(True)
        loss = w.new_zeros(())
        grad = torch.zeros_like(w)
        for x, y, a in self.chunks():
            local = self.chunk_loss(w, x, y, a)
            grad += torch.autograd.grad(local, w)[0].detach()
            loss += local.detach()
        return (loss + 0.5*self.prior_precision*w.detach().square().sum(),
                grad + self.prior_precision*w.detach())

    def hvp(self, w, v):
        """Exact Hessian-vector product; no dense weight Hessian is formed."""
        w = w.detach().requires_grad_(True)
        result = torch.zeros_like(w)
        for x, y, a in self.chunks():
            local = self.chunk_loss(w, x, y, a)
            g = torch.autograd.grad(local, w, create_graph=True)[0]
            result += torch.autograd.grad(g @ v, w)[0].detach()
        return result + self.prior_precision*v


def randomized_hessian_subspace(obj, w, rank, power_iter, oversampling, seed):
    """Signed Ritz eigenpairs of dominant-magnitude exact Hessian curvature."""
    rank = min(rank, w.numel())
    k = min(rank + oversampling, w.numel())
    gen = torch.Generator(device=w.device).manual_seed(seed)
    q = torch.linalg.qr(torch.randn(w.numel(), k, device=w.device,
                                   dtype=w.dtype, generator=gen), mode="reduced").Q

    def apply_h(q):
        return torch.stack([obj.hvp(w, v) for v in q.T], dim=1)

    # At least one range-finding pass; optional additional power iterations.
    for _ in range(1 + power_iter):
        q = torch.linalg.qr(apply_h(q), mode="reduced").Q
    b = q.T @ apply_h(q)
    eig, z = torch.linalg.eigh(0.5*(b+b.T))
    order = torch.argsort(eig.abs(), descending=True)[:rank]
    return eig[order].detach(), (q @ z[:, order]).detach()


def lrsfn_direction(grad, eig, vectors, damping, complement_precision):
    """Saddle-free retained curvature plus positive isotropic complement."""
    proj = vectors.T @ grad
    return -(vectors @ (proj/(eig.abs()+damping))
             + (grad-vectors @ proj)/complement_precision)


@torch.no_grad()
def validation_loss(model, w, layout, x, y, floor):
    return float(relative_loss(functional_forward(model, w, layout, x), y, floor))


def train_lrsfn(model, x_train, y_train, x_val, y_val, args):
    """Train from random initialization using LRSFN and Armijo backtracking."""
    layout = get_param_layout(model)
    w = torch.cat([p.detach().flatten() for p in model.parameters()]).clone()
    obj = Objective(model, layout, x_train, y_train, args.prior_precision,
                    args.chunk_size, args.loss_floor)
    best_w = w.clone()
    best_val = validation_loss(model, w, layout, x_val, y_val, args.loss_floor)
    best_epoch = 0
    history = []
    eig = vec = None
    for epoch in range(1, args.epochs+1):
        loss, grad = obj.value_grad(w)
        norm = float(grad.norm())
        if not torch.isfinite(loss) or not torch.isfinite(grad).all():
            raise FloatingPointError("Nonfinite objective or gradient.")
        if norm <= args.grad_tol:
            LOGGER.info("Gradient tolerance reached at iteration %d.", epoch)
            break
        if eig is None or (epoch-1) % args.hessian_update_every == 0:
            eig, vec = randomized_hessian_subspace(
                obj, w, args.lrsfn_rank, args.power_iter, args.oversampling,
                args.seed+epoch)
        direction = lrsfn_direction(grad, eig, vec, args.damping, args.complement_precision)
        step = args.lr * direction
        if args.trust_radius > 0:
            step = step * min(1.0, args.trust_radius/max(float(step.norm()), 1e-30))
        accepted = False
        for _ in range(args.max_backtracks+1):
            candidate = (w+step).detach()
            candidate_loss = obj.value(candidate)
            if torch.isfinite(candidate_loss) and candidate_loss <= loss + 1e-4*(grad @ step):
                w = candidate
                accepted = True
                break
            step *= 0.5
        if not accepted:
            LOGGER.warning("Line search failed at iteration %d; retaining best checkpoint.", epoch)
            break
        val = validation_loss(model, w, layout, x_val, y_val, args.loss_floor)
        history.append(dict(epoch=epoch, train_objective=float(candidate_loss),
                            validation_loss=val, gradient_norm=norm, step_norm=float(step.norm())))
        if val < best_val:
            best_w, best_val, best_epoch = w.clone(), val, epoch
        if epoch == 1 or epoch % args.log_every == 0:
            LOGGER.info("Epoch %4d | loss %.5e | val %.5e | grad %.3e | step %.3e",
                        epoch, candidate_loss, val, norm, step.norm())
    copy_flat_to_model(best_w, model, layout)
    return best_w, layout, obj, history, best_epoch, best_val


class TumorSurrogate(nn.Module):
    """Differentiable map from physical (...,2,n_dof) fields to (...,n_dof)."""

    def __init__(self, checkpoint):
        super().__init__()
        self.network = (ResidualNetwork if checkpoint.get("architecture")=="resnet" else FFN)(checkpoint["width"])
        self.network.to(dtype=checkpoint["input_encoder"].dtype)
        self.network.load_state_dict(checkpoint["state_dict"])
        for name in ("input_mean", "input_encoder", "output_mean_shift", "output_decoder"):
            self.register_buffer(name, checkpoint[name])
        self.log_inputs = checkpoint["log_inputs"]
        self.n_dof = checkpoint["n_dof"]
        self.target = checkpoint["target"]

    def forward(self, m):
        if m.shape[-2:] != (2, self.n_dof):
            raise ValueError(f"Expected (...,2,{self.n_dof}).")
        m = m.to(self.input_encoder)
        if self.log_inputs:
            m = torch.log(m)  # caller must supply strictly positive physical fields
        flat = m.flatten(-2)
        xi = (flat-self.input_mean) @ self.input_encoder.T
        return self.network(xi) @ self.output_decoder + self.output_mean_shift


def load_surrogate(path, device="cpu"):
    """Load self-contained model; autograd through inputs remains available."""
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    return TumorSurrogate(checkpoint).to(device).eval()


def export_vtu(path, points, cells, vertex_to_dof, true, pred):
    """Write a serial CG1 triangle mesh with true/predicted/error point data."""
    import xml.etree.ElementTree as ET
    root = ET.Element("VTKFile", type="UnstructuredGrid", version="0.1", byte_order="LittleEndian")
    grid = ET.SubElement(root, "UnstructuredGrid")
    piece = ET.SubElement(grid, "Piece", NumberOfPoints=str(len(points)), NumberOfCells=str(len(cells)))
    def array(parent, name, values, dtype="Float64", components=1):
        node = ET.SubElement(parent, "DataArray", type=dtype, Name=name,
                             NumberOfComponents=str(components), format="ascii")
        node.text = " ".join(map(str, np.asarray(values).ravel()))
    pd = ET.SubElement(piece, "PointData")
    for name, field in (("true", true), ("prediction", pred), ("error", pred-true)):
        array(pd, name, field[vertex_to_dof])
    p = ET.SubElement(piece, "Points")
    if points.shape[1] == 2:
        points = np.column_stack((points, np.zeros(len(points))))
    array(p, "Points", points, components=3)
    c = ET.SubElement(piece, "Cells")
    array(c, "connectivity", cells, "Int64")
    array(c, "offsets", 3*np.arange(1,len(cells)+1), "Int64")
    array(c, "types", np.full(len(cells),5), "UInt8")
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)


def run(args):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)
    dtype = torch.float64 if args.dtype == "float64" else torch.float32
    def tensor(a):
        return torch.as_tensor(a, dtype=dtype, device=device)
    m, u, meta = load_dataset(args.data_file, args.target, args.log_inputs)
    n = args.n_train + args.n_validation + args.n_test
    if n > len(m):
        raise ValueError(f"Requested {n} samples, found {len(m)}.")
    idx = np.random.default_rng(args.seed).permutation(len(m))[:n] if args.shuffle_split else np.arange(n)
    tr, va, te = np.split(idx, [args.n_train, args.n_train+args.n_validation])
    # Fit bases on training data only (or use externally constructed AS basis).
    if args.input_basis:
        with np.load(args.input_basis, allow_pickle=False) as basis:
            coords=meta.get('dof_coordinates',meta.get('coordinates'))
            if 'dof_coordinates' in basis and not np.array_equal(basis['dof_coordinates'],coords): raise ValueError('AS basis DOF ordering mismatch.')
            if 'log_inputs' in basis and bool(basis['log_inputs'])!=args.log_inputs: raise ValueError('AS basis parameterization mismatch.')
            if 'training_indices' in basis and not np.array_equal(np.sort(basis['training_indices']),np.sort(tr)): raise ValueError('AS basis was not built on this training split.')
            enc = np.asarray(basis["input_encoder"], dtype=np.float64)
            mean_m = np.asarray(basis["input_mean"], dtype=np.float64).reshape(-1) if "input_mean" in basis else np.zeros(m.shape[1])
        if enc.ndim != 2 or enc.shape[1] != m.shape[1] or mean_m.shape != (m.shape[1],):
            raise ValueError("External encoder must have shape (r_m,2*n_dof); mean has length 2*n_dof.")
        if not np.isfinite(enc).all() or not np.isfinite(mean_m).all():
            raise ValueError("External input basis contains nonfinite values.")
        input_energy = None
        input_kind = "external"
    else:
        mean_m, enc, _, input_energy = fit_pod(m[tr], args.input_rank, args.input_energy)
        input_kind = "POD (non-manuscript fallback)"
    from bayesian_training import mass_pod, fit_evidence
    mean_u, out_enc, decoder, output_energy = mass_pod(u[tr], args.output_rank, args.output_energy, meta)
    LOGGER.info("Input basis: %s, rank %d, energy %s; output POD rank %d, energy %.6f",
                input_kind, len(enc), input_energy, len(decoder), output_energy)
    x = tensor((m-mean_m) @ enc.T)
    y = tensor((u-mean_u) @ out_enc.T)
    width = [len(enc)] + [args.width]*args.depth + [len(decoder)]
    model = ResidualNetwork(width).to(device=device, dtype=dtype)
    LOGGER.info("Target %s | architecture %s | weights %d", args.target, width,
                sum(p.numel() for p in model.parameters()))
    start = time.perf_counter()
    result=fit_evidence(lambda: ResidualNetwork(width).to(device=device,dtype=dtype),x,tensor(decoder),tensor(u-mean_u),tr,va,args)
    model,w,layout,history=(result[k] for k in ('model','w','layout','history'))
    best_epoch=len(history); best_val=history[-1]['validation_nll'] if history else None
    args.data_std=result['std']; args.background_precision=args.prior_precision
    eig,vec,precision=(result[k] for k in ('eig','V','precision'))
    ckpt = dict(state_dict={k:v.detach().cpu() for k,v in model.state_dict().items()}, width=width,architecture='resnet',
        input_mean=tensor(mean_m).cpu(),input_encoder=tensor(enc).cpu(),output_encoder=tensor(out_enc).cpu(),output_decoder=tensor(decoder).cpu(),
        output_mean_shift=tensor(mean_u).cpu(),target=args.target,n_dof=u.shape[1],input_names=['D','G'],log_inputs=args.log_inputs,input_basis_kind=input_kind,
        map_flat=w.cpu(),parameter_layout=layout,prior_precision=args.prior_precision,background_precision=args.prior_precision,
        data_variance=args.data_std**2, evidence_trials=result['trials'],termination=result['reason'],final_gradient_norm=result['grad'],
        best_epoch=best_epoch,best_validation_loss=best_val,history=history)
    if not args.no_laplace:
        ckpt.update(hessian_eigenvalues_raw=(eig+args.prior_precision).cpu(),likelihood_hessian_eigenvalues=eig.cpu(),hessian_eigenvectors=vec.cpu(),
                    laplace_curvature_eigenvalues=precision.cpu(),laplace_covariance_eigenvalues=precision.reciprocal().cpu())
    with torch.no_grad():
        coeff_pred = model(x[te]).cpu().numpy()
    pred = coeff_pred @ decoder + mean_u
    true = u[te]
    relative = np.linalg.norm(pred-true,axis=1)/np.maximum(np.linalg.norm(true,axis=1),1e-12)
    rmse = np.sqrt(np.mean((pred-true)**2,axis=1))
    projection = ((true-mean_u) @ out_enc.T) @ decoder + mean_u
    pod_error = np.linalg.norm(projection-true,axis=1)/np.maximum(np.linalg.norm(true,axis=1),1e-12)
    out = Path(args.output_dir) / args.target
    out.mkdir(parents=True, exist_ok=True)
    torch.save(ckpt, out / "surrogate_lrsfn_laplace.pt")
    np.savez_compressed(out / "test_predictions.npz", true=true, prediction=pred,
                        relative_l2=relative, rmse=rmse, pod_relative_l2=pod_error,
                        test_indices=te, train_indices=tr, validation_indices=va,
                        target=args.target, **meta)
    metrics = dict(mean_relative_l2=float(relative.mean()), median_relative_l2=float(np.median(relative)),
                   mean_rmse=float(rmse.mean()), mean_pod_relative_l2=float(pod_error.mean()),
                   input_rank=len(enc), output_rank=len(decoder), input_energy=input_energy,
                   output_energy=output_energy, best_epoch=best_epoch, best_validation_loss=best_val)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2)+"\n")
    (out / "config.json").write_text(json.dumps(vars(args), indent=2, default=str)+"\n")
    (out / "history.json").write_text(json.dumps(history, indent=2)+"\n")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        if history:
            fig, ax = plt.subplots()
            ax.plot([r["epoch"] for r in history], [max(r["objective"],1e-30) for r in history], label="Training objective")
            ax.plot([r["epoch"] for r in history], [max(r["validation_nll"],1e-30) for r in history], label="Validation loss")
            ax.set(xlabel="LRSFN iteration", ylabel="Loss")
            ax.legend(); fig.tight_layout(); fig.savefig(out / "loss_history.png", dpi=200); plt.close(fig)
    except ImportError:
        LOGGER.warning("Matplotlib unavailable; skipping loss plot.")
    # Optional ParaView export on the original brain mesh, never a square grid.
    keys = ("mesh_coordinates", "mesh_cells", "vertex_to_dof")
    if all(k in meta for k in keys):
        pts, cells, v2d = (meta[k] for k in keys)
        v2d = v2d.astype(int)
        if (pts.ndim != 2 or pts.shape[1] not in (2,3) or cells.ndim != 2 or cells.shape[1] != 3
                or len(pts) != u.shape[1] or not np.array_equal(np.sort(v2d),np.arange(u.shape[1]))
                or np.any(cells<0) or np.any(cells>=len(pts))):
            raise ValueError("Invalid CG1 triangle mesh metadata for VTU export.")
        coords = meta.get("dof_coordinates", meta.get("coordinates"))
        if coords is not None and not np.allclose(np.asarray(coords)[v2d],pts):
            raise ValueError("Mesh coordinates and vertex_to_dof do not match.")
        for i in range(min(args.n_export,len(te))):
            export_vtu(out / f"sample_{i+1:03d}.vtu",pts,cells,v2d,true[i],pred[i])
    else:
        LOGGER.info("No mesh connectivity/mapping supplied; skipping VTU export.")
    LOGGER.info("Test mean relative L2 %.3f%% | POD floor %.3f%% | RMSE %.5e",
                100*relative.mean(),100*pod_error.mean(),rmse.mean())
    LOGGER.info("Results saved to %s",out)
    return metrics


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-file", type=Path, default=Path("data/tumor_dataset_vbno.npz"))
    p.add_argument("--output-dir", type=Path, default=Path("training_result"))
    p.add_argument("--target", choices=TARGETS, default="u_T")
    p.add_argument("--device", default="cpu")
    p.add_argument("--dtype", choices=("float32","float64"), default="float64")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--shuffle-split", action="store_true", help="Default: contiguous split as in original trainer")
    p.add_argument("--log-inputs", action=argparse.BooleanOptionalAction, default=True, help="Encode log of positive physical D,G")
    p.add_argument("--input-basis", type=Path, help="NPZ with row-oriented input_encoder and optional input_mean (external AS)")
    for name, default in (("n-train",1024),("n-validation",0),("n-test",100),("input-rank",25),
                          ("output-rank",25),("width",50),("depth",15),("epochs",300),
                          ("chunk-size",1000),("lrsfn-rank",30),("power-iter",1),
                          ("oversampling",5),("hessian-update-every",5),("hessian-rank",30),
                          ("hessian-power-iter",3),("max-backtracks",15),("log-every",10),("n-export",5)):
        p.add_argument("--"+name, type=int, default=default)
    for name, default in (("input-energy",0.99),("output-energy",0.99),("lr",0.05),
                          ("damping",1e-2),("trust-radius",0.1),("prior-precision",1/.3**2),
                          ("complement-precision",1/.3**2),("posterior-floor",1e-4),
                          ("background-precision",1/.3**2),("grad-tol",1e-6),("loss-floor",1e-12)):
        p.add_argument("--"+name, type=float, default=default)
    p.add_argument("--data-std",type=float,default=.01)
    p.add_argument("--fixed-data-std",action="store_true")
    p.add_argument("--allow-input-pod",action="store_true",help="Explicit non-paper fallback if AS basis is unavailable")
    p.add_argument("--no-laplace", action="store_true")
    args = p.parse_args(argv)
    if args.target != "u_T":
        # Use Table S1 unless the caller explicitly overrides depth/width.
        import sys
        tokens=sys.argv[1:] if argv is None else argv
        depth,width=(12,40) if args.target=="u_T_minus_1" else (14,60)
        if not any(x=="--depth" or x.startswith("--depth=") for x in tokens): args.depth=depth
        if not any(x=="--width" or x.startswith("--width=") for x in tokens): args.width=width
    if not args.input_basis and not args.allow_input_pod: p.error("Supply a derivative-informed --input-basis, or explicitly opt into --allow-input-pod.")
    for name in ("n_train","n_test","input_rank","output_rank","width","depth","epochs","chunk_size","lrsfn_rank","hessian_update_every","hessian_rank","log_every","lr","damping","complement_precision","posterior_floor","background_precision","loss_floor"):
        if getattr(args,name)<=0: p.error(f"--{name.replace('_','-')} must be positive")
    for name in ("n_validation","power_iter","oversampling","hessian_power_iter","max_backtracks","n_export","trust_radius","prior_precision","grad_tol"):
        if getattr(args,name)<0: p.error(f"--{name.replace('_','-')} must be nonnegative")
    if not 0<args.input_energy<=1 or not 0<args.output_energy<=1:
        p.error("Energy thresholds must be in (0,1].")
    return args


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    run(parse_args())
