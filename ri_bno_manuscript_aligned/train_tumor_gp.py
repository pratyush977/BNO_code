"""Sparse variational GP for tumor-operator inadequacy (D,G) -> e_est.

A training-only H1 POD basis (or supplied fixed
encoder/decoder) defines the functional representation.

Example:
  python train_tumor_gp.py --data-file error_data/error_dataset.npz \
      --output-dir gp_result --rank 100 --n-inducing 256 --epochs 100

"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import os
from pathlib import Path
import time

import numpy as np
from scipy import sparse
import torch
from torch import nn
from torch.nn import functional as F

LOG = logging.getLogger(__name__)


def load_data(path):
    """Load the output of generate_error_dataset.py, not FE truth errors."""
    with np.load(path, allow_pickle=False) as data:
        keys = ('inputs', 'e_est', 'dof_coordinates', 'mesh_coordinates',
                'mesh_cells', 'vertex_to_dof')
        missing = set(keys) - set(data.files)
        if missing:
            raise ValueError(f'Missing dataset arrays: {sorted(missing)}')
        d = {k: data[k] for k in keys}
        if 'input_names' in data and tuple(data['input_names'].astype(str)) != ('D', 'G'):
            raise ValueError('Expected input channel order D,G.')
        if 'sample_indices' in data:
            d['sample_indices'] = data['sample_indices']
    m, y, x = (np.asarray(d[k], dtype=np.float64) for k in keys[:3])
    if (m.ndim != 3 or m.shape[1] != 2 or len(m) < 3 or m.shape[2] == 0
            or y.shape != (len(m), m.shape[2]) or x.shape != (m.shape[2], 2)):
        raise ValueError('Expected inputs (N,2,d), e_est (N,d), coordinates (d,2).')
    if not all(np.isfinite(a).all() for a in (m, y, x)):
        raise ValueError('Nonfinite data encountered.')
    d.update(inputs=m, e_est=y, dof_coordinates=x)
    return d


def assemble_cg1_grams(data):
    """Exact P1 triangular mass and stiffness matrices in dataset DOF order.

    Assembly uses saved connectivity and vertex-to-DOF map; no dolfin needed.
    """
    x = np.asarray(data['mesh_coordinates'], dtype=np.float64)
    cells = np.asarray(data['mesh_cells'])
    v2d = np.asarray(data['vertex_to_dof'])
    coords = data['dof_coordinates']
    n = len(coords)
    if (x.shape != (n, 2) or cells.ndim != 2 or cells.shape[1] != 3
            or len(cells) == 0 or v2d.shape != (n,)
            or not np.issubdtype(cells.dtype, np.integer)
            or not np.issubdtype(v2d.dtype, np.integer)
            or not np.array_equal(np.sort(v2d), np.arange(n))
            or cells.min() < 0 or cells.max() >= n
            or not np.isfinite(x).all()
            or not np.allclose(x, coords[v2d], rtol=0, atol=1e-8)):
        raise ValueError('Invalid triangular CG1 mesh or inconsistent DOF ordering.')
    p = x[cells]
    # Rows of affine Jacobian map reference coordinates into physical space.
    jac = np.stack((p[:, 1]-p[:, 0], p[:, 2]-p[:, 0]), axis=2)
    area = np.abs(np.linalg.det(jac)) / 2
    if np.any(area <= 0):
        raise ValueError('Degenerate triangle in mesh.')
    ref = np.array([[-1., -1.], [1., 0.], [0., 1.]])
    grad = ref[None, :, :] @ np.linalg.inv(jac)
    local_k = area[:, None, None] * (grad @ grad.transpose(0, 2, 1))
    local_m = area[:, None, None] / 12 * (np.ones((3, 3)) + np.eye(3))
    dofs = v2d[cells]
    row = np.repeat(dofs, 3, axis=1).ravel()
    col = np.tile(dofs, (1, 3)).ravel()
    M = sparse.coo_matrix((local_m.ravel(), (row, col)), shape=(n, n)).tocsr()
    K = sparse.coo_matrix((local_k.ravel(), (row, col)), shape=(n, n)).tocsr()
    if np.any(M.diagonal() <= 0):
        raise ValueError('Mesh contains unused vertices.')
    return M, K, float(area.sum())


def split_fields(n, validation_fraction, test_fraction, seed):
    """Keep all spatial observations from a realization in the same split."""
    nv, nt = (max(1,round(n*validation_fraction)) if validation_fraction else 0), (max(1,round(n*test_fraction)) if test_fraction else 0)
    if nv + nt >= n:
        raise ValueError('Empty training split.')
    ids = np.random.default_rng(seed).permutation(n)
    return ids[nv+nt:], ids[:nv], ids[nv:nv+nt]


def build_representation(data, train, rank, energy, basis_file=None):
    """Build a fixed affine encoder and normalized block-H1 distance metric.

    The default is snapshot H1 POD: B.T W B = I and encoder = B.T W.
    For an external basis, use row encoder E, column decoder B, E B = I.
    In that case the Euclidean embedding is c @ chol(B.T W B).
    """
    M, K, area = assemble_cg1_grams(data)
    m = data['inputs']; d = m.shape[-1]
    flat = m.reshape(len(m), -1)
    origin = flat[train].mean(0)
    fluctuations = (flat[train]-origin).reshape(-1, 2, d)
    blocks, scales = [], []
    for j, name in enumerate(('D', 'G')):
        z = fluctuations[:, j]
        sl = float(np.sum(z * (M @ z.T).T) / (len(z)*area))
        sg = float(np.sum(z * (K @ z.T).T) / (len(z)*area))
        # Constant-in-space fields have zero gradient energy; omit that term.
        # Small negative values can arise from cancellation in stiffness sums.
        if sl <= 0 or not np.isfinite([sl, sg]).all():
            if not np.any(z):
                LOG.warning('%s has no training variability; using unit L2 scale.', name)
                sl, sg = 1., 0.
            else:
                raise ValueError(f'Invalid empirical scale for {name}.')
        extent = np.ptp(data['dof_coordinates'], axis=0).max()
        active = sg > 1e-12 * sl / extent**2
        if not active:
            LOG.warning('%s gradient scale negligible; omitting gradient term.', name)
        W = M / (area*sl)
        if active:
            W = W + K / (area*sg)
        blocks.append(W)
        scales.append((sl, max(sg, 0.), float(active)))
    W = sparse.block_diag(blocks, format='csr')
    if basis_file:
        with np.load(basis_file, allow_pickle=False) as b:
            E = np.asarray(b['input_encoder'], dtype=np.float64)
            B = np.asarray(b['input_decoder'], dtype=np.float64)
            origin = np.asarray(b['input_mean'], dtype=np.float64).reshape(-1)
            bx = b['dof_coordinates']
        if (E.ndim != 2 or E.shape[1] != 2*d or B.shape != E.T.shape
                or origin.shape != (2*d,) or len(E) == 0
                or not all(np.isfinite(a).all() for a in (E, B, origin))
                or not np.allclose(E @ B, np.eye(len(E)), atol=1e-6, rtol=1e-6)
                or bx.shape != data['dof_coordinates'].shape
                or not np.allclose(bx, data['dof_coordinates'], rtol=0, atol=1e-8)):
            raise ValueError('External basis, dual encoder or DOF ordering is invalid.')
        retained_energy = None
    else:
        z = flat[train]-origin
        wz = (W @ z.T).T
        gram = z @ wz.T
        eig, U = np.linalg.eigh((gram+gram.T)/2)
        eig, U = eig[::-1], U[:, ::-1]
        good = eig > max(eig[0]*1e-12, 0.)
        eig, U = eig[good], U[:, good]
        if not len(eig):
            raise ValueError('No variability in combined training parameters.')
        cum = np.cumsum(eig)/eig.sum()
        r = min(rank, len(eig), int(np.searchsorted(cum, energy))+1)
        B = (z.T @ U[:, :r]) / np.sqrt(eig[:r])
        E = (W @ B).T
        retained_energy = float(cum[r-1])
    metric = B.T @ (W @ B)
    L = np.linalg.cholesky((metric+metric.T)/2)
    features = ((flat-origin) @ E.T) @ L
    transform = dict(encoder=E, decoder=B, input_mean=origin, factor=L,
                     metric=metric, scales=np.asarray(scales), area=area,
                     retained_energy=retained_energy)
    return features, transform


def inv_softplus(x):
    return x + math.log(-math.expm1(-x))


class FunctionalSVGP(nn.Module):
    """Zero-mean product-kernel GP, whitened full-covariance q(v)."""
    def __init__(self, z_m, z_x, jitter=1e-6, learn_spatial=True):
        super().__init__()
        self.z_m = nn.Parameter(z_m.clone())
        # Pseudo-inputs live in the normalized bounding box, not necessarily Ω.
        self.z_logits = nn.Parameter(torch.logit(z_x.clamp(1e-5, 1-1e-5)),
                                     requires_grad=learn_spatial)
        n = len(z_m)
        opt = dict(dtype=z_m.dtype, device=z_m.device)
        self.q_mean = nn.Parameter(torch.zeros(n, **opt))
        self.q_raw = nn.Parameter(torch.eye(n, **opt)*inv_softplus(1.))
        for name, val in [('ell_m', 1.), ('ell_x', .2), ('signal', 1.), ('noise', .05)]:
            setattr(self, 'raw_'+name, nn.Parameter(torch.tensor(inv_softplus(val), **opt)))
        self.jitter = jitter

    @property
    def ell_m(self): return F.softplus(self.raw_ell_m)+1e-6
    @property
    def ell_x(self): return F.softplus(self.raw_ell_x)+1e-6
    @property
    def signal(self): return F.softplus(self.raw_signal)+1e-8
    @property
    def noise(self): return F.softplus(self.raw_noise)+1e-7

    def q_cholesky(self):
        return torch.tril(self.q_raw, -1)+torch.diag(F.softplus(self.q_raw.diagonal())+1e-6)

    def kernel(self, m, x, mp, xp):
        dm = torch.cdist(m, mp, compute_mode='donot_use_mm_for_euclid_dist') / self.ell_m
        r = math.sqrt(5)*torch.cdist(x, xp, compute_mode='donot_use_mm_for_euclid_dist') / self.ell_x
        return self.signal * torch.exp(-.5*dm.square()) * (1+r+r.square()/3)*torch.exp(-r)

    def cache(self):
        zm, zx = self.z_m, self.z_logits.sigmoid()
        K = self.kernel(zm, zx, zm, zx)
        eye = torch.eye(len(zm), dtype=K.dtype, device=K.device)
        for multiplier in (1., 10., 100., 1000.):
            L, info = torch.linalg.cholesky_ex((K+K.T)/2+self.jitter*multiplier*eye)
            if info.item() == 0:
                return zm, zx, L, self.q_cholesky()
        raise RuntimeError('Inducing Cholesky failed. Increase jitter.')

    def posterior(self, m, x, full_covariance=False, include_noise=False, cache=None):
        zm, zx, L, C = self.cache() if cache is None else cache
        A = torch.linalg.solve_triangular(L, self.kernel(zm, zx, m, x), upper=False)
        B = C.T @ A
        mean = A.T @ self.q_mean
        if full_covariance:
            cov = self.kernel(m, x, m, x)-A.T @ A+B.T @ B
            cov = (cov+cov.T)/2
            if include_noise:
                cov = cov+self.noise*torch.eye(len(x), dtype=x.dtype, device=x.device)
        else:
            cov = (self.signal-A.square().sum(0)+B.square().sum(0)).clamp_min(0.)
            if include_noise:
                cov = cov+self.noise
        return mean, cov

    def kl(self):
        C = self.q_cholesky()
        return .5*(C.square().sum()+self.q_mean.square().sum()-len(C)-2*C.diagonal().log().sum())

    def negative_elbo(self, m, x, y, n_total):
        mean, var = self.posterior(m, x)
        return .5*(math.log(2*math.pi)+self.noise.log()+((y-mean).square()+var)/self.noise).mean()+self.kl()/n_total


def _tensor(a, model):
    return torch.as_tensor(a, dtype=model.q_mean.dtype, device=model.q_mean.device)


def predict_field(model, checkpoint, parameter, coordinates=None, *, reduced=False,
                  full_covariance=False, include_noise=False, batch_size=2048):
    """Predict latent GP mean and variance (or full covariance) in physical units.

    parameter: (2,d) or flattened [D,G]; reduced=True accepts saved basis
    coefficients. Coordinates are in physical mesh coordinates, in query order.
    Differentiable in parameter; use no_grad for offline inference. Dense full
    covariance costs O(n_query^2) memory, unlike marginal predictions.
    """
    t = checkpoint['transform']
    p = _tensor(parameter, model).reshape(-1)
    if reduced:
        if p.numel() != t['encoder'].shape[0]:
            raise ValueError('Incorrect reduced parameter size.')
        c = p
    else:
        if p.numel() != t['encoder'].shape[1]:
            raise ValueError('Incorrect full parameter size.')
        if t.get('log_inputs', False):
            if torch.any(p <= 0): raise ValueError('GP requires positive physical parameters.')
            p = p.log()
        c = _tensor(t['encoder'], model) @ (p-_tensor(t['input_mean'], model))
    feature = c @ _tensor(t['factor'], model)
    x = _tensor(checkpoint['dof_coordinates'] if coordinates is None else coordinates, model)
    if x.ndim != 2 or x.shape[1] != 2 or not len(x) or not torch.isfinite(x).all() or not torch.isfinite(p).all() or batch_size < 1:
        raise ValueError('Invalid parameter, coordinates, or batch size.')
    x = (x-_tensor(checkpoint['spatial_origin'], model))/checkpoint['spatial_scale']
    cache = model.cache()
    if full_covariance:
        mean, var = model.posterior(feature.expand(len(x), -1), x, True, include_noise, cache)
    else:
        parts = [model.posterior(feature.expand(len(xx), -1), xx, False, include_noise, cache) for xx in x.split(batch_size)]
        mean, var = (torch.cat(a) for a in zip(*parts))
    scale = checkpoint['output_scale']
    return mean*scale, var*scale**2


def load_gp(path, device='cpu'):
    """Restore the model and all fixed transforms. Load trusted files only."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    state = ckpt['state_dict']; cfg = ckpt['config']
    model = FunctionalSVGP(state['z_m'], state['z_logits'].sigmoid(), cfg['jitter'], not cfg['fixed_spatial'])
    model.load_state_dict(state)
    return model.eval(), ckpt


@torch.no_grad()
def evaluate(model, features, x, y, ids, scale, batch_size):
    cache = model.cache(); total = nll = count = covered = latent_covered = 0.; rel = []
    for i in ids:
        parts = [model.posterior(features[i].expand(len(xx), -1), xx, cache=cache) for xx in x.split(batch_size)]
        mean, var = (torch.cat(a) for a in zip(*parts))
        err = mean-y[i]; noisy = var+model.noise
        total += err.square().sum().item()
        rel.append((err.norm()/y[i].norm().clamp_min(1e-12)).item())
        nll += (.5*(math.log(2*math.pi)+noisy.log()+err.square()/noisy)).sum().item()
        covered += (err.abs() <= 1.959964*noisy.sqrt()).sum().item()
        latent_covered += (err.abs() <= 1.959964*var.sqrt()).sum().item()
        count += len(x)
    return dict(rmse=math.sqrt(total/count)*scale, mean_relative_l2=float(np.mean(rel)),
                noisy_nll=nll/count+math.log(scale), noisy_95_coverage=covered/count,
                latent_95_coverage=latent_covered/count)


def save_checkpoint(path, payload, model, epoch):
    payload = dict(payload, state_dict={k:v.detach().cpu() for k,v in model.state_dict().items()}, best_epoch=epoch)
    tmp = path.with_suffix('.tmp')
    torch.save(payload, tmp)
    os.replace(tmp, path)


def plot_history(path, history):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        LOG.warning('matplotlib unavailable; skipping convergence plot.')
        return
    for key, label in [('negative_elbo', 'Negative ELBO / observation'), ('val_rmse', 'Validation RMSE')]:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot([r['epoch'] for r in history], [r[key] for r in history])
        ax.set(xlabel='Epoch', ylabel=label); ax.grid(alpha=.25)
        fig.tight_layout(); fig.savefig(path/f'{key}.png', dpi=200); plt.close(fig)


def export_vtu(path, data, fields):
    """Write a dependency-free ASCII VTK unstructured grid on original mesh."""
    from xml.etree.ElementTree import Element, SubElement, ElementTree
    coords = data['mesh_coordinates']; cells = data['mesh_cells']; v2d = data['vertex_to_dof']
    root = Element('VTKFile', type='UnstructuredGrid', version='0.1', byte_order='LittleEndian')
    piece = SubElement(SubElement(root, 'UnstructuredGrid'), 'Piece', NumberOfPoints=str(len(coords)), NumberOfCells=str(len(cells)))
    def array(parent, name, values, typ='Float64', components=1):
        a = SubElement(parent, 'DataArray', type=typ, Name=name, NumberOfComponents=str(components), format='ascii')
        a.text = ' '.join(map(str, np.asarray(values).ravel()))
    point = SubElement(piece, 'PointData')
    for k, v in fields.items(): array(point, k, np.asarray(v)[v2d])
    array(SubElement(piece, 'Points'), 'Points', np.column_stack((coords, np.zeros(len(coords)))), components=3)
    c = SubElement(piece, 'Cells')
    array(c, 'connectivity', cells, 'Int64'); array(c, 'offsets', 3*np.arange(1,len(cells)+1), 'Int64')
    array(c, 'types', np.full(len(cells),5), 'UInt8')
    ElementTree(root).write(path, encoding='utf-8', xml_declaration=True)


def train(args):
    start = time.perf_counter(); torch.manual_seed(args.seed); rng = np.random.default_rng(args.seed)
    device, dtype = torch.device(args.device), getattr(torch, args.dtype)
    out = Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)
    path = out/'gp_inadequacy.pt'
    if path.exists() and not args.overwrite:
        raise FileExistsError(f'{path} exists; use --overwrite or another directory.')
    data = load_data(args.data_file); m, y, coords = (data[k] for k in ('inputs','e_est','dof_coordinates'))
    tr, va, te = split_fields(len(m), args.validation_fraction, args.test_fraction, args.seed)
    if np.any(m <= 0): raise ValueError('Manuscript log-GRF inputs must be positive physical fields.')
    features, transform = build_representation(dict(data, inputs=np.log(m)),tr,args.rank,args.energy,args.input_basis)
    transform['log_inputs'] = True
    scale = float(np.sqrt(np.mean(y[tr]**2)))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError('Training error RMS must be positive.')
    x0 = coords.min(0); sx = float(np.ptp(coords,axis=0).max())
    if sx <= 0: raise ValueError('Degenerate spatial extent.')
    def t(a): return torch.as_tensor(a, dtype=dtype, device=device)
    features, x, obs = t(features), t((coords-x0)/sx), t(y/scale)
    npt = len(x); n_total = len(tr)*npt
    # Distinct training pairs initialize pseudo inputs. Spatial positions can
    # subsequently move in the normalized bounding box (not constrained to Ω).
    nind = min(args.n_inducing, n_total)
    if nind != args.n_inducing: LOG.warning('Reducing inducing count to %d.',nind)
    chosen = rng.choice(n_total, nind, replace=False)
    model = FunctionalSVGP(features[tr[chosen//npt]], x[chosen%npt], args.jitter, not args.fixed_spatial)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    payload = dict(format_version=1, transform=transform, dof_coordinates=coords,
                   spatial_origin=x0, spatial_scale=sx, output_scale=scale, config=vars(args),
                   split_indices=dict(train=tr, validation=va, test=te), input_names=['D','G'])
    if 'sample_indices' in data: payload['source_sample_indices'] = data['sample_indices']
    LOG.info('Fields train/val/test=%d/%d/%d; rank=%d; inducing=%d; pairs=%d', len(tr),len(va),len(te),features.shape[1],nind,n_total)
    LOG.info('Retained H1 energy=%s; scales (L2,grad,active)=%s', transform['retained_energy'], transform['scales'])
    history=[]; best=float('inf')
    # All 512 observations fit the GP by default; training diagnostics are not held-out tests.
    monitor=va if len(va) else tr
    assessment=te if len(te) else tr
    for epoch in range(1,args.epochs+1):
        model.train(); running=0.
        # Optional capped steps use a fresh uniform random subset per epoch.
        count = min(n_total,args.steps_per_epoch*args.batch_size) if args.steps_per_epoch else n_total
        ids = rng.choice(n_total,count,replace=False) if count<n_total else rng.permutation(n_total)
        for start_idx in range(0,count,args.batch_size):
            flat=ids[start_idx:start_idx+args.batch_size]
            fi=torch.as_tensor(tr[flat//npt],device=device); pi=torch.as_tensor(flat%npt,device=device)
            optimizer.zero_grad(set_to_none=True)
            loss=model.negative_elbo(features[fi],x[pi],obs[fi,pi],n_total)
            if not torch.isfinite(loss): raise FloatingPointError(f'Nonfinite ELBO at epoch {epoch}.')
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),100.,error_if_nonfinite=True); optimizer.step()
            running+=loss.item()*len(flat)
        model.eval(); val=evaluate(model,features,x,obs,monitor,scale,args.batch_size)
        row=dict(epoch=epoch,negative_elbo=running/count,**{'val_'+k:v for k,v in val.items()},
                 ell_m=model.ell_m.item(),ell_x_physical=model.ell_x.item()*sx,
                 signal_variance=model.signal.item()*scale**2,noise_variance=model.noise.item()*scale**2)
        history.append(row)
        if not np.isfinite(val['noisy_nll']): raise FloatingPointError('Nonfinite validation NLL.')
        criterion=val['noisy_nll'] if len(va) else row['negative_elbo']
        if criterion<best:
            best=criterion; save_checkpoint(path,payload,model,epoch)
        LOG.info('Epoch %d | -ELBO %.5g | val RMSE %.5g | val rel L2 %.4g',epoch,row['negative_elbo'],val['rmse'],val['mean_relative_l2'])
        with (out/'training_history.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(row)); w.writeheader(); w.writerows(history)
    model, ckpt=load_gp(path,args.device)
    metrics=evaluate(model,features,x,obs,assessment,scale,args.batch_size)
    metrics.update(zero_baseline_rmse=float(np.sqrt(np.mean(y[assessment]**2))),
                   mean_field_baseline_rmse=float(np.sqrt(np.mean((y[assessment]-y[tr].mean(0))**2))),
                   evaluation_split="held_out" if len(te) else "training",best_epoch=ckpt['best_epoch'],elapsed_seconds=time.perf_counter()-start)
    (out/'test_metrics.json').write_text(json.dumps(metrics,indent=2)+'\n')
    (out/'training_config.json').write_text(json.dumps(vars(args),indent=2)+'\n')
    plot_history(out,history)
    with torch.no_grad():
        zm,zx,L,C=model.cache(); S=L@C
        coeff=torch.linalg.solve_triangular(_tensor(transform['factor'],model).T,zm.T,upper=True).T
        np.savez_compressed(out/'variational_posterior.npz',inducing_coefficients=coeff.cpu().numpy(),
            inducing_coordinates=zx.cpu().numpy()*sx+x0,a=(scale*(L@model.q_mean)).cpu().numpy(),
            S=(scale**2*(S@S.T)).cpu().numpy(),ell_m=model.ell_m.item(),ell_x=model.ell_x.item()*sx,
            signal_variance=model.signal.item()*scale**2,noise_variance=model.noise.item()*scale**2)
        for i in assessment[:args.n_export]:
            mean,cov=predict_field(model,ckpt,m[i],full_covariance=args.export_full_covariance,batch_size=args.batch_size)
            mean,cov=mean.cpu().numpy(),cov.cpu().numpy(); variance=np.diag(cov) if args.export_full_covariance else cov
            fields=dict(e_est=y[i],mean=mean,std=np.sqrt(np.maximum(variance,0)),gp_error=mean-y[i])
            np.savez_compressed(out/f'test_field_{i:05d}.npz',parameter=m[i],coordinates=coords,
                **fields,variance=variance,noise_variance=model.noise.item()*scale**2,
                **({'covariance':cov} if args.export_full_covariance else {}))
            export_vtu(out/f'test_field_{i:05d}.vtu',data,fields)
    LOG.info('Test metrics: %s',json.dumps(metrics)); return path


def parse_args(argv=None):
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data-file',default='error_data/error_dataset.npz')
    p.add_argument('--output-dir',default='gp_result')
    p.add_argument('--rank',type=int,default=100,help='Maximum H1 POD rank')
    p.add_argument('--energy',type=float,default=.99)
    p.add_argument('--input-basis',help='NPZ with input_encoder, input_decoder, input_mean, dof_coordinates')
    p.add_argument('--n-inducing',type=int,default=256)
    p.add_argument('--epochs',type=int,default=100)
    p.add_argument('--batch-size',type=int,default=2048)
    p.add_argument('--steps-per-epoch',type=int,default=0,help='0 visits every training pair; positive caps minibatches')
    p.add_argument('--lr',type=float,default=.005)
    p.add_argument('--jitter',type=float,default=1e-6)
    p.add_argument('--validation-fraction',type=float,default=0.)
    p.add_argument('--test-fraction',type=float,default=0.)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--device',default='cpu')
    p.add_argument('--dtype',choices=('float32','float64'),default='float64')
    p.add_argument('--fixed-spatial',action='store_true',help='Keep spatial inducing positions near initialized mesh nodes')
    p.add_argument('--n-export',type=int,default=5)
    p.add_argument('--export-full-covariance',action='store_true',help='Dense covariance: O(n_dof^2) memory per export')
    p.add_argument('--overwrite',action='store_true')
    a=p.parse_args(argv)
    if (min(a.rank,a.n_inducing,a.epochs,a.batch_size)<1 or min(a.steps_per_epoch,a.n_export)<0
        or not 0<a.energy<=1 or min(a.lr,a.jitter)<=0 or min(a.validation_fraction,a.test_fraction)<0
        or a.validation_fraction+a.test_fraction>=1): p.error('Invalid training settings.')
    return a


if __name__=='__main__':
    logging.basicConfig(level=logging.INFO,format='%(asctime)s | %(levelname)s | %(message)s')
    train(parse_args())
