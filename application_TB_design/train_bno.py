"""Train the preliminary six-field Bayesian neural operator.

Uses LRSFN for MAP estimation and a low-rank Laplace posterior.
Example: python train_bno.py --data topology_data --output bno_results
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
from pathlib import Path
import time

import numpy as np
import torch

from bno_train import (BayesianNeuralOperator, FlatNetwork, LaplacePosterior,
                              LatentResNet, LRSFN, LRSFNConfig, Normalizer,
                              PosteriorObjective)

FIELDS = ('theta_s', 'theta_g', 'theta_f', 'p', 'u_s', 'u_f')
LOG = logging.getLogger(__name__)


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(2**20), b''):
            h.update(block)
    return h.hexdigest()


def save_json(path, value):
    with path.open('w') as f:
        json.dump(value, f, indent=2, allow_nan=False)


def read_data(folder):
    with (folder/'settings.json').open() as f:
        meta = json.load(f)
    if meta.get('complete') is not True or tuple(meta['field_order']) != FIELDS:
        raise ValueError('Expected a completed six-field dataset from generate_topology_data.py.')
    path = folder/'reduced_data.npz'
    with np.load(path, allow_pickle=False) as data:
        arrays = [data[k] for k in ('m_train', 'u_train', 'm_test', 'u_test')]
        x, y, xt, yt = arrays
        if any(a.ndim != 2 or not np.isfinite(a).all() for a in arrays):
            raise ValueError('Expected finite 2D coefficient arrays.')
        if (len(x) != len(y) or len(xt) != len(yt) or len(x) < 2 or len(xt) < 1
                or min(x.shape[1], y.shape[1]) < 1 or x.shape[1] != xt.shape[1]
                or y.shape[1] != yt.shape[1] or len(x) != meta['n_train']
                or len(xt) != meta['n_test']):
            raise ValueError('Incompatible data shapes or split sizes.')
        slices, offset = {}, 0
        for field in FIELDS:
            a, b = meta['output_slices'][field]
            if (a != (0 if meta.get("joint_pod") else offset) or b < a or b-a != meta['pod_ranks'][field]):
                raise ValueError(f'Invalid POD slice for {field}.')
            if not np.array_equal(y[:, a:b], data[field+'_train']) or not np.array_equal(yt[:, a:b], data[field+'_test']):
                raise ValueError(f'Concatenated POD coefficient mismatch for {field}.')
            slices[field] = [a, b]
            offset = b
        if offset != y.shape[1] or x.shape[1] != meta['as_rank']:
            raise ValueError('Rank metadata mismatch.')
    return path, arrays, slices


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, default=Path('topology_data'))
    p.add_argument('--output', type=Path, default=Path('bno_results'))
    p.add_argument('--width', type=int, default=100)
    p.add_argument('--depth', type=int, default=9)
    p.add_argument('--max_iter', type=int, default=200)
    p.add_argument('--rank', type=int, default=30, help='LRSFN likelihood Hessian rank')
    p.add_argument('--laplace_rank', type=int, default=30)
    p.add_argument('--oversample', type=int, default=10)
    p.add_argument('--power', type=int, default=1)
    p.add_argument('--noise_std', type=float, default=0.1, help='Initial standardized nodal observation noise')
    p.add_argument('--evidence-steps', type=int, default=3)
    p.add_argument('--evidence-draws', type=int, default=16)
    p.add_argument('--prior_precision', type=float, default=1/.3**2)
    p.add_argument('--damping', type=float, default=1.0)
    p.add_argument('--grad_rtol', type=float, default=1e-5)
    p.add_argument('--grad_atol', type=float, default=1e-6)
    p.add_argument('--precision_floor_ratio', type=float, default=0.01)
    p.add_argument('--laplace_policy', choices=('floor', 'error'), default='floor')
    p.add_argument('--require_convergence', action='store_true', help='Stop before Laplace if MAP tolerance not reached')
    p.add_argument('--n_draws', type=int, default=2500)
    p.add_argument('--n_export', type=int, default=5)
    p.add_argument('--n_field_draws', type=int, default=3)
    p.add_argument('--field_chunk', type=int, default=4096)
    p.add_argument('--seed', type=int, default=1234)
    p.add_argument('--device', default='cpu')
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--export_pvd', action='store_true', help='Optional: requires legacy DOLFIN and original mesh ordering')
    args = p.parse_args()
    if args.evidence_steps<0 or args.evidence_draws<2: p.error("Invalid evidence settings")
    if (min(args.width, args.max_iter, args.rank, args.laplace_rank, args.threads, args.field_chunk) < 1
            or args.n_draws < 2 or min(args.depth, args.oversample, args.power, args.n_export, args.n_field_draws, args.seed) < 0
            or not all(np.isfinite(v) and v > 0 for v in (args.noise_std, args.prior_precision, args.damping, args.grad_rtol, args.grad_atol))
            or not 0 < args.precision_floor_ratio <= 1):
        p.error('Invalid architecture, optimizer, prior, likelihood or export arguments.')
    return args


def metrics(truth, pred):
    residual = pred-truth
    den = float(np.linalg.norm(truth))
    return dict(rmse=float(np.sqrt(np.mean(residual**2))) if residual.size else 0.,
                relative_l2=float(np.linalg.norm(residual)/den) if den > 0 else None)


def latent_diagnostics(truth, pred, draws, obs_scale):
    mu = draws.mean(0)
    sd = draws.std(0, ddof=1)
    result = dict(map=metrics(truth, pred), posterior_mean=metrics(truth, mu))
    if truth.size:
        lo, hi = np.quantile(draws, [0.025, 0.975], axis=0)
        result.update(epistemic_empirical_picp=float(np.mean((truth >= lo)&(truth <= hi))),
                      epistemic_empirical_mpiw=float(np.mean(hi-lo)),
                      gaussian_predictive_picp=float(np.mean(np.abs(truth-mu) <= 1.96*np.sqrt(sd**2+obs_scale**2))))
    return result


def export_fields(data_folder, out, data_path, slices, truth_latent, map_latent, draws, args):
    """Decode posterior samples blockwise to avoid dense physical covariances."""
    n = min(args.n_export, len(map_latent))
    if n == 0:
        return
    for i in range(n):
        (out/f'test_{i:04d}').mkdir()
    with np.load(data_path, allow_pickle=False) as data:
        params = np.load(data_folder/'parameter.npy', mmap_mode='r')
        for i, index in enumerate(data['test_indices'][:n]):
            np.save(out/f'test_{i:04d}'/'parameter.npy', params[int(index)])
        for field, (a, b) in slices.items():
            mean, decoder = data[field+'_mean'], data[field+'_decoder']
            truth = np.load(data_folder/(field+'_test_full.npy'), mmap_mode='r')
            if decoder.shape != (len(mean), b-a) or truth.shape != (len(map_latent), len(mean)):
                raise ValueError(f'Invalid decoder or full test data for {field}.')
            for i in range(n):
                f = out/f'test_{i:04d}'
                samples = draws[:, i, a:b]
                k = min(args.n_field_draws, len(samples))
                arrays = {name: np.lib.format.open_memmap(f/f'{field}_{name}.npy', mode='w+',
                           dtype='float64', shape=(len(mean),)) for name in ('map','mean','std','lower95','upper95','pod_reference')}
                realized = np.lib.format.open_memmap(f/f'{field}_draws.npy', mode='w+',
                               dtype='float64', shape=(k, len(mean))) if k else None
                for start in range(0, len(mean), args.field_chunk):
                    s = slice(start, min(len(mean), start+args.field_chunk))
                    D, m = decoder[s], mean[s]
                    physical = m + samples @ D.T
                    arrays['map'][s] = m + map_latent[i, a:b] @ D.T
                    arrays['mean'][s] = physical.mean(0)
                    arrays['std'][s] = physical.std(0, ddof=1)
                    arrays['lower95'][s], arrays['upper95'][s] = np.quantile(physical, [0.025, 0.975], axis=0)
                    arrays['pod_reference'][s] = m + truth_latent[i, a:b] @ D.T
                    if realized is not None:
                        realized[:, s] = physical[:k]
                for v in arrays.values():
                    v.flush()
                if realized is not None:
                    realized.flush()
                np.save(f/f'{field}_truth.npy', truth[i])
                del arrays, realized
            LOG.info('Decoded field %s for %d held-out samples.', field, n)
    if args.export_pvd:
        export_pvd(data_folder, out, data_path, n)


def export_pvd(data_folder, out, data_path, n):
    """Recreate the original mixed FE space and verify DOF maps before export."""
    import dolfin as df
    if df.MPI.size(df.MPI.comm_world) != 1:
        raise RuntimeError('PVD export must run in serial.')
    mesh = df.Mesh(str(data_folder/'mesh.xml'))
    scalar = df.FiniteElement('CG', mesh.ufl_cell(), 1)
    vector = df.VectorElement('CG', mesh.ufl_cell(), 1, dim=3)
    W = df.FunctionSpace(mesh, df.MixedElement([scalar]*4+[vector]*2))
    Vm = df.FunctionSpace(mesh, 'CG', 1)
    with np.load(data_path, allow_pickle=False) as data:
        if not np.allclose(Vm.tabulate_dof_coordinates().reshape(-1, 3), data['input_dof_coordinates']):
            raise ValueError('Input FE DOF ordering mismatch.')
        spaces = []
        for i, field in enumerate(FIELDS):
            V, mapping = W.sub(i).collapse(collapsed_dofs=True)
            idx = np.array([mapping[j] for j in range(V.dim())])
            if not np.array_equal(idx, data[field+'_mixed_dofs']) or not np.allclose(V.tabulate_dof_coordinates().reshape(-1,3), data[field+'_dof_coordinates']):
                raise ValueError(f'FE DOF ordering mismatch for {field}.')
            spaces.append(V)
        for i in range(n):
            folder = out/f'test_{i:04d}'
            def write(V, name):
                f = df.Function(V)
                f.vector().set_local(np.load(folder/(name+'.npy')))
                f.vector().apply('insert')
                f.rename(name, name)
                df.File(str(folder/(name+'.pvd'))) << f
            write(Vm, 'parameter')
            for field, V in zip(FIELDS, spaces):
                for suffix in ('truth','map','mean','std','lower95','upper95','pod_reference'):
                    write(V, field+'_'+suffix)


def main():
    logging.basicConfig(level=logging.INFO, format='%(asctime)s | %(levelname)s | %(message)s')
    args = parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(f'Output directory not empty: {args.output}')
    data_path, arrays, slices = read_data(args.data)
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    if device.type not in ('cpu','cuda'):
        raise ValueError('Use cpu or cuda for float64 Hessian calculations.')
    dtype = torch.float64
    generator = torch.Generator(device=device).manual_seed(args.seed+1)
    x, y, xt, yt = [torch.as_tensor(a, dtype=dtype, device=device) for a in arrays]
    xnorm, ynorm = Normalizer.fit(x), Normalizer.fit(y)
    architecture = dict(n_input=x.shape[1], n_output=y.shape[1], width=args.width, depth=args.depth)
    network = FlatNetwork(LatentResNet(**architecture).to(device=device, dtype=dtype))
    network.net.eval()
    LOG.info('Training %d weights, %d samples, %d AS inputs, %d POD outputs.', network.n_weights, len(x), x.shape[1], y.shape[1])
    from nodal_likelihood import NodalData, fit_evidence
    nodal=NodalData(data_path,args.data,slices,x,ynorm)
    cfg = LRSFNConfig(max_iter=args.max_iter, rank=args.rank, oversample=args.oversample,
                      power=args.power, damping=args.damping, grad_rtol=args.grad_rtol, grad_atol=args.grad_atol)
    start = time.perf_counter()
    w,history,summary,lap,lap_stats,evidence=fit_evidence(network,xnorm.encode(x),nodal,args,cfg,generator)
    save_json(args.output/'evidence_history.json',evidence)
    save_json(args.output/'data_noise_scales.json',nodal.scales)
    summary['seconds'] = time.perf_counter()-start
    save_json(args.output/'training_history.json', history)
    save_json(args.output/'map_status.json', summary)
    if not summary['converged']:
        LOG.warning('MAP tolerance not reached (%s); subsequent Laplace is local to the returned iterate.', summary['reason'])
        if args.require_convergence:
            raise RuntimeError('MAP convergence required; increase iterations/rank or adjust damping.')
    start = time.perf_counter()
    
    digest = sha256(data_path)
    checkpoint = dict(format_version=1, architecture=architecture,
                      parameter_names=[name for name, _, _ in network.spec],
                      w_map=w.cpu(), laplace_vectors=lap.vectors.cpu(),
                      likelihood_eigenvalues=lap.likelihood_eigenvalues.cpu(),
                      precision_eigenvalues=lap.precision_eigenvalues.cpu(), prior_precision=args.prior_precision,
                      noise_std=args.noise_std, x_mean=xnorm.mean.cpu(), x_scale=xnorm.scale.cpu(),
                      y_mean=ynorm.mean.cpu(), y_scale=ynorm.scale.cpu(), output_slices=slices,
                      data_sha256=digest, map_status=summary, laplace_status=lap_stats)
    torch.save(checkpoint, args.output/'bno_checkpoint.pt')
    operator = BayesianNeuralOperator(network, lap, xnorm, ynorm, slices, data_path)
    with torch.no_grad():
        y_map = operator.predict_latent(xt).cpu().numpy()
        train_map = operator.predict_latent(x).cpu().numpy()
        draws = np.lib.format.open_memmap(args.output/'posterior_latent_draws.npy', mode='w+',
                        dtype='float64', shape=(args.n_draws, len(xt), y.shape[1]))
        # A single weight draw is shared across every test input and output.
        for i in range(args.n_draws):
            draws[i] = operator.predict_latent(xt, lap.sample(generator)).cpu().numpy()
        draws.flush()
    if not np.isfinite(draws).all():
        raise FloatingPointError('Nonfinite posterior predictions.')
    truth = arrays[3]
    obs_scale = nodal.projected_noise_std(args.noise_std)
    if obs_scale is None: raise ValueError("Regenerate joint POD data")
    np.savez(args.output/'latent_predictions.npz', map=y_map, mean=draws.mean(0),
             epistemic_std=draws.std(0, ddof=1), observation_std=obs_scale,
             predictive_std=np.sqrt(draws.var(0, ddof=1)+obs_scale**2),
             truth=truth, train_map=train_map, train_truth=arrays[1])
    results = {field: latent_diagnostics(truth[:, a:b], y_map[:, a:b], draws[:, :, a:b], obs_scale[a:b])
               for field, (a,b) in slices.items()}
    save_json(args.output/'metrics.json', results)
    export_fields(args.data, args.output, data_path, slices, truth, y_map, draws, args)
    save_json(args.output/'run_settings.json', dict(arguments={k: str(v) if isinstance(v, Path) else v for k,v in vars(args).items()},
              architecture=architecture, map_status=summary, laplace_status=lap_stats,
              data_sha256=digest, complete=True))
    LOG.info('Completed BNO training and posterior prediction: %s', args.output)


if __name__ == '__main__':
    main()
