"""Generate residual-informed error observations for GP training.

Samples independent material fields and saves full-order error fields
with the original active subspace coordinates.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
from pathlib import Path
from types import SimpleNamespace

import numpy as np

LOG = logging.getLogger(__name__)
FIELDS = ('theta_s', 'theta_g', 'theta_f', 'p', 'u_s', 'u_f')
SAMPLING_KEYS = ('corr_len', 'latent_std', 'anisotropy', 'offset_min', 'offset_max')


def sha256(path):
    """Hash an artifact without loading it into memory."""
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(2**20), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    """Atomically publish metadata (not a substitute for dataset checkpoints)."""
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    with tmp.open('w') as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write('\n')
    tmp.replace(path)


def sampling_settings(metadata, seed):
    """Reuse the distribution of the original forward dataset."""
    original = metadata['sampling']
    if seed == int(original['seed']):
        raise ValueError('Choose a seed different from the original FE dataset.')
    values = {k: float(original[k]) for k in SAMPLING_KEYS}
    if (not np.isfinite(list(values.values())).all() or
            min(values[k] for k in SAMPLING_KEYS[:3]) <= 0 or
            values['offset_min'] > values['offset_max']):
        raise ValueError('Invalid original sampling settings.')
    return SimpleNamespace(seed=seed, **values)


def make_array(path, shape):
    return np.lib.format.open_memmap(path, mode='w+', dtype=np.float64, shape=shape)


def save_layout(model, root, input_mean, input_encoder, n_train, n_test):
    """Save coordinates and component labels in native collapsed-space ordering."""
    arrays = dict(input_mean=input_mean, input_encoder=input_encoder,
                  input_dof_coordinates=model.Vm.tabulate_dof_coordinates().reshape(-1, 3),
                  train_indices=np.arange(n_train, dtype=np.int64),
                  test_indices=np.arange(n_train, n_train+n_test, dtype=np.int64),
                  constrained_mixed_dofs=np.asarray(model.constrained_dofs, dtype=np.int64))
    for name, V, idx in zip(FIELDS, model.spaces, model.maps):
        coords = V.tabulate_dof_coordinates().reshape(-1, 3)
        if len(coords) != V.dim():
            raise ValueError(f'Unexpected coordinate layout: {name}')
        comp = np.zeros(V.dim(), dtype=np.int8)
        if name in ('u_s', 'u_f'):
            comp.fill(-1)
            for j in range(3):
                dofs = np.asarray(V.sub(j).dofmap().dofs(), dtype=np.int64)
                if np.any(dofs < 0) or np.any(dofs >= V.dim()) or np.any(comp[dofs] != -1):
                    raise ValueError(f'Invalid component DOFs: {name}')
                comp[dofs] = j
            if np.any(comp < 0):
                raise ValueError(f'Incomplete component DOFs: {name}')
        arrays.update({name+'_dof_coordinates': coords,
                       name+'_mixed_dofs': np.asarray(idx, dtype=np.int64),
                       name+'_components': comp,
                       name+'_constrained_mask': np.isin(idx, model.constrained_dofs)})
    np.savez(root/'layout.npz', **arrays)


def generate(estimator, sampler, root, input_mean, input_encoder, n_train, n_test,
             *, check_corrected=True, on_sample=None):
    """Stream rows to disk and compute training-only mean errors online.

    The sampler must return a single physical FE coefficient vector. The
    estimator is called exactly once per row. on_sample is an optional export
    hook; it must not perform additional solves.
    """
    root = Path(root)
    model = estimator.model
    n = n_train+n_test
    if n_train < 1 or n_test < 1:
        raise ValueError('Both splits must contain at least one sample.')
    nm = model.Vm.dim()
    input_mean = np.asarray(input_mean, dtype=np.float64)
    input_encoder = np.asarray(input_encoder, dtype=np.float64)
    if (input_mean.shape != (nm,) or input_encoder.ndim != 2 or
            input_encoder.shape[1] != nm or input_encoder.shape[0] < 1 or
            not np.isfinite(input_mean).all() or not np.isfinite(input_encoder).all()):
        raise ValueError('Invalid original AS encoder or mean.')
    X = make_array(root/'parameter.npy', (n, nm))
    Z = make_array(root/'parameter_as.npy', (n, input_encoder.shape[0]))
    E = {name: make_array(root/f'e_est_{name}.npy', (n, V.dim()))
         for name, V in zip(FIELDS, model.spaces)}
    means = {name: np.zeros(V.dim()) for name, V in zip(FIELDS, model.spaces)}
    fixed = np.asarray(model.constrained_dofs, dtype=int)
    with (root/'diagnostics.jsonl').open('w', buffering=1) as log:
        for i in range(n):
            m = np.asarray(sampler(), dtype=np.float64)
            obs = estimator.estimate(m, check_corrected=check_corrected)
            if obs.error.shape != (model.W.dim(),) or not np.isfinite(obs.error).all():
                raise ValueError(f'Invalid mixed error at row {i}')
            if not np.array_equal(obs.parameter, m):
                raise ValueError(f'Estimator changed the physical input at row {i}')
            if np.any(obs.error[fixed] != 0.):
                raise ValueError(f'Nonhomogeneous essential error DOF at row {i}')
            z = (m-input_mean) @ input_encoder.T
            if not np.isfinite(z).all():
                raise FloatingPointError(f'Nonfinite AS coordinates at row {i}')
            X[i], Z[i] = m, z
            fields = estimator.split_fields(obs.error)
            for name, a in fields.items():
                E[name][i] = a
                if i < n_train:
                    means[name] += (a-means[name])/(i+1)
            X.flush(); Z.flush()
            for a in E.values():
                a.flush()
            diagnostics = dict(obs.diagnostics)
            log.write(json.dumps(dict(index=i, split='train' if i < n_train else 'test',
                                      **diagnostics), allow_nan=False)+'\n')
            if on_sample is not None:
                on_sample(i, obs)
            LOG.info('Observation %d/%d | %s | solve %.3fs | residual ratio %s',
                     i+1, n, 'train' if i < n_train else 'test',
                     diagnostics['linear_solve_seconds'], diagnostics.get('residual_ratio'))
    np.savez(root/'mean_error_train.npz', **means)
    return means


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, default=Path('topology_data'))
    p.add_argument('--checkpoint', type=Path, default=Path('bno_results/bno_checkpoint.pt'))
    p.add_argument('--output', type=Path, default=Path('error_data'))
    p.add_argument('--n_train', type=int, default=1024)
    p.add_argument('--n_test', type=int, default=20)
    p.add_argument('--seed', type=int, default=5678)
    p.add_argument('--device', default='cpu')
    p.add_argument('--linear-solver', default=None)
    p.add_argument('--n_export', type=int, default=5, help='Number of example observations to export')
    p.add_argument('--export-pvd', action='store_true', help='Export example and training-mean fields in ParaView format')
    p.add_argument('--skip-corrected-residual', action='store_true')
    args = p.parse_args()
    if min(args.n_train, args.n_test) < 1 or args.seed < 0 or args.n_export < 0:
        p.error('Invalid sample counts, export count or seed.')
    return args


def main():
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format='%(asctime)s | %(levelname)s | %(message)s')
    import dolfin as df
    from mixture_model import as_function
    from generate_topology_data import prior_sampler
    from pde_error import ResidualErrorEstimator

    if df.MPI.size(df.MPI.comm_world) != 1:
        raise RuntimeError('Run in serial, matching the original FE DOF ordering.')
    root = args.output
    if root.exists() and any(root.iterdir()):
        raise FileExistsError(f'Output directory is not empty: {root}')
    with (args.data/'settings.json').open() as f:
        original = json.load(f)
    if original.get('complete') is not True:
        raise ValueError('Original FE dataset is incomplete.')
    sampling = sampling_settings(original, args.seed)
    est = ResidualErrorEstimator.load(args.data, args.checkpoint, device=args.device,
                                      linear_solver=args.linear_solver)
    model = est.model
    sampler = prior_sampler(model.Vm, sampling, model.cfg)
    reduction = args.data/'reduced_data.npz'
    with np.load(reduction, allow_pickle=False) as data:
        mean = data['input_mean']
        encoder = data['input_encoder']
    root.mkdir(parents=True, exist_ok=True)
    metadata = dict(complete=False, field_order=list(FIELDS), n_train=args.n_train,
                    n_test=args.n_test, parameter='physical fiber volume fraction',
                    sampling=vars(sampling), model=model.cfg,
                    source_data=str(args.data.resolve()), checkpoint=str(args.checkpoint.resolve()),
                    checkpoint_sha256=sha256(args.checkpoint), reduction_sha256=sha256(reduction),
                    prediction='MAP BNO, projected to prescribed displacement BCs',
                    error_definition='one coupled linear correction relative to admissible MAP prediction',
                    output_reduction='none', input_reduction='original unstandardized AS coordinates',
                    linear_solver=est.linear_solver, check_corrected=not args.skip_corrected_residual,
                    field_dimensions={name: V.dim() for name, V in zip(FIELDS, model.spaces)},
                    input_dimension=model.Vm.dim(), as_rank=encoder.shape[0],
                    split_order='training rows first, testing rows second')
    write_json(root/'settings.json', metadata)
    save_layout(model, root, mean, encoder, args.n_train, args.n_test)
    # Gram matrices of the fixed AS spatial basis (S.27–S.28).
    from generate_topology_data import mass_columns
    with np.load(Path(args.data)/'reduced_data.npz') as d:
        D=d['input_decoder']
    a,b=df.TrialFunction(model.Vm),df.TestFunction(model.Vm)
    K=df.assemble(df.inner(df.grad(a),df.grad(b))*model.dx)
    layout_path=root/'layout.npz'
    with np.load(layout_path) as d: layout={k:d[k] for k in d.files}
    layout.update(gram_l2=D.T@mass_columns(model.Mm,model.Vm,D),gram_grad=D.T@mass_columns(K,model.Vm,D),domain_volume=float(df.assemble(df.Constant(1.)*model.dx)))
    np.savez(layout_path,**layout)
    df.File(str(root/'mesh.xml')) << model.mesh

    def export_sample(i, observation):
        if i < args.n_export:
            est.export(observation, root/f'sample_{i:04d}', export_pvd=args.export_pvd,
                       metadata={'sample_index': i, 'split': 'train' if i < args.n_train else 'test'})

    try:
        means = generate(est, sampler, root, mean, encoder, args.n_train, args.n_test,
                         check_corrected=not args.skip_corrected_residual, on_sample=export_sample)
        if args.export_pvd:
            folder = root/'mean_error_train'
            folder.mkdir()
            for name, V in zip(FIELDS, model.spaces):
                df.File(str(folder/f'{name}_mean.pvd')) << as_function(V, means[name], f'{name}_mean')
    except Exception:
        LOG.exception('Dataset generation failed; settings.json remains incomplete. Do not train on these arrays.')
        raise
    metadata['complete'] = True
    write_json(root/'settings.json', metadata)
    LOG.info('Saved %d residual-informed observations to %s', args.n_train+args.n_test, root)


if __name__ == '__main__':
    main()
