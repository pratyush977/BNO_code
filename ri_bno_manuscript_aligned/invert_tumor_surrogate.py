"""MAP inversion of log mobility/proliferation using trained BNOs.
Default likelihood marginalizes a fixed posterior weight ensemble and the RI-BNO
latent Gaussian inadequacy. The deterministic MAP option is for comparison only.
The common surrogate geometry can differ from the patient-specific FE domain.
Research software, not validated for clinical use.
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from scipy import sparse
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree
from scipy.special import expit
from torch import nn

from invert_tumor_fe import JointPrior, PriorSettings, matern_coefficients, solve_map
from train_tumor_bno import TumorSurrogate
from train_tumor_gp import assemble_cg1_grams, export_vtu, load_gp

LOG = logging.getLogger(__name__)
MESH_KEYS = ('mesh_coordinates', 'mesh_cells', 'vertex_to_dof')
TIME_KEYS = ('dt', 'num_steps', 'formulation', 'state_degree', 'K', 'H', 'M', 'R', 'nutrient_boundary')


def read_metadata(path):
    """Load geometry/observations without materializing large training tensors."""
    keys = MESH_KEYS + TIME_KEYS + ('coordinates', 'dof_coordinates', 'u_MRI', 'u_0', 'pixel_spacing')
    with np.load(path, allow_pickle=False) as archive:
        data = {k: archive[k] for k in keys if k in archive}
    if 'dof_coordinates' not in data and 'coordinates' in data:
        data['dof_coordinates'] = data['coordinates']
    if 'dof_coordinates' not in data:
        raise ValueError(f'{path} has no saved DOF coordinates.')
    return data


def coordinate_permutation(source, target, atol=1e-6):
    """Return indices p such that source[p] equals target, uniquely."""
    source, target = np.asarray(source), np.asarray(target)
    if (source.ndim != 2 or source.shape != target.shape or source.shape[1] != 2
            or not len(source) or not np.isfinite(source).all()
            or not np.isfinite(target).all() or atol <= 0):
        raise ValueError('Expected matching finite 2-D CG1 coordinate arrays.')
    distance, idx = cKDTree(source).query(target)
    if distance.max() > atol or len(np.unique(idx)) != len(source):
        raise ValueError('Checkpoint and observation meshes differ; do not apply a fixed-mesh surrogate to a different geometry.')
    return idx.astype(np.int64)


def verify_mesh_topology(reference, model_data, atol):
    """Compare triangle connectivity in common coordinate order when available."""
    if not all(k in model_data for k in MESH_KEYS):
        LOG.warning('Training mesh connectivity not available; only DOF coordinates can be verified.')
        return
    assemble_cg1_grams(model_data)  # validates mapping and nondegenerate triangles
    p = coordinate_permutation(reference['mesh_coordinates'], model_data['mesh_coordinates'], atol)
    a = np.sort(reference['mesh_cells'], axis=1)
    b = np.sort(p[model_data['mesh_cells']], axis=1)
    def ordered(t):
        return t[np.lexsort(t.T[::-1])]
    if not np.array_equal(ordered(a), ordered(b)):
        raise ValueError('Training and inversion triangulations differ.')


def boundary_mass(data):
    """Exact CG1 boundary mass matrix for all exterior triangle edges."""
    cells = np.asarray(data['mesh_cells'])
    edges = np.concatenate([cells[:, [0, 1]], cells[:, [1, 2]], cells[:, [2, 0]]])
    edges, counts = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
    if np.any(counts > 2):
        raise ValueError('Nonmanifold triangle mesh.')
    edges = edges[counts == 1]
    xy = data['mesh_coordinates']
    lengths = np.linalg.norm(xy[edges[:, 0]] - xy[edges[:, 1]], axis=1)
    local = lengths[:, None, None] / 6 * np.array([[2., 1.], [1., 2.]])
    dofs = data['vertex_to_dof'][edges]
    row, col = np.repeat(dofs, 2, axis=1), np.tile(dofs, (1, 2))
    n = len(xy)
    return sparse.coo_matrix((local.ravel(), (row.ravel(), col.ravel())), shape=(n, n)).tocsc()


class SparsePriorBlock:
    """Same R=A M^{-1} A as the FE solver, assembled without DOLFIN."""

    def __init__(self, mass, stiffness, boundary, settings, log_parameters):
        gamma, delta = matern_coefficients(settings.correlation_length, settings.std)
        if not np.isfinite(settings.mean) or settings.mean <= 0:
            raise ValueError('Physical prior reference must be positive.')
        self.mean = np.full(mass.shape[0], np.log(settings.mean) if log_parameters else settings.mean)
        self.mass = mass.tocsc()
        self.A = (gamma * stiffness + delta * mass).tocsc()
        if settings.robin:
            self.A += math.sqrt(gamma * delta) / 1.42 * boundary
        self.M_lu = splu(self.mass)
        self.A_lu = splu(self.A.tocsc())

    def precision(self, x):
        return self.A @ self.M_lu.solve(self.A @ x)

    def covariance(self, x):
        return self.A_lu.solve(self.mass @ self.A_lu.solve(x))


class MeshPrior(JointPrior):
    """Reuse joint-prior actions; assemble exact triangular FE Gram matrices."""

    def __init__(self, data, D, G, log_parameters=False):
        mass, stiffness, _ = assemble_cg1_grams(data)
        boundary = boundary_mass(data)
        self.blocks = [SparsePriorBlock(mass, stiffness, boundary, p, log_parameters) for p in (D, G)]
        self.mean = np.concatenate([p.mean for p in self.blocks])


class FrozenGPMean(nn.Module):
    """Algebraically equivalent latent SVGP mean at fixed spatial coordinates.

    Precompute the inducing Cholesky solve and spatial cross-kernel. Only the
    functional RBF varies during inversion. Explicit squared differences avoid
    cdist's missing second derivatives when computing an autograd JVP.
    """

    @torch.no_grad()
    def __init__(self, gp, checkpoint, coordinates):
        super().__init__()
        # Evaluate the original GP factors in its saved dtype, then use double
        # precision during inversion. Float32 results may differ by roundoff.
        dtype, device = gp.q_mean.dtype, gp.q_mean.device
        def t(x): return torch.as_tensor(x, dtype=dtype, device=device)
        zm, zx, L, _ = gp.cache()
        alpha = torch.linalg.solve_triangular(L.T, gp.q_mean[:, None], upper=True).squeeze(1)
        x = (t(coordinates) - t(checkpoint['spatial_origin'])) / float(checkpoint['spatial_scale'])
        r = math.sqrt(5.) * torch.cdist(zx, x, compute_mode='donot_use_mm_for_euclid_dist') / gp.ell_x
        spatial = gp.signal * (1 + r + r.square()/3) * torch.exp(-r)
        transform = checkpoint['transform']
        self.log_gp = transform.get('log_inputs',False)
        fixed = dict(z_m=zm, ell_m=gp.ell_m, encoder=t(transform['encoder']),
                     origin=t(transform['input_mean']), factor=t(transform['factor']),
                     cross=alpha[:, None] * spatial * float(checkpoint['output_scale']))
        for name, value in fixed.items():
            self.register_buffer(name, value.detach().clone().double())

    def forward(self, physical):
        p = physical.flatten().to(self.origin)
        if self.log_gp: p=p.log()
        feature = ((p - self.origin) @ self.encoder.T) @ self.factor
        rho = torch.exp(-0.5 * ((self.z_m - feature) / self.ell_m).square().sum(dim=1))
        return rho @ self.cross


class SurrogateForward(nn.Module):
    """Reference FE DOF order -> checkpoint order -> reference FE DOF order."""

    def __init__(self, base, reference_coords, model_coords, gp_mean=None,
                 log_parameters=False, atol=1e-6):
        super().__init__()
        self.base = base.double().eval().requires_grad_(False)
        self.gp_mean = gp_mean
        self.log_parameters = bool(log_parameters)
        self.d = len(reference_coords)
        p = coordinate_permutation(reference_coords, model_coords, atol)
        self.register_buffer('to_model', torch.as_tensor(p, dtype=torch.long))
        self.register_buffer('to_reference', torch.as_tensor(np.argsort(p), dtype=torch.long))
        if base.n_dof != self.d or base.target != 'u_T':
            raise ValueError('Use a terminal tumor (u_T) surrogate with matching dimensions.')

    def physical(self, m):
        """NumPy physical parameter vector; validate every line-search trial."""
        m = np.asarray(m, dtype=np.float64)
        if m.shape != (2*self.d,) or not np.isfinite(m).all():
            raise ValueError('Invalid optimization parameter vector.')
        if self.log_parameters:
            with np.errstate(over='raise', invalid='raise'):
                m = np.exp(m)
        if not np.isfinite(m).all() or np.any(m <= 0):
            raise ValueError('Physical mobility and proliferation must be positive.')
        return m

    def components(self, m):
        physical = (m.exp() if self.log_parameters else m).reshape(2, self.d)
        p = physical[:, self.to_model]
        base = self.base(p)
        correction = self.gp_mean(p) if self.gp_mean is not None else torch.zeros_like(base)
        return base[self.to_reference], correction[self.to_reference]

    def forward(self, m):
        base, correction = self.components(m)
        return base + correction


def load_forward(kind, path, reference, device='cpu', gp_path=None, model_data=None,
                 log_parameters=False, atol=1e-6):
    """Load both checkpoint types, with explicit coordinate and mesh checks."""
    path = Path(path)
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    if tuple(checkpoint.get('input_names', ())) != ('D', 'G'):
        raise ValueError('Checkpoint must use the channel order D,G.')
    if checkpoint.get('target') != 'u_T':
        raise ValueError('Only the terminal tumor checkpoint is supported.')
    if kind == 'vbno' and 'gp_relative_path' in checkpoint:
        raise ValueError('RI-BNO checkpoint supplied for vBNO; select --model ribno.')
    if kind == 'ribno' and 'gp_relative_path' not in checkpoint:
        raise ValueError('Expected a final RI-BNO checkpoint.')
    # The preliminary trainer saves coordinates in test_predictions.npz rather
    # than its .pt checkpoint. Do not assume FE ordering if they are absent.
    meta_path = Path(model_data) if model_data else path.parent / 'test_predictions.npz'
    meta = read_metadata(meta_path) if meta_path.is_file() else {}
    if model_data and not meta:
        raise FileNotFoundError(meta_path)
    coords = checkpoint.get('coordinates')
    if coords is not None:
        coords = coords.detach().cpu().numpy()
        if 'dof_coordinates' in meta:
            order = coordinate_permutation(meta['dof_coordinates'], coords, atol)
            if not np.array_equal(order, np.arange(len(order))):
                raise ValueError('Supplied model-data ordering differs from the model checkpoint.')
    else:
        coords = meta.get('dof_coordinates')
    if coords is None:
        raise ValueError('No training coordinates; supply --model-data with the original training NPZ.')
    verify_mesh_topology(reference, meta, atol)
    for key in TIME_KEYS:
        if key in meta and key in reference:
            a, b = meta[key].item(), reference[key].item()
            equal = np.isclose(a, b, rtol=1e-10, atol=1e-12) if key in ('dt','K','H','M','R','nutrient_boundary') else a == b
            if not equal:
                raise ValueError(f'Surrogate and reference disagree on {key}: {a} vs {b}.')
        else:
            LOG.warning('Cannot verify matching %s from saved metadata.', key)
    gp_mean = None
    if kind == 'ribno':
        gp, gc = load_gp(gp_path or path.parent / checkpoint['gp_relative_path'], device)
        gp.requires_grad_(False)
        # GP feature encoder operates in the original GP input ordering.
        perm = coordinate_permutation(gc['dof_coordinates'], coords, atol)
        if not np.array_equal(perm, np.arange(len(perm))):
            raise ValueError('RI-BNO and GP checkpoint DOF ordering differ.')
        gp_mean = FrozenGPMean(gp, gc, coords)
    elif gp_path:
        raise ValueError('--gp-checkpoint is used only with ribno.')
    model = SurrogateForward(TumorSurrogate(checkpoint), reference['dof_coordinates'], coords,
                             gp_mean, log_parameters, atol).to(device).eval()
    return model


class SurrogateMAPProblem:
    """Same interface as the FE MAP problem; exact autograd gradient and GN action."""

    def __init__(self, forward, prior, observed, noise_std):
        self.forward, self.prior = forward, prior
        self.obs = np.asarray(observed, dtype=np.float64)
        self.device = forward.to_model.device
        if (self.obs.shape != (forward.d,) or not np.isfinite(self.obs).all()
                or not np.isfinite(noise_std) or noise_std <= 0):
            raise ValueError('Invalid MRI observation or noise standard deviation.')
        self.var = float(noise_std)**2
        self.obs_t = self.tensor(self.obs)

    def tensor(self, x):
        return torch.as_tensor(x, dtype=torch.float64, device=self.device)

    def objective(self, m):
        self.forward.physical(m)
        with torch.no_grad():
            pred = self.forward(self.tensor(m))
            if not torch.isfinite(pred).all():
                raise FloatingPointError('Nonfinite surrogate prediction.')
            misfit = 0.5 * (pred - self.obs_t).square().sum().item() / self.var
        prior, _ = self.prior.value_gradient(m)
        return misfit + prior, misfit, prior, pred.cpu().numpy().copy()

    def gradient(self, m, prediction=None, cache=None):
        x = self.tensor(m).detach().requires_grad_(True)
        with torch.enable_grad():
            y = self.forward(x)
            loss = 0.5 * (y - self.obs_t).square().sum() / self.var
            g, = torch.autograd.grad(loss, x)
        return g.detach().cpu().numpy() + self.prior.value_gradient(m)[1]

    def hessian_action(self, m, prediction, direction, cache=None):
        """J^T Sigma^{-1} J v + R v; no dense Jacobian/Hessian."""
        x = self.tensor(m).detach().requires_grad_(True)
        v = self.tensor(direction)
        with torch.enable_grad():
            _, jv = torch.autograd.functional.jvp(self.forward, x, v, create_graph=False)
            y = self.forward(x)
            jt_jv, = torch.autograd.grad(y, x, grad_outputs=jv / self.var)
        return jt_jv.detach().cpu().numpy() + self.prior.precision(direction)


def observation_from_mask(coords, path, smoothing=2.5, binary=False,pixel_spacing=(1.,1.)):
    """Interpolate registered MRI mask onto the common domain in mm."""
    coords=np.asarray(coords)/np.asarray(pixel_spacing)
    import cv2
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f'Cannot read observation mask {path}.')
    contours = cv2.findContours((img > 127).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[-2]
    if not contours:
        raise ValueError('No tumor contour in observation mask.')
    if (np.any(coords < 0) or np.any(coords[:, 0] > img.shape[1]-1+1e-8)
            or np.any(coords[:, 1] > img.shape[0]-1+1e-8)):
        raise ValueError('Mesh must use the same registered image-pixel coordinates as the mask.')
    contour = max(contours, key=cv2.contourArea)
    distance = np.array([cv2.pointPolygonTest(contour, (float(x), float(img.shape[0]-1-y)), True)
                         for x, y in coords])
    if binary:
        from scipy.ndimage import map_coordinates
        return map_coordinates((img>127).astype(float),[img.shape[0]-1-coords[:,1],coords[:,0]],order=1,mode="nearest")
    return 0.05 + 0.9 * expit(distance / smoothing)


def gradient_check(problem, seed=42):
    """Central finite-difference check at the prior mean."""
    x = problem.prior.mean.copy()
    direction = np.random.default_rng(seed).normal(size=len(x))
    direction /= np.linalg.norm(direction)
    analytic = float(problem.gradient(x) @ direction)
    rows = []
    for h in (1e-3, 1e-4, 1e-5):
        fd = (problem.objective(x+h*direction)[0] - problem.objective(x-h*direction)[0])/(2*h)
        row = dict(step=h, autograd=analytic, finite_difference=fd, absolute_error=abs(fd-analytic))
        LOG.info('Gradient check: %s', row)
        rows.append(row)
    return rows


def resolve_settings(args):
    """Import FE settings when available; explicit CLI values override them."""
    path = args.fe_config or (Path(args.fe_result).parent / 'config.json' if args.fe_result else None)
    if path is not None and Path(path).is_file():
        cfg = json.loads(Path(path).read_text())
        LOG.info('Using FE inversion settings from %s', path)
    elif args.fe_config:
        raise FileNotFoundError(args.fe_config)
    else:
        cfg = {}
        LOG.warning('No FE config supplied; using previous FE defaults unless overridden.')
    old = cfg.get('arguments', {})
    def choose(key, default):
        value = getattr(args, key)
        return value if value is not None else old.get(key, default)
    log = bool(choose('log_parameters', True))
    priors = []
    for name in ('D', 'G'):
        p = cfg.get(f'{name}_prior', {})
        def setting(suffix, key, default):
            override = getattr(args, f'{name}_{suffix}')
            return override if override is not None else p.get(key, old.get(f'{name}_{suffix}', default))
        robin = (not args.prior_neumann if args.prior_neumann is not None
                 else p.get('robin', not old.get('prior_neumann', False)))
        priors.append(PriorSettings(setting('mean', 'mean', float(np.exp(-3.3 if name=='D' else -5.))), setting('std', 'std', float(np.sqrt(.15 if name=='D' else .1))),
                                    setting('length', 'correlation_length', 30. if name=='D' else 20.), bool(robin)))
    settings = dict(log_parameters=log, noise_std=float(choose('noise_std', .1)),
                    max_iter=int(choose('max_iter', 50)), cg_maxiter=int(choose('cg_maxiter', 20)),
                    rtol=float(choose('rtol', 1e-6)), atol=float(choose('atol', 1e-12)),
                    smoothing=float(choose('smoothing', 2.5)), binary_observation=bool(choose('binary_observation', True)))
    if (not np.isfinite([settings[k] for k in ('noise_std', 'rtol', 'atol', 'smoothing')]).all()
            or min(settings[k] for k in ('noise_std', 'rtol', 'atol', 'smoothing')) <= 0
            or min(settings['max_iter'], settings['cg_maxiter']) < 1):
        raise ValueError('Invalid inversion settings.')
    return priors, settings


def save_results(out, problem, m, history, status, data, config, elapsed, checks):
    """Export physical and optimization-space MAP fields in reference DOF order."""
    out.mkdir(parents=True, exist_ok=True)
    physical = problem.forward.physical(m).reshape(2, -1)
    with torch.no_grad():
        base, correction = problem.forward.components(problem.tensor(m))
        base, correction = base.cpu().numpy(), correction.cpu().numpy()
    pred = base + correction
    refs = problem.forward.physical(problem.prior.mean).reshape(2, -1)
    fields = dict(D_MAP=physical[0], G_MAP=physical[1], log_D_MAP=np.log(physical[0]),
                  log_G_MAP=np.log(physical[1]), D_prior_reference=refs[0], G_prior_reference=refs[1],
                  u_T_MAP=pred, u_MRI=problem.obs, base_prediction=base, gp_mean=correction,
                  prediction_error=pred-problem.obs)
    if 'u_0' in data:
        fields['u_0'] = data['u_0']
    payload = {k: data[k] for k in MESH_KEYS + TIME_KEYS + ('pixel_spacing',) if k in data}
    np.savez_compressed(out/'map_estimate.npz', m=physical, optimization_parameter=m.reshape(2,-1),
                        coordinates=data['dof_coordinates'], dof_coordinates=data['dof_coordinates'],
                        **payload, **fields)
    export_vtu(out/'map_fields.vtu', data, fields)
    a, b = pred >= .2, problem.obs >= .5
    den = a.sum() + b.sum()
    metrics = dict(status=status, converged=status=='converged', dice=float(2*np.sum(a&b)/den) if den else 1.,
                   relative_nodal_l2=float(np.linalg.norm(pred-problem.obs)/max(np.linalg.norm(problem.obs), 1e-15)),
                   final_objective=history[-1]['objective'], final_gradient_norm=history[-1]['gradient_norm'],
                   iterations=history[-1]['iteration'], elapsed_seconds=elapsed)
    for name, value in [('history', history), ('metrics', metrics), ('config', config), ('gradient_check', checks)]:
        (out/(name+'.json')).write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots()
        ax.plot([h['iteration'] for h in history], [h['objective'] for h in history], marker='o')
        ax.set(xlabel='Gauss–Newton iteration', ylabel='Negative log posterior (up to constants)')
        fig.tight_layout(); fig.savefig(out/'objective_history.png', dpi=200); plt.close(fig)
    except ImportError:
        LOG.warning('Matplotlib unavailable; skipping convergence figure.')
    LOG.info('MAP diagnostics: %s', metrics)
    return metrics


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument('--fe-result', type=Path, help='Existing FE map_estimate.npz (uses its observation and mesh, not its MAP as initial guess).')
    source.add_argument('--mesh-data', type=Path, help='Training/geometry NPZ for standalone inversion.')
    p.add_argument('--observation-mask', type=Path, help='Registered MRI mask; required with --mesh-data.')
    p.add_argument('--fe-config', type=Path, help='FE config.json; auto-discovered next to --fe-result.')
    p.add_argument('--model', choices=('vbno', 'ribno'), required=True)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--gp-checkpoint', type=Path, help='Optional RI-BNO GP checkpoint override.')
    p.add_argument('--model-data', type=Path, help='Original surrogate training NPZ for coordinates/mesh/time verification.')
    p.add_argument('--output-dir', type=Path, help='Default inversion_vbno or inversion_ribno.')
    p.add_argument('--device', default='cpu')
    p.add_argument('--coordinate-tolerance', type=float, default=1e-6)
    for channel in ('D', 'G'):
        for name in ('mean', 'std', 'length'):
            p.add_argument(f'--{channel}-{name}', type=float, default=None)
    for name in ('noise-std', 'rtol', 'atol', 'smoothing'):
        p.add_argument('--'+name, type=float, default=None)
    for name in ('max-iter', 'cg-maxiter'):
        p.add_argument('--'+name, type=int, default=None)
    for name in ('log-parameters', 'prior-neumann', 'binary-observation'):
        p.add_argument('--'+name, action=argparse.BooleanOptionalAction, default=None)
    p.add_argument('--check-gradient', action='store_true')
    p.add_argument('--weight-samples',type=int,default=50)
    p.add_argument('--weight-seed',type=int,default=43)
    p.add_argument('--spatial-block',type=int,default=256)
    p.add_argument('--deterministic-map',action='store_true',help='Optional non-manuscript point-prediction likelihood.')
    p.add_argument('--overwrite', action='store_true')
    args = p.parse_args(argv)
    if args.mesh_data and not args.observation_mask:
        p.error('--mesh-data requires --observation-mask.')
    if args.fe_result and (args.observation_mask or args.smoothing is not None or args.binary_observation is not None):
        p.error('--fe-result already defines the observation; mask and smoothing options cannot change it.')
    if not np.isfinite(args.coordinate_tolerance) or args.coordinate_tolerance <= 0:
        p.error('Coordinate tolerance must be positive.')
    return args


def run(args):
    start = time.perf_counter()
    priors, settings = resolve_settings(args)
    data = read_metadata(args.fe_result or args.mesh_data)
    missing = set(MESH_KEYS)-data.keys()
    if missing:
        raise ValueError(f'Missing original brain mesh metadata: {sorted(missing)}')
    prior = MeshPrior(data, *priors, settings['log_parameters'])
    if args.fe_result:
        if 'u_MRI' not in data:
            raise ValueError('FE result does not contain u_MRI.')
        obs = data['u_MRI']
    else:
        obs = observation_from_mask(data['dof_coordinates'], args.observation_mask,
                                    settings['smoothing'], settings['binary_observation'],data.get('pixel_spacing',(1.,1.)))
    out = args.output_dir or Path('inversion_'+args.model)
    if (out/'map_estimate.npz').exists() and not args.overwrite:
        raise FileExistsError(f'{out} already contains MAP results; use --overwrite explicitly.')
    forward = load_forward(args.model, args.checkpoint, data, args.device, args.gp_checkpoint,
                           args.model_data, settings['log_parameters'], args.coordinate_tolerance)
    problem = SurrogateMAPProblem(forward, prior, obs, settings['noise_std'])
    # The paper trains once on a common domain, with a synthetic initial seed.
    # Patient observation must be registered to this domain; initial conditions
    # need not match the patient-specific FE initialization.
    objective=problem
    if not args.deterministic_map:
        from mcmc_tumor_surrogate import MarginalLikelihood, MarginalMAP
        ck=torch.load(args.checkpoint,map_location=args.device,weights_only=True)
        gp=gc=None
        if args.model=='ribno': gp,gc=load_gp(args.gp_checkpoint or args.checkpoint.parent/ck['gp_relative_path'],args.device)
        likelihood=MarginalLikelihood(forward,ck,obs,settings['noise_std'],args.weight_samples,args.weight_seed,gp,gc,args.spatial_block)
        objective=MarginalMAP(likelihood,prior)
    checks = gradient_check(objective) if args.check_gradient else []
    m, _, history, status = solve_map(objective, prior.mean, maxiter=settings['max_iter'],
                                     cg_maxiter=settings['cg_maxiter'], rtol=settings['rtol'],
                                     atol=settings['atol'], cache_blocks=False)
    cfg = dict(model=args.model, D_prior=asdict(priors[0]), G_prior=asdict(priors[1]),
               settings=settings, likelihood='deterministic' if args.deterministic_map else 'posterior weight ensemble; analytic latent GP marginalization for RI-BNO',
               predictive_covariance_in_likelihood=not args.deterministic_map,weight_samples=args.weight_samples,weight_seed=args.weight_seed,
               arguments={k: str(v) if isinstance(v, Path) else v for k,v in vars(args).items()})
    return save_results(out, problem, m, history, status, data, cfg, time.perf_counter()-start, checks)


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
    run(parse_args())
