"""Risk-averse thermal-break design using trained BNO / RI-BNO and Newton-CG.

Requires legacy DOLFIN, hIPPYlib, NumPy, SciPy and PyTorch. The mesh is
used for fixed FE geometry, regularization, preconditioning and exports;
all sample state predictions and their derivatives use PyTorch.
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
import time
import hashlib

import numpy as np
import torch
import dolfin as df
import hippylib as hp
from scipy.special import expit, logit

from mixture_model import set_vector, FIELDS
from run_FE_mixture import HippyReducedModel, sample_prior, verify_derivatives
from bno_design_model import load_model, BNOSampleProblem
from surrogate_risk import SurrogateRisk

LOG = logging.getLogger(__name__)


def save_json(path, value):
    Path(path).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')


def hash_file(path):
    h = hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(2**20),b''):
            h.update(block)
    return h.hexdigest()


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',default='topology_data',help='Original AS/POD dataset directory')
    p.add_argument('--checkpoint',default='bno_results/bno_checkpoint.pt')
    p.add_argument('--gp',help='GP checkpoint directory (RI-BNO only)')
    p.add_argument('--output',default='bno_design')
    p.add_argument('--device',default='cpu')
    p.add_argument('--n-samples',type=int,default=1)
    p.add_argument('--samples',help='Fixed latent GRF .npy, e.g. fe_design/uncertainty_samples.npy')
    p.add_argument('--seed',type=int,default=1234)
    p.add_argument('--corr-len',type=float,default=.1)
    p.add_argument('--std',type=float,default=.025)
    p.add_argument('--anisotropy',type=float,default=.01)
    p.add_argument('--prior-dim',type=int,choices=[2,3],default=2)
    p.add_argument('--robin-bc',action='store_true')
    p.add_argument('--alpha-Q',type=float,default=.95)
    p.add_argument('--alpha-f',type=float,default=.95)
    p.add_argument('--eps-Q',type=float,default=1e-3)
    p.add_argument('--eps-g',type=float,default=1e-4)
    p.add_argument('--threshold',type=float,default=.01)
    p.add_argument('--exponent',type=int,default=2)
    p.add_argument('--beta',type=float,default=5e-5)
    p.add_argument('--penalty',type=float,default=1.)
    p.add_argument('--penalty-factor',type=float,default=10.)
    p.add_argument('--stages',type=int,default=3)
    p.add_argument('--constraint-tol',type=float,default=1e-5)
    p.add_argument('--initial-design',type=float,default=.9)
    p.add_argument('--initial-design-file',help='Optional physical design coefficient vector .npy')
    p.add_argument('--filter-radius',type=float,default=.035)
    p.add_argument('--max-iter',type=int,default=50)
    p.add_argument('--cg-max-iter',type=int,default=50)
    p.add_argument('--rtol',type=float,default=1e-6)
    p.add_argument('--atol',type=float,default=1e-10)
    p.add_argument('--material-quadrature',choices=['symbolic','nodal'],default='symbolic')
    p.add_argument('--quadrature-rule',choices=['fiat','duffy'],default='fiat')
    p.add_argument('--quadrature-degree',type=int,help='Default: original FE quadrature degree')
    p.add_argument('--cell-chunk',type=int,default=16384)
    p.add_argument('--gp-chunk',type=int,default=4096)
    p.add_argument('--cache-gp-spatial',action='store_true',help='Cache large spatial kernel matrices on prediction device')
    p.add_argument('--no-checkpoint',action='store_true',help='Disable activation recomputation in cell postprocessing')
    p.add_argument('--weight-mode',choices=['map','posterior'],default='map')
    p.add_argument('--n-weight-draws',type=int,default=8,help='Fixed weight bank; Cartesian product with material draws')
    p.add_argument('--weight-seed',type=int,default=5678)
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--n-export',type=int,default=5)
    p.add_argument('--check-derivatives',action='store_true')
    p.add_argument('--check-qoi',action='store_true')
    a = p.parse_args()
    counts = [a.n_samples,a.stages,a.max_iter,a.cg_max_iter,a.cell_chunk,a.gp_chunk,a.threads,a.n_weight_draws]
    if min(counts)<1 or a.n_export<0 or a.exponent<2 or a.exponent%2 or (a.quadrature_degree is not None and a.quadrature_degree<1):
        p.error('Require positive counts, nonnegative exports and even exponent >=2.')
    if not (0<a.initial_design<1 and 0<a.alpha_Q<1 and 0<a.alpha_f<1):
        p.error('Invalid initial design or CVaR confidence.')
    scales = [a.corr_len,a.std,a.anisotropy,a.eps_Q,a.eps_g,a.threshold,a.penalty,a.rtol,a.atol]
    if not np.isfinite(scales+[a.penalty_factor,a.beta,a.filter_radius,a.constraint_tol]).all() or min(scales)<=0 or a.penalty_factor<1 or min(a.beta,a.filter_radius,a.constraint_tol)<0:
        p.error('Invalid scales.')
    return a


def fixed_samples(model,bno,args,out):
    if args.samples:
        materials = np.load(args.samples,allow_pickle=False,mmap_mode='r')
        if materials.shape != (args.n_samples,model.Vm.dim()) or not np.isfinite(materials).all():
            raise ValueError('Fixed GRF array must have shape (n_samples,n_design) and finite entries.')
        info = {'source':str(args.samples),'sha256':hash_file(args.samples)}
    else:
        materials,info = sample_prior(model.Vm,args)
    np.save(out/'uncertainty_samples.npy',materials)
    if args.weight_mode == 'map':
        weights = [None]
    else:
        generator = torch.Generator(device=bno.device).manual_seed(args.weight_seed)
        with torch.no_grad():
            weights = [bno.posterior.sample(generator).detach() for _ in range(args.n_weight_draws)]
        np.save(out/'weight_draws.npy',torch.stack(weights).cpu().numpy())
    # Material-major ordering; no duplication of material fields or weight arrays.
    pairs = [(m,w) for m in materials for w in weights]
    ids = np.array([(i,j if args.weight_mode=='posterior' else -1)
                    for i in range(len(materials)) for j in range(len(weights))],dtype=np.int64)
    np.save(out/'sample_indices.npy',ids)
    return pairs,ids,info


def export_design(model,z,filename,name='design'):
    f = df.Function(model.Vm,name=name)
    set_vector(f.vector(),z)
    df.File(str(filename)) << f


def optimize(risk,adapter,y,args,out):
    x = adapter.generate_vector()
    set_vector(x[hp.PARAMETER],y)
    history,stages = [],[]
    for stage in range(args.stages):
        risk.rho = args.penalty*args.penalty_factor**stage
        risk.invalidate()
        pars = hp.ReducedSpaceNewtonCG_ParameterList()
        pars['max_iter']=args.max_iter; pars['cg_max_iter']=args.cg_max_iter
        pars['rel_tolerance']=args.rtol; pars['abs_tolerance']=args.atol
        pars['GN_iter']=0; pars['globalization']='LS'
        pars['LS']['max_backtracking_iter']=30
        start = time.perf_counter()
        def callback(it,x):
            risk.evaluate(x[hp.PARAMETER].get_local())
            row = dict(stage=stage+1,iteration=int(it),**risk.report())
            history.append(row)
            save_json(out/'history.json',history)
            LOG.info('%s',row)
        solver = hp.ReducedSpaceNewtonCG(adapter,parameters=pars,callback=callback)
        x = solver.solve(x)
        y = x[hp.PARAMETER].get_local()
        risk.evaluate(y)
        gradient = adapter.generate_vector(hp.PARAMETER)
        norm = adapter.evalGradientParameter(x,gradient)
        feasible = risk.rg <= args.constraint_tol
        row = dict(stage=stage+1,solver_converged=bool(solver.converged),reason=int(solver.reason),
            iterations=int(solver.it),cg_iterations=int(solver.total_cg_iter),gradient_norm=float(norm),
            constraint_satisfied=bool(feasible),seconds=time.perf_counter()-start,
            physical_projected_gradient_linf=float(np.max(np.abs(risk.z-np.clip(risk.z-risk.gz,0.,1.)))),
            **risk.report())
        stages.append(row)
        save_json(out/'stages.json',stages)
        np.save(out/f'design_stage_{stage+1:02d}.npy',risk.z)
        if feasible and solver.converged:
            break
    return y,stages


def main():
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(message)s')
    args = parse_args()
    if df.MPI.size(df.MPI.comm_world)!=1:
        raise RuntimeError('Serial DOLFIN coefficient ordering required.')
    torch.set_num_threads(args.threads)
    if str(args.device).startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('Requested CUDA but PyTorch has no CUDA device.')
    out = Path(args.output); out.mkdir(parents=True,exist_ok=False)
    model,bno,metadata = load_model(args.data,args.checkpoint,args.device,args.gp)
    if args.gp and args.cache_gp_spatial:
        LOG.warning('GP spatial kernel cache can be very large; monitor memory.')
    problem = BNOSampleProblem(model,bno,args)
    samples,ids,prior = fixed_samples(model,bno,args,out)
    if args.n_samples*(1-max(args.alpha_Q,args.alpha_f))<5:
        LOG.warning('Few distinct material tail samples; increase N for reliable risk estimates.')
    save_json(out/'settings.json',dict(arguments=vars(args),model=model.cfg,prior=prior,
        model_type='ri_bno' if args.gp else 'vbno',checkpoint_sha256=hash_file(args.checkpoint),
        data_sha256=hash_file(Path(args.data)/'reduced_data.npz'),n_risk_samples=len(samples),
        uncertainty='fixed material draws; '+('MAP weights' if args.weight_mode=='map' else 'fixed posterior weight bank'),
        gp_uncertainty='conditional mean only' if args.gp else 'not applicable',
        complete=False))
    df.File(str(out/'mesh.xml')) << model.mesh
    df.File(str(out/'boundaries.pvd')) << model.markers
    risk = SurrogateRisk(problem,samples,args)
    adapter = HippyReducedModel(risk,args)
    if args.initial_design_file:
        z0 = np.load(args.initial_design_file,allow_pickle=False)
        if z0.shape!=(model.Vm.dim(),) or not np.isfinite(z0).all() or np.any((z0<=0)|(z0>=1)):
            raise ValueError('Initial design must have finite coefficients strictly between 0 and 1.')
    else:
        z0 = np.full(model.Vm.dim(),args.initial_design)
    y = logit(z0)
    risk.evaluate(y)
    initial = risk.report()
    export_design(model,risk.z,out/'initial_design.pvd')
    np.save(out/'initial_design.npy',risk.z)
    if args.check_qoi:
        checks = problem.verify_qoi(risk.z,samples[0])
        save_json(out/'qoi_check.json',checks)
        LOG.info('Torch vs UFL on BNO prediction: %s',checks)
        if args.quadrature_rule=='fiat' and max(checks['relative_error'])>1e-4 and max(checks['absolute_error'])>1e-10:
            LOG.warning('QoI comparison mismatch; investigate ordering or quadrature before production optimization.')
    if args.check_derivatives:
        checks = verify_derivatives(risk,y)
        save_json(out/'derivative_check.json',checks)
        LOG.info('Derivative checks: %s',checks)
    y,stages = optimize(risk,adapter,y,args,out)
    risk.evaluate(y)
    export_design(model,risk.z,out/'optimized_design.pvd')
    np.save(out/'optimized_design.npy',risk.z)
    np.save(out/'unconstrained_design.npy',y)
    lo,hi = logit(model.cfg['phi_min']),logit(model.cfg['phi_max'])
    nominal = expit(lo+(1-risk.z)*(hi-lo))
    export_design(model,nominal,out/'nominal_fiber_fraction.pvd','nominal_fiber_fraction')
    np.save(out/'sample_qoi.npy',np.column_stack((risk.Q,risk.g)))
    # Export representative fixed draws in original mixed FE ordering, no FE solves.
    for i in range(min(args.n_export,len(samples))):
        phi,u = problem.numpy_state(risk.z,samples[i])
        folder = out/f'sample_{i:04d}'
        model.export(folder,phi,u)
        np.save(folder/'phi_f.npy',phi)
        for f,idx in zip(FIELDS,model.maps):
            np.save(folder/f'{f}.npy',u[idx])
        export_design(model,samples[i][0],folder/'latent_grf.pvd','latent_grf')
    # Extrapolation warning: actual training inputs were restricted to phi bounds.
    outside = 0; n_nodes = 0; pmin = 1.; pmax = 0.
    seen = set()
    for i,(m,w) in enumerate(samples):
        j = int(ids[i,0])
        if j in seen: continue
        seen.add(j)
        phi = expit(lo+(1-risk.z)*(hi-lo)+m)
        outside += np.count_nonzero((phi<model.cfg['phi_min'])|(phi>model.cfg['phi_max']))
        n_nodes += phi.size; pmin=min(pmin,float(phi.min())); pmax=max(pmax,float(phi.max()))
    coverage = dict(fraction_outside_training_material_bounds=float(outside/n_nodes),min_phi_f=pmin,max_phi_f=pmax)
    if outside:
        LOG.warning('Some optimized material nodes lie outside training bounds: %s',coverage)
    summary = dict(initial=initial,final=stages[-1],material_domain_diagnostics=coverage,
        success=bool(stages[-1]['solver_converged'] and stages[-1]['constraint_satisfied']))
    save_json(out/'summary.json',summary)
    saved = json.loads((out/'settings.json').read_text()); saved['complete']=True
    save_json(out/'settings.json',saved)
    LOG.info('Summary: %s',summary)
    if not summary['success']:
        LOG.warning('No converged sampled-feasible solution; check summary and penalty continuation.')


if __name__=='__main__':
    main()
