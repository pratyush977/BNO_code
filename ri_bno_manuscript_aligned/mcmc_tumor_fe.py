"""Laplace-informed gpCN posterior sampling (FE), with shared sampler utilities.

See manuscript Section 4.5 and Supplementary Algorithm 1. Run after MAP
inversion. The FE reference uses the available Gauss--Newton Hessian actions.
Research software; run legacy DOLFIN on one MPI rank.
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
import time

import numpy as np
from scipy.spatial import cKDTree

from invert_tumor_fe import PriorSettings, solve_map

LOG = logging.getLogger(__name__)


def add_sampling_args(p):
    p.add_argument('--step-size', type=float, default=.2)
    p.add_argument('--burn-in', type=int, default=1000)
    p.add_argument('--min-iterations', type=int, default=5000)
    p.add_argument('--max-iterations', type=int, default=10000)
    p.add_argument('--check-every', type=int, default=250)
    p.add_argument('--min-ess', type=float, default=100.)
    p.add_argument('--tau-rtol', type=float, default=.2)
    p.add_argument('--mean-tol', type=float, default=.1)
    p.add_argument('--laplace-rank', type=int, default=30)
    p.add_argument('--oversampling', type=int, default=5)
    p.add_argument('--power-iterations', type=int, default=1)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--map-maxiter', type=int, default=50)
    p.add_argument('--cg-maxiter', type=int, default=20)
    p.add_argument('--infiltration-threshold', type=float, default=.075)
    p.add_argument('--use-saved-prior', action='store_true', help='Use MAP configuration instead of paper log-GRF and MRI noise settings.')
    p.add_argument('--refit-map', action='store_true', help='Reoptimize the FE MAP even when the saved configuration matches.')
    return p


def validate_args(a):
    if not (0 < a.step_size < 1 and 0 <= a.burn_in < a.min_iterations <= a.max_iterations
            and a.min_iterations-a.burn_in >= 4 and min(a.check_every, a.laplace_rank, a.map_maxiter, a.cg_maxiter)>0
            and min(a.min_ess,a.tau_rtol,a.mean_tol)>0 and min(a.oversampling,a.power_iterations)>=0
            and 0 <= a.infiltration_threshold <= 1):
        raise ValueError('Invalid sampling or convergence settings.')


def settings(cfg, use_saved=False):
    """Means passed to existing PriorSettings are physical reference medians."""
    if use_saved:
        s = cfg.get('settings', cfg.get('arguments', {}))
        return (PriorSettings(**cfg['D_prior']), PriorSettings(**cfg['G_prior']),
                bool(s['log_parameters']), float(s['noise_std']))
    return (PriorSettings(float(np.exp(-3.3)), float(np.sqrt(.15)), 30., True),
            PriorSettings(float(np.exp(-5.)), float(np.sqrt(.1)), 20., True), True, .1)


def load_archive(path):
    with np.load(path, allow_pickle=False) as f:
        return {k:f[k] for k in f.files}


class PriorDraw:
    """Exact CG1 coefficient Gaussian draw: A^{-1} b, Cov(b)=M.

    Assemble independent element-local Gaussian loads; avoids a dense mass
    matrix square root. The prior's mass and A factors use this same DOF order.
    """
    def __init__(self, prior, data):
        self.prior = prior
        xy = data['mesh_coordinates'][data['mesh_cells']]
        self.dofs = data['vertex_to_dof'][data['mesh_cells']]
        area = np.abs(np.linalg.det(xy[:,1:]-xy[:,:1]))/2
        if np.any(area <= 0):
            raise ValueError('Degenerate triangle.')
        self.scale = np.sqrt(area/12)
        self.root = np.linalg.cholesky(np.ones((3,3))+np.eye(3))
        self.d = len(data['dof_coordinates'])

    def __call__(self, rng):
        result=[]
        for block in self.prior.blocks:
            z=(rng.standard_normal((len(self.dofs),3))@self.root.T)*self.scale[:,None]
            b=np.bincount(self.dofs.ravel(),weights=z.ravel(),minlength=self.d)
            result.append(block.A_lu.solve(b))
        return np.concatenate(result)


def r_orthogonalize(Y, prior):
    # Euclidean QR first to stabilize a potentially ill-conditioned sketch.
    Q=np.linalg.qr(Y,mode='reduced')[0]
    RQ=np.column_stack([prior.precision(q) for q in Q.T])
    gram=Q.T@RQ
    L=np.linalg.cholesky((gram+gram.T)/2)
    return np.linalg.solve(L,Q.T).T


class LaplaceReference:
    """Low-rank prior-preconditioned Hessian approximation.

    Hmis V = R V diag(lambda), V.T R V=I. In the complement the covariance
    equals the prior. Eigenvalues are stabilized only for the proposal; the
    Metropolis correction always uses the original target posterior.
    """
    def __init__(self, center, prior, prior_draw, vectors, eigenvalues):
        self.center=np.asarray(center).copy(); self.prior=prior; self.draw=prior_draw
        self.V=vectors; self.lam=np.asarray(eigenvalues)
        self.RV=np.column_stack([prior.precision(v) for v in vectors.T])
        self.center_precision=prior.precision(self.center-prior.mean)

    def sample(self,rng):
        z=self.draw(rng)
        return z+self.V@(((1+self.lam)**(-.5)-1)*(self.RV.T@z))

    def correction(self,m,misfit):
        # posterior energy minus reference energy; cancel common prior quadratic
        # algebraically rather than subtracting two large quadratic forms.
        d=m-self.center
        q=self.RV.T@d
        return float(misfit+d@self.center_precision-.5*np.dot(self.lam,q*q))


def build_reference(problem, center, state, draw, args, rng, cache=None):
    prior=problem.prior; n=len(center)
    def H(v): return problem.hessian_action(center,state,v,cache)-prior.precision(v)
    k=min(n,args.laplace_rank+args.oversampling)
    Q=r_orthogonalize(np.column_stack([draw(rng) for _ in range(k)]),prior)
    for _ in range(args.power_iterations+1):
        Y=np.column_stack([prior.covariance(H(q)) for q in Q.T])
        # Avoid rank loss if the misfit is exactly low rank or zero.
        if not np.any(Y): break
        Q=r_orthogonalize(Y,prior)
    HQ=np.column_stack([H(q) for q in Q.T]); small=Q.T@HQ
    eig,U=np.linalg.eigh((small+small.T)/2)
    ids=np.argsort(np.abs(eig))[::-1][:min(args.laplace_rank,k)]
    raw=eig[ids]; V=Q@U[:,ids]; lam=np.maximum(raw,-.99)
    LOG.info('Laplace rank %d, eigenvalue range [%g,%g], stabilized %d',len(lam),raw.min(),raw.max(),np.sum(raw<-.99))
    return LaplaceReference(center,prior,draw,V,lam),raw


def autocorrelation_time(x):
    """FFT autocorrelation, Geyer initial-positive monotone paired sequence."""
    x=np.asarray(x,dtype=float); n=len(x); x=x-x.mean()
    if n<4 or not np.any(x) or not np.isfinite(x).all(): return np.inf
    f=np.fft.rfft(x,n=2*n); ac=np.fft.irfft(f*f.conj(),n=2*n)[:n]
    ac/=ac[0]; pair=ac[:2*(n//2)].reshape(-1,2).sum(1)
    stop=np.flatnonzero(pair<=0); pair=pair[:stop[0]] if len(stop) else pair
    return max(1.,float(2*np.minimum.accumulate(pair).sum()-1)) if len(pair) else 1.


def convergence(trace, previous, args):
    n=len(trace); tau=np.array([autocorrelation_time(x) for x in trace.T]); ess=n/tau
    half=n//2; sd=trace.std(0); delta=np.abs(trace[:half].mean(0)-trace[half:].mean(0))
    stable_mean=np.all(delta<=args.mean_tol*np.maximum(sd,1e-15))
    stable_tau=previous is not None and np.all(np.isfinite(tau)) and np.all(np.isfinite(previous)) and np.all(np.abs(tau-previous)<=args.tau_rtol*previous)
    return tau,ess,bool(np.all(ess>=args.min_ess) and stable_mean and stable_tau)


def run_chain(problem, reference, evaluate, data, args, out, rng):
    """evaluate(m) -> (misfit, mean tumor, pointwise infiltration probability).

    Keep rejected states, store all retained draws in bounded-size chunks,
    and monitor parameter means, NTA and negative log likelihood.
    """
    out.mkdir(parents=True,exist_ok=True)
    if (out/'metrics.json').exists() or list(out.glob('chain_*.npz')):
        raise FileExistsError(f'{out}: choose a fresh output directory.')
    m=reference.center.copy(); phi,u,prob=evaluate(m); score=reference.correction(m,phi)
    d=len(u); sums=np.zeros((4,d)); accepted=0;
    physical_center=(np.exp(m) if problem.forward.log_parameters else m).reshape(2,d)
    np.savez_compressed(out/'map_fields.npz',D_MAP=physical_center[0],G_MAP=physical_center[1],u_T_MAP=u,optimization_parameter=m.reshape(2,d),dof_coordinates=data['dof_coordinates'])
    running_mean=np.zeros((2,d)); running_m2=np.zeros((2,d)); post_accepted=0; invalid=0; trace=[]; chunk=[]; tau_prev=None
    panel_rng=np.random.default_rng(args.seed+1009 if hasattr(args,"seed") else 1051)
    panel=[]; panel_size=500; panel_sum=np.zeros(d)
    checks=[]; status='max_iterations'; forward_time=0.; start=time.perf_counter()
    # Exact CG1 domain integral (lumped mass weights); constant-preserving.
    weights=np.asarray(problem.prior.blocks[0].mass.sum(axis=1)).ravel(); weights/=weights.sum()
    for step in range(1,args.max_iterations+1):
        trial=reference.center+np.sqrt(1-args.step_size**2)*(m-reference.center)+args.step_size*reference.sample(rng)
        ok=False; t=time.perf_counter()
        try:
            problem.forward.physical(trial)
        except (ValueError,FloatingPointError):
            invalid+=1; valid=False
        else:
            valid=True
        try:
            if not valid:
                phi_new,u_new,p_new,new_score=phi,u,prob,float('inf')
            else:
                phi_new,u_new,p_new=evaluate(trial)
                new_score=reference.correction(trial,phi_new)
                if not np.isfinite(new_score): raise FloatingPointError('Nonfinite posterior.')
        except (RuntimeError,ValueError,FloatingPointError) as exc:
            # Do not silently change the posterior by rejecting failed PDE solves.
            raise RuntimeError(f'Forward solve failed at iteration {step}; sampling stopped. Fix solver before restarting.') from exc
        else:
            if np.log(rng.uniform())<min(0.,score-new_score):
                m,phi,u,prob,score=trial,phi_new,u_new,p_new,new_score; ok=True; accepted+=1
        forward_time+=time.perf_counter()-t
        if step>args.burn_in:
            post_accepted+=int(ok)
            physical=np.exp(m) if problem.forward.log_parameters else m
            D,G=physical.reshape(2,d)
            sums+=np.stack((D,G,u,prob)); chunk.append(m.copy())
            physical_fields=np.stack((D,G)); diff=physical_fields-running_mean
            running_mean+=diff/(step-args.burn_in); running_m2+=diff*(physical_fields-running_mean)
            visible=u>.2; observed=np.asarray(data['u_MRI'])>=.5
            area=float(weights@visible); obs_area=float(weights@observed)
            dice=float(2*(weights@(visible&observed))/max(area+obs_area,1e-30)) if area+obs_area else 1.
            trace.append([step,int(ok),phi,weights@D,weights@G,area,dice])
            # Independent reservoir sampling preserves a uniform subset of retained states.
            j=len(panel) if len(panel)<panel_size else int(panel_rng.integers(len(trace)))
            if j<panel_size:
                entry=(step,area,dice,prob.copy())
                if j==len(panel): panel.append(entry); panel_sum+=prob
                else: panel_sum+=prob-panel[j][3]; panel[j]=entry
            if len(chunk)>=args.check_every:
                np.savez_compressed(out/f'chain_{step:06d}.npz',optimization_parameter=np.array(chunk).reshape(-1,2,d)); chunk.clear()
            if step%args.check_every==0 and len(trace)>=4:
                tau,ess,done=convergence(np.asarray(trace)[:,2:5],tau_prev,args); tau_prev=tau
                checks.append(dict(iteration=step,tau=[float(x) if np.isfinite(x) else None for x in tau],ess=ess.tolist(),stable=done))
                LOG.info('step=%d acceptance=%.3f ESS=%s stable=%s',step,accepted/step,ess,done)
                if step>=args.min_iterations and done: status='converged_diagnostics'; break
    if chunk: np.savez_compressed(out/f'chain_{step:06d}.npz',optimization_parameter=np.array(chunk).reshape(-1,2,d))
    n=len(trace); elapsed=time.perf_counter()-start
    tr=np.asarray(trace); tau=np.array([autocorrelation_time(x) for x in tr[:,2:].T]); ess=n/tau
    np.savetxt(out/'trace.csv',tr,delimiter=',',header='iteration,accepted,misfit,mean_D,mean_G,normalized_tumor_area,dice',comments='')
    mean=sums/n; outside=np.asarray(data['u_MRI'])<.2
    std=np.sqrt(np.maximum(running_m2/max(n-1,1),0))
    fields=dict(D_mean=mean[0],G_mean=mean[1],D_std=std[0],G_std=std[1],u_mean=mean[2],infiltration_probability=mean[3],infiltration_outside_visible=mean[3]*outside)
    np.savez_compressed(out/'posterior_summary.npz',**fields,
                        **{k:data[k] for k in ('dof_coordinates','mesh_coordinates','mesh_cells','vertex_to_dof')})
    export_summary_vtu(out/'posterior_fields.vtu',data,fields)
    np.savez_compressed(out/'figure_sample_subset.npz',iterations=np.array([p[0] for p in panel]),normalized_tumor_area=np.array([p[1] for p in panel]),dice=np.array([p[2] for p in panel]),infiltration_probability=panel_sum/len(panel),infiltration_outside_visible=panel_sum/len(panel)*outside)
    metrics=dict(status=status,iterations=step,burn_in=args.burn_in,retained=n,acceptance_rate=accepted/step,post_burn_acceptance_rate=post_accepted/n,
                 invalid_proposals=invalid,monitor_names=['misfit','mean_D','mean_G','normalized_tumor_area','dice'],
                 tau_int=[float(x) if np.isfinite(x) else None for x in tau],ess=ess.tolist(),ess_percent=(100/tau).tolist(),
                 forward_seconds_per_iteration=forward_time/step,effective_samples_per_forward_second=(step/(max(forward_time,1e-15)*tau)).tolist(),sampling_wall_seconds=elapsed,
                 convergence_checks=checks,log_parameters=problem.forward.log_parameters)
    (out/'metrics.json').write_text(json.dumps(metrics,indent=2,allow_nan=False)+'\n')
    LOG.info('Finished: %s, %d retained',status,n)
    return metrics


def export_summary_vtu(path,data,fields):
    """Write point fields on the original CG1 mesh in VTK XML format."""
    import xml.etree.ElementTree as ET
    xy=data['mesh_coordinates']; cells=data['mesh_cells']; v2d=data['vertex_to_dof']
    root=ET.Element('VTKFile',type='UnstructuredGrid',version='0.1',byte_order='LittleEndian')
    piece=ET.SubElement(ET.SubElement(root,'UnstructuredGrid'),'Piece',NumberOfPoints=str(len(xy)),NumberOfCells=str(len(cells)))
    def arr(parent,name,values,kind='Float64',components=1):
        elem=ET.SubElement(parent,'DataArray',type=kind,Name=name,NumberOfComponents=str(components),format='ascii')
        elem.text=' '.join(map(str,np.asarray(values).ravel()))
    arr(ET.SubElement(piece,'Points'),'Points',np.column_stack((xy,np.zeros(len(xy)))),components=3)
    cell=ET.SubElement(piece,'Cells'); arr(cell,'connectivity',cells,'Int64'); arr(cell,'offsets',3*np.arange(1,len(cells)+1),'Int64'); arr(cell,'types',np.full(len(cells),5),'UInt8')
    point=ET.SubElement(piece,'PointData')
    for name,values in fields.items(): arr(point,name,values[v2d])
    ET.ElementTree(root).write(path,encoding='utf-8',xml_declaration=True)


def save_reference(out,ref,raw,data,args,extra):
    out.mkdir(parents=True,exist_ok=True)
    if any(out.iterdir()): raise FileExistsError(f'{out}: choose a fresh output directory.')
    np.savez_compressed(out/'laplace_reference.npz',center=ref.center.reshape(2,-1),vectors=ref.V,eigenvalues=ref.lam,raw_eigenvalues=raw,dof_coordinates=data['dof_coordinates'])
    (out/'config.json').write_text(json.dumps(dict(arguments=vars(args),**extra),default=str,indent=2)+'\n')


def main(argv=None):
    p=add_sampling_args(argparse.ArgumentParser(description=__doc__))
    p.add_argument('--map-result',type=Path,required=True)
    p.add_argument('--initial-mask',type=Path,help='Override original initial-mask path for exact nutrient initialization.')
    p.add_argument('--output-dir',type=Path,default=Path('mcmc_fe'))
    p.add_argument('--cache-blocks',action='store_true',help='Cache time-step LU factors for Hessian sketch; can use substantial RAM.')
    a=p.parse_args(argv); validate_args(a)
    from invert_tumor_fe import df,require_dolfin,Physics,TumorTrajectory,JointPrior,MAPProblem,mask_values
    require_dolfin(); df.parameters['linear_algebra_backend']='PETSc'
    data=load_archive(a.map_result); cfg=json.loads((a.map_result.parent/'config.json').read_text())
    D,G,log,noise=settings(cfg,a.use_saved_prior); physics=Physics(**dict({'state_degree':1},**cfg['physics']))
    if not a.use_saved_prior and (physics.formulation!='phase_field' or not np.allclose([physics.dt,physics.steps,physics.K,physics.H or 0,physics.R,physics.M],[1,240,.025,.01,10,1]) or physics.nutrient_boundary != .5 or physics.state_degree != 2):
        LOG.warning('Saved FE discretization/physics differs from manuscript; MCMC retains saved forward model. Verify units and regenerate MAP/data for manuscript reproduction.')
    mesh=df.Mesh()
    with df.XDMFFile(str(a.map_result.parent/'mesh.xdmf')) as f: f.read(mesh)
    V=df.FunctionSpace(mesh,'CG',1); coords=V.tabulate_dof_coordinates().reshape(-1,2)
    dist,perm=cKDTree(data['dof_coordinates']).query(coords)
    if len(perm)!=len(data['dof_coordinates']) or dist.max()>1e-6 or len(np.unique(perm))!=len(perm): raise ValueError('FE mesh and MAP DOF coordinates differ.')
    # Runtime FE ordering is the canonical output ordering for this driver.
    if a.initial_mask is None and 'n_0' in data:
        u0,n0=data['u_0'][perm],data['n_0'][perm]
    else:
        mask=a.initial_mask or Path(cfg['arguments']['initial_mask'])
        u0,n0=mask_values(V,mask,float(cfg['arguments']['smoothing']),pixel_spacing=cfg['arguments'].get('pixel_spacing',(1.,1.)))
    if not np.allclose(u0,data['u_0'][perm],atol=1e-10): raise ValueError('Initial mask differs from saved MAP initial field.')
    fwd=TumorTrajectory(V,u0,n0,physics,log_parameters=log)
    prior=JointPrior(V,D,G,log); obs=data['u_MRI'][perm]; problem=MAPProblem(fwd,prior,obs,noise)
    runtime=dict(dof_coordinates=coords,mesh_coordinates=mesh.coordinates(),mesh_cells=mesh.cells(),vertex_to_dof=df.vertex_to_dof_map(V),u_MRI=obs)
    center=(np.log(data['m']) if log else data['m'])[:,perm].reshape(-1)
    old=settings(cfg,True)
    same_prior = log == old[2] and np.isclose(noise,old[3],rtol=1e-10,atol=1e-12)
    for new, previous in zip((D,G),old[:2]):
        same_prior = same_prior and new.robin == previous.robin and np.allclose(
            [new.mean,new.std,new.correlation_length],
            [previous.mean,previous.std,previous.correlation_length],rtol=1e-10,atol=1e-12)
    if a.refit_map or not same_prior:
        center,traj,hist,status=solve_map(problem,center,maxiter=a.map_maxiter,cg_maxiter=a.cg_maxiter,cache_blocks=a.cache_blocks)
        LOG.info('Refitted FE MAP: %s',status)
        if status!='converged': LOG.warning('MAP stopping tolerance not met; gpCN remains Metropolis-corrected but proposal quality may be reduced.')
    else:
        _,_,_,traj=problem.objective(center); hist=[]
        old_metrics=a.map_result.parent/'metrics.json'
        status='loaded_MAP' if not old_metrics.is_file() else 'loaded_'+json.loads(old_metrics.read_text()).get('status','MAP')
        if status!='loaded_converged': LOG.warning('Check saved MAP convergence before interpreting the Laplace reference.')
    cache=list(fwd.blocks(center,traj)) if a.cache_blocks else None
    rng=np.random.default_rng(a.seed); ref,raw=build_reference(problem,center,traj,PriorDraw(prior,runtime),a,rng,cache)
    del cache,traj
    save_reference(a.output_dir,ref,raw,runtime,a,dict(D_prior=D.__dict__,G_prior=G.__dict__,noise_std=noise,physics=cfg['physics'],map_status=status,map_history=hist,hessian='exact discrete second-order adjoint'))
    def evaluate(m):
        # Validate physical support before solver evaluation.
        fwd.physical(m); t=fwd.forward(m); u=t[-1][fwd.obs_indices[0]]; r=u-obs
        return .5*float(r@r)/noise**2,u,(u>a.infiltration_threshold).astype(float)
    return run_chain(problem,ref,evaluate,runtime,a,a.output_dir,rng)


if __name__=='__main__':
    logging.basicConfig(level=logging.INFO,format='%(levelname)s: %(message)s'); main()
