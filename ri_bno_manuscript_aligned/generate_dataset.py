"""Generate MRI-study training pools and randomized derivative-based AS bases.

The archives contain physical nodal D,G; the sampled prior and AS coordinates
are logarithmic. A fixed common training geometry and a prescribed synthetic
initial tumor are required. P2 state solves are restricted to parameter vertices
for interoperability with the existing nodal operator/GP interfaces.
"""
from pathlib import Path
import argparse
import logging
import numpy as np
from scipy.linalg import eigh
from invert_tumor_fe import (df, require_dolfin, Physics, TumorTrajectory,
                            JointPrior, PriorSettings, transpose, mask_values)
from mcmc_tumor_fe import PriorDraw, r_orthogonalize

LOG=logging.getLogger(__name__)
TARGETS=('u_T','u_T_minus_1','n_T')


def active_basis(gradients, prior, rank, energy, rng, block=64):
    """Randomized generalized eigensolve of empirical E[J^T J].

    Each gradient row is an adjoint action on a random Rademacher state probe.
    The resulting empirical information matrix uses no solution-value POD.
    Rank/energy are relative to the randomized Ritz spectrum, not a full trace.
    """
    n,d=gradients.shape
    k=min(d,n,rank+15)
    if k<1: raise ValueError('No active-subspace gradient observations.')
    omega=np.column_stack([prior.covariance(rng.standard_normal(d)) for _ in range(k)])
    Y=np.zeros((d,k))
    for i in range(0,n,block):
        g=np.asarray(gradients[i:i+block],dtype=float); Y+=g.T@(g@omega)/n
    Y=np.column_stack([prior.covariance(v) for v in Y.T]); Q=r_orthogonalize(Y,prior)
    B=np.zeros((Q.shape[1],Q.shape[1]))
    for i in range(0,n,block):
        g=np.asarray(gradients[i:i+block],dtype=float); x=g@Q; B+=x.T@x/n
    vals,U=eigh((B+B.T)/2); vals=vals[::-1]; U=U[:,::-1]
    keep=vals>max(vals[0],1e-300)*1e-12
    vals,U=vals[keep],U[:,keep]
    if not len(vals): raise ValueError('Degenerate derivative information.')
    r=min(rank,len(vals),int(np.searchsorted(np.cumsum(vals)/vals.sum(),energy))+1)
    V=Q@U[:,:r]; E=np.column_stack([prior.precision(v) for v in V.T]).T
    return E,V,vals[:r],float(vals[:r].sum()/vals.sum())


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--brain-mask',type=Path,required=True,help='Common training-domain mask; registered image in mm or spacing-adjusted pixels.')
    p.add_argument('--initial-mask',type=Path,required=True,help='Synthetic initial tumor, not the patient observation.')
    p.add_argument('--mesh',type=Path,help='Existing common mesh (mm)')
    p.add_argument('--output-dir',type=Path,default=Path('data'))
    p.add_argument('--resolution',type=int,default=64)
    p.add_argument('--pixel-spacing',type=float,nargs=2,default=(1.,1.),metavar=('SX','SY'))
    p.add_argument('--smoothing',type=float,default=2.5,help='Seed interface width in pixels (paper does not specify numeric value).')
    p.add_argument('--dt',type=float,default=1.); p.add_argument('--num-steps',type=int,default=240)
    p.add_argument('--state-degree',type=int,choices=(1,2),default=2)
    p.add_argument('--n-vbno',type=int,default=1024); p.add_argument('--n-pre',type=int,default=256)
    p.add_argument('--n-fit',type=int,default=256); p.add_argument('--n-test',type=int,default=100)
    p.add_argument('--n-error',type=int,default=512); p.add_argument('--seed',type=int,default=42)
    p.add_argument('--as-rank',type=int,default=25); p.add_argument('--as-energy',type=float,default=.99)
    p.add_argument('--as-probes',type=int,default=4,help='Random state probes per training trajectory and target (implementation choice).')
    p.add_argument('--skip-as',action='store_true',help='Only generate solutions; supply independent derivative-based AS files later.')
    p.add_argument('--cache-blocks',action='store_true',help='Cache time-step sparse factors during AS construction; high RAM.')
    a=p.parse_args(argv); require_dolfin()
    if min(a.n_vbno,a.n_pre,a.n_fit,a.n_test,a.n_error,a.as_rank,a.as_probes)<1 or a.n_pre+a.n_fit>a.n_vbno or min(a.pixel_spacing)<=0 or not 0<a.as_energy<=1:
        p.error('Invalid sample counts, basis, or spacing.')
    from tumor_model import mesh_from_brain_mask
    out=a.output_dir; out.mkdir(parents=True,exist_ok=True)
    if (out/'tumor_dataset_vbno.npz').exists(): raise FileExistsError('Choose a fresh data directory.')
    if a.mesh:
        mesh=df.Mesh()
        with df.XDMFFile(str(a.mesh)) as f: f.read(mesh)
    else: mesh=mesh_from_brain_mask(a.brain_mask,a.resolution,pixel_spacing=a.pixel_spacing)
    V=df.FunctionSpace(mesh,'CG',1); d=V.dim()
    u0,n0=mask_values(V,a.initial_mask,a.smoothing,pixel_spacing=a.pixel_spacing)
    physics=Physics(dt=a.dt,steps=a.num_steps,state_degree=a.state_degree)
    fwd=TumorTrajectory(V,u0,n0,physics,log_parameters=True)
    prior=JointPrior(V,PriorSettings(np.exp(-3.3),np.sqrt(.15),30.),PriorSettings(np.exp(-5.),np.sqrt(.1),20.),True)
    data=dict(dof_coordinates=V.tabulate_dof_coordinates().reshape(-1,2),mesh_coordinates=mesh.coordinates(),mesh_cells=mesh.cells(),vertex_to_dof=df.vertex_to_dof_map(V),dt=a.dt,num_steps=a.num_steps,formulation='phase_field',state_degree=a.state_degree,K=physics.K,H=physics.H,M=physics.M,R=physics.R,nutrient_boundary=.5,u_0=u0,n_0=n0,pixel_spacing=np.asarray(a.pixel_spacing),input_names=np.array(['D','G']),output_names=np.array(TARGETS))
    draw=PriorDraw(prior,data); rng=np.random.default_rng(a.seed); probes=np.random.default_rng(a.seed+1)
    N=a.n_vbno+a.n_test; m=np.empty((N,2,d)); y=np.empty((N,3,d))
    gradient_sizes=(a.n_vbno,a.n_pre,a.n_pre)
    grad={}
    if not a.skip_as:
        for target,size in zip(TARGETS,gradient_sizes):
            grad[target]=np.lib.format.open_memmap(out/f'gradients_{target}.npy',mode='w+',dtype=np.float64,shape=(size*a.as_probes,2*d))
    for i in range(N):
        log_m=prior.mean+draw(rng); m[i]=np.exp(log_m).reshape(2,d)
        t=fwd.forward(log_m); u,n,_=t[-1][fwd.obs_indices]; y[i]=np.stack((u,t[-2][fwd.obs_indices[0]],n))
        if not a.skip_as and i<a.n_vbno:
            cached=list(fwd.blocks(log_m,t)) if a.cache_blocks else None
            for j,target in enumerate(TARGETS):
                if i>=gradient_sizes[j]: continue
                terminal=-2 if target=='u_T_minus_1' else -1
                state_idx=fwd.obs_indices[1 if target=='n_T' else 0]
                for q in range(a.as_probes):
                    rhs=np.zeros(fwd.size); rhs[state_idx]=probes.choice([-1.,1.],size=d)
                    if cached is not None: blocks=reversed(cached if terminal==-1 else cached[:-1])
                    else: blocks=fwd.blocks(log_m,t if terminal==-1 else t[:-1],True)
                    grad[target][i*a.as_probes+q]=transpose(blocks,rhs,2*d)
            del cached
        LOG.info('Generated FE trajectory %d/%d',i+1,N)
    test=np.arange(a.n_vbno,N)
    groups={'vbno':np.arange(a.n_vbno),'pre':np.arange(a.n_pre),'final':np.arange(a.n_pre,a.n_pre+a.n_fit)}
    for label,idx in groups.items():
        ids=np.r_[idx,test]
        np.savez_compressed(out/f'tumor_dataset_{label}.npz',inputs=m[ids],outputs=y[ids],source_indices=ids,**data)
        if not a.skip_as:
            for target in TARGETS if label=='pre' else ('u_T',):
                g=grad[target][idx[0]*a.as_probes:(idx[-1]+1)*a.as_probes]
                E,B,ev,ret=active_basis(g,prior,a.as_rank,a.as_energy,probes)
                np.savez_compressed(out/f'basis_{label}_{target}.npz',input_encoder=E,input_decoder=B,input_mean=prior.mean,dof_coordinates=data['dof_coordinates'],training_indices=np.arange(len(idx)),log_inputs=True,eigenvalues=ev,retained_ritz_energy=ret,target=target)
    independent=np.random.default_rng(a.seed+2)
    pool=np.stack([np.exp(prior.mean+draw(independent)).reshape(2,d) for _ in range(a.n_error)])
    np.savez_compressed(out/'error_parameters.npz',inputs=pool,**data)
    with df.XDMFFile(mesh.mpi_comm(),str(out/'mesh.xdmf')) as f: f.write(mesh)
    for g in grad.values(): g.flush()
    LOG.info('Completed data generation: %s',out)

if __name__=='__main__':
    logging.basicConfig(level=logging.INFO,format='%(levelname)s: %(message)s'); main()
