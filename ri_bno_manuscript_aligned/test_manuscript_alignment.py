"""Small numerical tests of revised training and inversion utilities."""
import numpy as np
import torch
import pytest
from bayesian_training import gaussian_statistics,mass_pod
from train_tumor_gp import FunctionalSVGP,predict_field,assemble_cg1_grams
from train_ri_bno import GPProjection
from invert_tumor_surrogate import FrozenGPMean,MeshPrior
from invert_tumor_fe import PriorSettings,truncated_cg
from generate_dataset import active_basis
from test_gpcn import mesh


def test_full_nodal_gaussian():
    torch.manual_seed(7); torch.set_num_threads(1)
    dtype=torch.float64; data=mesh(); x=data['dof_coordinates']
    gp=FunctionalSVGP(torch.randn(5,8,dtype=dtype),torch.rand(5,2,dtype=dtype))
    with torch.no_grad(): gp.q_mean.copy_(torch.randn(5,dtype=dtype)); gp.q_raw[1,0]=.2
    gc=dict(transform=dict(encoder=np.eye(8),input_mean=np.zeros(8),factor=np.eye(8),log_inputs=True),spatial_origin=np.zeros(2),spatial_scale=1.,output_scale=.1,dof_coordinates=x)
    projection=GPProjection(gp,gc,x,2); p=torch.exp(torch.randn(3,8,dtype=dtype)*.1)
    decoder=torch.randn(2,4,dtype=dtype); z=torch.randn(3,4,dtype=dtype); c=torch.randn(3,2,dtype=dtype); std=.1
    for proj in (None,projection):
        y,L,const=gaussian_statistics(decoder,z,std,proj,p)
        r=torch.linalg.solve_triangular(L,(c-y).unsqueeze(-1),upper=False)
        approx=.5*r.square().sum((1,2))+const
        direct=[]
        for i in range(len(z)):
            cov=std**2*torch.eye(4,dtype=dtype)
            if proj is not None:
                mu,K=predict_field(gp,gc,p[i],full_covariance=True); cov+=K
                torch.testing.assert_close(FrozenGPMean(gp,gc,x)(p[i]),mu,atol=1e-10,rtol=1e-9)
                torch.testing.assert_close(projection.mean(p[i:i+1])[0],mu,atol=1e-10,rtol=1e-9)
            rv=c[i]@decoder-z[i]; direct.append(.5*(rv@torch.linalg.solve(cov,rv)+torch.linalg.slogdet(cov).logabsdet+4*np.log(2*np.pi)))
        torch.testing.assert_close(approx,torch.stack(direct),atol=1e-9,rtol=1e-9)


def test_mass_pod_and_active_subspace():
    data=mesh(); rng=np.random.default_rng(5); snapshots=rng.normal(size=(12,4))
    _,E,B,_=mass_pod(snapshots,3,1.,data); M,_,_=assemble_cg1_grams(data)
    np.testing.assert_allclose(B@M@B.T,np.eye(3),atol=1e-12)
    np.testing.assert_allclose(E@B.T,np.eye(3),atol=1e-12)
    prior=MeshPrior(data,PriorSettings(1.,.2,1.),PriorSettings(1.,.3,1.),True)
    gradients=rng.normal(size=(20,8)); E,B,lam,_=active_basis(gradients,prior,3,1.,rng)
    R=np.column_stack([prior.precision(v) for v in np.eye(8)]); H=gradients.T@gradients/20
    np.testing.assert_allclose(E@B,np.eye(3),atol=1e-10)
    np.testing.assert_allclose(H@B,R@B@np.diag(lam),atol=1e-9)


def test_truncated_newton():
    H=np.diag([2.,3.]); b=np.array([1.,2.]); p=np.eye(2)
    x,_=truncated_cg(H,b,p,1e-12,10); np.testing.assert_allclose(x,np.linalg.solve(H,b))
    x,_=truncated_cg(-H,b,p,1e-12,10); assert b@x>0


def test_fe_p2_exact_hessian():
    df=pytest.importorskip('dolfin')
    from invert_tumor_fe import Physics,TumorTrajectory,JointPrior,MAPProblem
    V=df.FunctionSpace(df.UnitSquareMesh(2,2),'CG',1); d=V.dim(); x=V.tabulate_dof_coordinates()
    u0=.1+.2*x[:,0]; n0=np.full(d,.5)
    f=TumorTrajectory(V,u0,n0,Physics(dt=.01,steps=2,state_degree=2),log_parameters=True)
    prior=JointPrior(V,PriorSettings(.1,.2,1.),PriorSettings(.1,.2,1.),True)
    p=MAPProblem(f,prior,np.full(d,.2),.1); m=prior.mean.copy(); v=np.random.default_rng(6).normal(size=2*d); v/=np.linalg.norm(v)
    t=p.objective(m)[3]; h=1e-5
    tp=p.objective(m+h*v)[3]; tm=p.objective(m-h*v)[3]
    np.testing.assert_allclose(p.hessian_action(m,t,v),(p.gradient(m+h*v,tp)-p.gradient(m-h*v,tm))/(2*h),rtol=1e-4,atol=1e-5)
