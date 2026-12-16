"""Small numerical checks for the gpCN reference and marginalized likelihood."""
import numpy as np
import torch
from types import SimpleNamespace
from invert_tumor_fe import PriorSettings
from invert_tumor_surrogate import MeshPrior, SurrogateForward, FrozenGPMean
from train_tumor_bno import FFN, TumorSurrogate, get_param_layout
from train_tumor_gp import FunctionalSVGP, predict_field
from mcmc_tumor_fe import PriorDraw, LaplaceReference, build_reference, autocorrelation_time, run_chain
from mcmc_tumor_surrogate import MarginalLikelihood, MarginalMAP


def mesh():
    x=np.array([[0.,0.],[1.,0.],[0.,1.],[1.,1.]])
    return dict(dof_coordinates=x,mesh_coordinates=x,mesh_cells=np.array([[0,1,2],[1,3,2]]),vertex_to_dof=np.arange(4),u_MRI=np.full(4,.5))


def test_reference():
    data=mesh(); prior=MeshPrior(data,PriorSettings(1.,.2,1.),PriorSettings(1.,.3,1.),True)
    draw=PriorDraw(prior,data); rng=np.random.default_rng(5); R=np.column_stack([prior.precision(v) for v in np.eye(8)])
    C=np.linalg.inv(R); H=np.diag(np.arange(1,9.))
    p=SimpleNamespace(prior=prior,hessian_action=lambda m,s,v,c:H@v+R@v)
    a=SimpleNamespace(laplace_rank=8,oversampling=0,power_iterations=0)
    center=np.full(8,.1); ref,_=build_reference(p,center,None,draw,a,rng)
    np.testing.assert_allclose(ref.V.T@R@ref.V,np.eye(8),atol=1e-10)
    samples=np.array([ref.sample(rng) for _ in range(12000)])
    np.testing.assert_allclose(np.cov(samples.T),np.linalg.inv(R+H),atol=.002,rtol=.12)
    m=rng.normal(size=8)*.1; d=m-center
    phi=.5*m@H@m
    expected=phi+.5*m@R@m-.5*d@(R+H)@d
    np.testing.assert_allclose(ref.correction(m,phi)-ref.correction(center,.5*center@H@center),expected-(.5*center@(H+R)@center),atol=1e-10)
    assert 1<=autocorrelation_time(rng.normal(size=5000))<2
    assert np.isinf(autocorrelation_time(np.ones(100)))


def test_marginal_likelihood(tmp_path):
    torch.set_num_threads(1); torch.manual_seed(4); data=mesh(); x=data['dof_coordinates']
    net=FFN([8,5,4]).double(); w=torch.cat([p.detach().flatten() for p in net.parameters()])
    ck=dict(width=[8,5,4],state_dict=net.state_dict(),input_mean=torch.zeros(8,dtype=w.dtype),input_encoder=torch.eye(8,dtype=w.dtype),output_mean_shift=torch.full((4,),.5,dtype=w.dtype),output_decoder=torch.eye(4,dtype=w.dtype),log_inputs=True,n_dof=4,target='u_T',map_flat=w,parameter_layout=get_param_layout(net),hessian_eigenvectors=torch.eye(len(w),dtype=w.dtype)[:,:2],laplace_covariance_eigenvalues=torch.full((2,),.01,dtype=w.dtype),background_precision=100.)
    gp=FunctionalSVGP(torch.randn(5,8,dtype=w.dtype),torch.rand(5,2,dtype=w.dtype))
    with torch.no_grad(): gp.q_mean.copy_(torch.randn(5,dtype=w.dtype)); gp.q_raw[1,0]=.2
    gc=dict(transform=dict(encoder=np.eye(8),input_mean=np.zeros(8),factor=np.eye(8)),spatial_origin=np.zeros(2),spatial_scale=1.,output_scale=.1,dof_coordinates=x)
    prior=MeshPrior(data,PriorSettings(1.,.2,1.),PriorSettings(1.,.3,1.),True)
    for use_gp in (False,True):
        f=SurrogateForward(TumorSurrogate(ck),x,x,FrozenGPMean(gp,gc,x) if use_gp else None,True)
        like=MarginalLikelihood(f,ck,data['u_MRI'],.1,4,12,gp if use_gp else None,gc if use_gp else None)
        def dense(m):
            p=like.physical(m); c=like.coefficients(p); pred=c@like.decoder+like.shift
            cov=.01*torch.eye(4,dtype=w.dtype)
            if use_gp:
                mu,C=predict_field(gp,gc,p,full_covariance=True); pred=pred+mu; cov=cov+C
            L=torch.linalg.cholesky(cov); z=torch.linalg.solve_triangular(L,(pred-like.obs).T,upper=False)
            return -torch.logsumexp(-.5*z.square().sum(0)-L.diagonal().log().sum(),0)+np.log(4)
        m=torch.linspace(-.1,.1,8,dtype=w.dtype); m2=m+.03
        torch.testing.assert_close(like.loss(m)-like.loss(m2),dense(m)-dense(m2),atol=1e-9,rtol=1e-8)
        problem=MarginalMAP(like,prior); m=m.numpy(); v=np.arange(8.)/8; h=1e-5
        np.testing.assert_allclose(problem.gradient(m)@v,(problem.objective(m+h*v)[0]-problem.objective(m-h*v)[0])/(2*h),rtol=1e-6,atol=1e-7)
        np.testing.assert_allclose(problem.hessian_action(m,None,v),(problem.gradient(m+h*v)-problem.gradient(m-h*v))/(2*h),rtol=1e-5,atol=1e-6)
        a=SimpleNamespace(laplace_rank=3,oversampling=1,power_iterations=0,step_size=.2,burn_in=2,min_iterations=10,max_iterations=12,check_every=4,min_ess=2,tau_rtol=.2,mean_tol=.1,infiltration_threshold=.075)
        rng=np.random.default_rng(10); ref,_=build_reference(problem,m,None,PriorDraw(prior,data),a,rng)
        out=tmp_path/str(use_gp); metrics=run_chain(problem,ref,lambda v:like.evaluate(v,.075),data,a,out,rng)
        assert metrics['retained']==metrics['iterations']-2
        assert sum(len(np.load(p)['optimization_parameter']) for p in out.glob('chain_*.npz'))==metrics['retained']
