"""Dependency-light regression tests (no DOLFIN, FIAT or hIPPYlib required)."""
import unittest
from types import SimpleNamespace
import numpy as np
import torch
from scipy.special import expit
from torch_postprocess import TetraPostprocessor, tetra_geometry, tetra_quadrature
from gp_mean import GPMeanCorrection
from train_gp_inadequacy import SparseVariationalGP, FIELDS, components, key
from surrogate_risk import SurrogateRisk
from risk import cvar, penalty
from myqoi_constraint import stress_chain

DT = torch.float64
CFG = dict(phi_min=.1,phi_max=.9,solid_share=.5,K=[.477,.085,.121],E_s=.1,E_f=10.,nu_s=.3,nu_f=.3)
X = np.array([[0,0,0],[1,0,0],[0,1,0],[0,0,1],[1,1,1]],float)
CELLS = np.array([[0,1,2,3],[1,3,2,4]])


class PostprocessingTests(unittest.TestCase):
    def test_geometry_and_quadrature(self):
        grad,det = tetra_geometry(X,CELLS)
        for i,c in enumerate(CELLS):
            np.testing.assert_allclose(X[c].T@grad[i],np.eye(3),atol=1e-14)
            np.testing.assert_allclose(grad[i].sum(0),0,atol=1e-14)
        bary,w = tetra_quadrature(6,'duffy')
        np.testing.assert_allclose(w@bary,np.full(4,1/24),atol=1e-14)
        np.testing.assert_allclose(w@bary**2,np.full(4,1/60),atol=1e-14)
        self.assertAlmostEqual(float(det.sum()/6),.5)

    def test_affine_fields(self):
        x = torch.tensor(X,dtype=DT)
        z = torch.full((len(x),),.5,dtype=DT)
        m = torch.zeros_like(z)
        post = TetraPostprocessor(X,CELLS,CFG,rule='duffy',degree=6)
        phi = post.fraction(z,m)
        ts = x[:,2,None]*torch.tensor([1.,2.,3.],dtype=DT)
        us = torch.zeros_like(x); uf = x*torch.tensor([1.,0.,0.],dtype=DT)
        q = -.25*CFG['K'][0]-.25*CFG['K'][1]*2-.5*CFG['K'][2]*3
        stress = .5*CFG['E_f']/(1+CFG['nu_f'])
        result = post(z,m,phi,ts,us,uf)
        np.testing.assert_allclose(result.numpy(),[.5*q*q,.5*stress*stress],rtol=1e-12)

    def test_autograd_and_checkpoint(self):
        torch.manual_seed(4)
        x = torch.tensor(X,dtype=DT)
        A = torch.randn(5,5,dtype=DT)*.2
        v = torch.randn(5,dtype=DT); v/=v.norm()
        z0 = torch.linspace(.2,.8,5,dtype=DT)
        for mode in ('symbolic','nodal'):
            for exponent in (2,6):
                post = TetraPostprocessor(X,CELLS,CFG,rule='duffy',degree=6,chunk=1,
                        exponent=exponent,material_quadrature=mode,recompute=True)
                def objective(z):
                    m = .1*torch.ones_like(z); p = post.fraction(z,m)
                    t = torch.tanh(A@p)
                    temperatures = x*t[:,None]
                    return post(z,m,p,temperatures,.01*x*t[:,None],.02*x*t[:,None]).sum()
                def grad(z):
                    z = z.detach().requires_grad_(True)
                    return torch.autograd.grad(objective(z),z)[0]
                z = z0.clone().requires_grad_(True)
                g, = torch.autograd.grad(objective(z),z,create_graph=True)
                hv, = torch.autograd.grad(g@v,z)
                h = 1e-4
                torch.testing.assert_close(g@v,(objective(z0+h*v)-objective(z0-h*v))/(2*h),atol=1e-8,rtol=1e-5)
                torch.testing.assert_close(hv,(grad(z0+h*v)-grad(z0-h*v))/(2*h),atol=1e-8,rtol=1e-4)


class GPTests(unittest.TestCase):
    def test_separable_mean_and_second_derivative(self):
        torch.manual_seed(2)
        n_as=2; n=5
        gp=SimpleNamespace(device=torch.device('cpu'),dtype=DT,models={},layout={})
        for field in FIELDS:
            count=3*n if field in ('u_s','u_f') else n
            gp.layout[f'{field}_components']=np.repeat(np.arange(count//n),n)
            gp.layout[f'{field}_dof_coordinates']=np.tile(X,(count//n,1))
            for c in components(field):
                net=SparseVariationalGP(torch.randn(4,n_as+3,dtype=DT),n_as)
                with torch.no_grad(): net.a.copy_(torch.randn(4,dtype=DT))
                net.requires_grad_(False)
                norm=dict(z_mean=torch.tensor([.1,-.2],dtype=DT),z_scale=torch.tensor([.7,1.4],dtype=DT),
                        x_mean=torch.zeros(3,dtype=DT),x_scale=torch.ones(3,dtype=DT),y_scale=torch.tensor(.6,dtype=DT),y_mean=torch.tensor(.1,dtype=DT))
                ids=torch.arange(c*n,(c+1)*n-1)
                gp.models[key(field,c)]=dict(kind='svgp',gp=net,norm=norm,ids=ids)
        model=GPMeanCorrection(gp,chunk=2)
        cached=GPMeanCorrection(gp,chunk=2,cache_spatial=True)
        z=torch.tensor([.4,.5],dtype=DT,requires_grad=True)
        vals=model(z)
        for field in FIELDS:
            expect=torch.zeros_like(vals[field])
            for c in components(field):
                p=gp.models[key(field,c)]; norm=p['norm']; net=p['gp']; ids=p['ids']
                xx=torch.tensor(gp.layout[f'{field}_dof_coordinates'][ids.numpy()],dtype=DT)
                zz=((z.detach()-norm['z_mean'])/norm['z_scale']).expand(len(ids),-1)
                mu,*_=net.features(torch.cat((zz,xx),dim=1))
                expect[ids]=mu*norm['y_scale']+norm['y_mean']
            torch.testing.assert_close(vals[field],expect,rtol=1e-10,atol=1e-10)
            torch.testing.assert_close(vals[field],cached.field(field,z))
        def loss(t): return sum(a.square().sum() for a in model(t).values())
        def grad(t): return torch.autograd.grad(loss(t),t,create_graph=True)[0]
        v=torch.tensor([.3,-.4],dtype=DT); hv=torch.autograd.grad(grad(z)@v,z)[0]
        h=1e-4
        torch.testing.assert_close(hv,(grad(z+h*v)-grad(z-h*v))/(2*h),rtol=1e-5,atol=1e-8)


class FakeProblem:
    def qois(self,z,s):
        a=z+s; return np.array([np.sum(a**2),np.sum((a+.3)**4)])
    def forward(self,z,s): return None,self.qois(z,s)
    def derivatives(self,z,s,v=None):
        a=z+s; G=np.stack((2*a,4*(a+.3)**3))
        if v is None:return G
        return G,np.stack((2*v,12*(a+.3)**2*v))


class TestRisk(SurrogateRisk):
    def __init__(self,threshold):
        self.p=FakeProblem();self.samples=np.array([[.1,.2],[-.2,.3],[.1,-.4]])
        self.args=SimpleNamespace(exponent=2,threshold=threshold,alpha_Q=.7,alpha_f=.8,eps_Q=.1,eps_g=.1,beta=.03)
        self.rho=2.;self.K=np.array([[1.,-1.],[-1.,1.]])
        self.key=None;self.has_grad=False
    def matvec(self,A,x):return A@x


class RiskTests(unittest.TestCase):
    def test_full_risk_chain_rule(self):
        y=np.array([.2,-.4]); v=np.array([.4,.6]); h=1e-4
        for threshold in (.1,10.):
            r=TestRisk(threshold)
            g=r.gradient(y).copy(); hv=r.hessian(y,v)
            gp=r.gradient(y+h*v).copy(); fp=r.value
            gm=r.gradient(y-h*v).copy(); fm=r.value
            np.testing.assert_allclose(g@v,(fp-fm)/(2*h),rtol=1e-6,atol=1e-8)
            np.testing.assert_allclose(hv,(gp-gm)/(2*h),rtol=1e-6,atol=1e-8)


if __name__=='__main__':
    torch.set_num_threads(1)
    unittest.main(verbosity=2)
