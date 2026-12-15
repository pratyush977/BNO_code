"""Small numerical regression tests; no mesh, DOLFIN or optimizer installation needed."""
import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest
import numpy as np
import torch
from scipy.special import expit
from bno_train import Normalizer, FlatNetwork, LatentResNet, LRSFNConfig
from nodal_likelihood import NodalData, NodalObjective, fit_evidence
from qoi_constraint import stress_chain
from risk import cvar, curvature_action
from torch_postprocess import TetraPostprocessor
from train_gp_inadequacy import SparseVariationalGP
from validate_designs import tail_statistics

class Tests(unittest.TestCase):
    def test_sigmoid_and_qois(self):
        x=np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]])
        c={'K':[.5,.025,.066],'E_s':.7348453608247422e6,'nu_s':.36082474226804123,'E_f':9.985598335067637e6,'nu_f':.30020811654526536,'solid_share':.5,'phi_min':.1,'phi_max':.9}
        P=TetraPostprocessor(x,[[0,1,2,3]],c,exponent=6,rule='duffy',recompute=False)
        t=lambda a:torch.tensor(a,dtype=torch.float64)
        z=t([0.,.5,1.,.5]); m=t([0.,0.,0.,0.]); torch.testing.assert_close(P.fraction(z,m),t([.1,.5,.9,.5]))
        z=torch.full((4,),.5,dtype=torch.float64,requires_grad=True); phi=P.fraction(z,m)
        temps=t(np.repeat(x[:,2,None],3,axis=1)); us=t(x)*0.; uf=t(x)*0.; uf[:,0]=t(x[:,0])*.1
        q,I=P(z,m,phi,temps,us,uf)
        self.assertAlmostEqual(float(q),((.25*.5+.25*.025+.5*.066)**2)/6,places=12)
        self.assertAlmostEqual(float(I),(.768)**6,places=10)
        self.assertAlmostEqual(stress_chain(float(I),6,3.9)[0],.768-3.9,places=9)
        g=torch.autograd.grad(q,z,create_graph=True)[0]
        h=torch.autograd.grad(g.sum(),z)[0]; self.assertTrue(torch.isfinite(h).all())
    def test_cvar(self):
        x=np.array([1.,2.,3.,4.]); v=np.array([.2,-.5,.4,.1]); e=1e-5
        _,_,w,k=cvar(x,.8,.1)
        np.testing.assert_allclose(curvature_action(k,v),(cvar(x+e*v,.8,.1)[2]-cvar(x-e*v,.8,.1)[2])/(2*e),atol=1e-8)
        self.assertAlmostEqual(tail_statistics(np.arange(1,101),.95)['CVaR'],98.)
    def test_kernel(self):
        x=torch.tensor([[0.,0.,0.,0.,0.],[1.,2.,.1,.2,.3]],dtype=torch.float64)
        gp=SparseVariationalGP(x,2)
        r=np.sqrt(5)*float(torch.linalg.norm((x[0,2:]-x[1,2:])/gp.lx)); d2=float(((x[0,:2]-x[1,:2])/gp.lm).square().sum())
        self.assertAlmostEqual(float(gp.kernel(x,x)[0,1]),float(gp.signal)*np.exp(-.5*d2-r)*(1+r+r*r/3),places=12)
    def test_nodal_quadratic_and_evidence(self):
        torch.manual_seed(2); dtype=torch.float64
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp); X=torch.tensor([[0.],[1.]],dtype=dtype); D=np.array([[1.,0.],[0.,1.],[1.,1.]])
            truth=np.array([[1.,2.,4.],[3.,1.,5.]])
            np.save(p/'p_train_full.npy',truth)
            np.savez(p/'basis.npz',p_mean=np.zeros(3),p_decoder=D,p_encoder=np.linalg.pinv(D),p_mixed_dofs=np.arange(3),constrained_mixed_dofs=np.array([],dtype=int))
            ynorm=Normalizer(torch.zeros(2,dtype=dtype),torch.ones(2,dtype=dtype))
            z=torch.tensor([[.2,.1],[.4,.7]],dtype=dtype)
            class MockGP:
                def field_moments(self,*args,**kwargs):
                    return {'mean':torch.tensor([.1,.2,.3],dtype=dtype),'diagonal':torch.tensor([.03,.04,.05],dtype=dtype),'factors':[(torch.arange(3),torch.tensor([[.1],[.2],[.3]],dtype=dtype))]}
            for gp in (None,MockGP()):
                nd=NodalData(p/'basis.npz',p,{'p':[0,2]},X,ynorm,gp)
                H,ld=nd.statistics([.3]); v=torch.cat([z,-torch.ones((2,1),dtype=dtype)],1)
                value=.5*torch.einsum('ni,nij,nj->',v,H[0],v)
                s=nd.scales['p']; C=np.eye(3)*(.3*s)**2; mu=np.zeros(3)
                if gp is not None:
                    C+=np.diag([.03,.04,.05])+np.outer([.1,.2,.3],[.1,.2,.3]); mu=np.array([.1,.2,.3])
                R=z.numpy()@D.T+mu-truth
                self.assertAlmostEqual(float(value),.5*np.einsum('ni,ij,nj->',R,np.linalg.inv(C),R),places=9)
                self.assertAlmostEqual(float(ld[0]),2*np.linalg.slogdet(C/s**2)[1],places=9)
            network=FlatNetwork(LatentResNet(1,2,3,0).to(dtype=dtype)); args=SimpleNamespace(noise_std=.3,evidence_steps=1,evidence_draws=4,prior_precision=1/.3**2,laplace_rank=2,oversample=1,power=0,precision_floor_ratio=.01,laplace_policy='floor')
            nd=NodalData(p/'basis.npz',p,{'p':[0,2]},X,ynorm)
            result=fit_evidence(network,X,nd,args,LRSFNConfig(max_iter=3,rank=2,oversample=1,power=0),torch.Generator().manual_seed(2))
            self.assertTrue(torch.isfinite(result[0]).all()); self.assertTrue(result[-1])

if __name__=='__main__': unittest.main()
