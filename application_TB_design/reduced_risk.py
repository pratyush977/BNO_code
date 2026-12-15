"""Reduced risk objective and FE-based design derivatives.

Combines sample QoIs, adjoint gradients, exact Hessian actions, CVaR,
constraint penalties, and H1 regularization.
"""
import numpy as np
from scipy.special import expit
from qoi_constraint import stress_chain
from risk import cvar, penalty
from pathlib import Path


class ReducedRisk:
    """Fixed-SAA risk with exact FE adjoints and reduced Hessian actions.
    """
    def __init__(self,problem,samples,args):
        self.p,self.samples,self.args=problem,samples,args
        self.V=problem.V; self.rho=args.penalty
        import dolfin as df
        a,b=df.TrialFunction(self.V),df.TestFunction(self.V)
        dx=problem.model.dx
        self.K=df.assemble(df.inner(df.grad(a),df.grad(b))*dx)
        self.M=df.assemble(a*b*dx)
        self.key=None; self.has_grad=False
        self.cache_dir=getattr(args,'cache_dir',None)
        if self.cache_dir:
            root=Path(self.cache_dir); root.mkdir(parents=True,exist_ok=False)
            n=len(samples); nw=problem.W.dim(); nz=self.V.dim()
            self.state_cache=np.lib.format.open_memmap(root/'states.npy',mode='w+',dtype='float64',shape=(n,nw))
            self.adjoint_cache=np.lib.format.open_memmap(root/'adjoints.npy',mode='w+',dtype='float64',shape=(n,2,nw))
            self.gradient_cache=np.lib.format.open_memmap(root/'gradients.npy',mode='w+',dtype='float64',shape=(n,2,nz))

    def matvec(self,A,x):
        import dolfin as df
        v=df.Function(self.V).vector(); v.set_local(np.asarray(x,dtype=float)); v.apply("insert")
        out=v.copy(); A.mult(v,out)
        return out.get_local()

    def invalidate(self):
        self.key=None; self.has_grad=False

    def evaluate(self,y):
        if self.key is not None and np.array_equal(y,self.key): return
        self.invalidate()
        self.z=expit(y); self.d=self.z*expit(-y)
        self.dd=self.d*(1.-2.*self.z)
        self.states=self.state_cache if self.cache_dir else []; raw=[]
        for i,m in enumerate(self.samples):
            u,vals=self.p.forward(self.z,m)
            if self.cache_dir: self.states[i]=u
            else: self.states.append(u)
            raw.append(vals)
        raw=np.array(raw); self.Q=raw[:,0]
        chain=np.array([stress_chain(I,self.args.exponent,self.args.threshold) for I in raw[:,1]])
        self.g,self.s1,self.s2=chain.T
        self.rQ,self.tQ,self.wQ,self.kQ=cvar(self.Q,self.args.alpha_Q,self.args.eps_Q)
        self.rg,self.tg,self.wg,self.kg=cvar(self.g,self.args.alpha_f,self.args.eps_g)
        self.pen,self.p1,self.p2=penalty(self.rg,self.rho)
        self.Kz=self.matvec(self.K,self.z)
        self.reg=self.args.beta*np.dot(self.z,self.Kz)
        self.value=self.rQ+self.pen+self.reg
        self.key=y.copy()

    def gradient(self,y):
        self.evaluate(y)
        if not self.has_grad:
            self.G=self.gradient_cache if self.cache_dir else []
            self.adjs=self.adjoint_cache if self.cache_dir else []
            self.grad_g=np.zeros_like(self.z); self.gz=2*self.args.beta*self.Kz.copy()
            for i,(m,u) in enumerate(zip(self.samples,self.states)):
                g,a=self.p.gradients(self.z,m,u)
                if self.cache_dir: self.G[i]=g; self.adjs[i]=a
                else: self.G.append(g); self.adjs.append(a)
                gg=self.s1[i]*g[1]
                self.grad_g+=self.wg[i]*gg
                self.gz+=self.wQ[i]*g[0]+self.p1*self.wg[i]*gg
            self.has_grad=True
        return self.d*self.gz

    def hessian(self,y,v):
        self.gradient(y)
        dz=self.d*v
        hz=self.p2*np.dot(self.grad_g,dz)*self.grad_g+2*self.args.beta*self.matvec(self.K,dz)
        sums=np.zeros((2,len(dz))); directions=np.zeros(2)
        for i,(m,u,a) in enumerate(zip(self.samples,self.states,self.adjs)):
            GQ,GI=self.G[i]; Gg=self.s1[i]*GI
            HQ,HI=self.p.hessian_actions(self.z,m,u,a,dz)
            Hg=self.s1[i]*HI+self.s2[i]*np.dot(GI,dz)*GI
            hz+=self.wQ[i]*HQ+self.p1*self.wg[i]*Hg
            for j,(k,grad,weight) in enumerate(((self.kQ[i],GQ,1.),(self.kg[i],Gg,self.p1))):
                directional=np.dot(grad,dz); hz+=weight*k*directional*grad
                sums[j]+=k*grad; directions[j]+=k*directional
        for j,(total,weight) in enumerate(((self.kQ.sum(),1.),(self.kg.sum(),self.p1))):
            if total>np.finfo(float).tiny: hz-=weight*directions[j]/total*sums[j]
        return self.d*hz+self.dd*v*self.gz

    def report(self):
        return dict(cost=float(self.value),cvar_Q=self.rQ,cvar_g=self.rg,
                    eta_Q=self.tQ,eta_g=self.tg,regularization=float(self.reg),
                    penalty=float(self.pen),rho=self.rho,mean_Q=float(self.Q.mean()),
                    mean_g=float(self.g.mean()),sample_failure_fraction=float(np.mean(self.g>0)),
                    z_min=float(self.z.min()),z_max=float(self.z.max()))


