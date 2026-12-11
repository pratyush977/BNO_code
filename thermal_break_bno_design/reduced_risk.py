"""Reduced SAA objective and exact chain-rule Hessian; independent of the FE backend."""
import numpy as np
from scipy.special import expit
from myqoi_constraint import stress_chain
from risk import cvar, curvature_action, penalty


class ReducedRisk:
    """Fixed-SAA risk with exact FE adjoints and reduced Hessian actions.

    y is unconstrained; physical CG1 design coefficients z=sigmoid(y).
    Thresholds are eliminated by scalar CVaR minimizations.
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
        self.states=[]; raw=[]
        for m in self.samples:
            u,vals=self.p.forward(self.z,m); self.states.append(u); raw.append(vals)
        raw=np.array(raw); self.Q=raw[:,0]
        chain=np.array([stress_chain(I,self.args.exponent,self.args.threshold) for I in raw[:,1]])
        self.g,self.s1,self.s2=chain.T
        self.rQ,self.tQ,self.wQ,self.kQ=cvar(self.Q,self.args.alpha_Q,self.args.eps_Q)
        self.rg,self.tg,self.wg,self.kg=cvar(self.g,self.args.alpha_f,self.args.eps_g)
        self.pen,self.p1,self.p2=penalty(self.rg,self.rho)
        self.Kz=self.matvec(self.K,self.z)
        self.reg=0.5*self.args.beta*np.dot(self.z,self.Kz)
        self.value=self.rQ+self.pen+self.reg
        self.key=y.copy()

    def gradient(self,y):
        self.evaluate(y)
        if not self.has_grad:
            G,A=[],[]
            for m,u in zip(self.samples,self.states):
                g,a=self.p.gradients(self.z,m,u); G.append(g); A.append(a)
            self.G=np.array(G); self.adjs=A
            self.GQ=self.G[:,0,:]; self.GI=self.G[:,1,:]
            self.Gg=self.s1[:,None]*self.GI
            self.grad_g=self.wg@self.Gg
            self.gz=self.wQ@self.GQ+self.p1*self.grad_g+self.args.beta*self.Kz
            self.has_grad=True
        return self.d*self.gz

    def hessian(self,y,v):
        self.gradient(y)
        dz=self.d*v
        dQ=self.GQ@dz; dI=self.GI@dz; dg=self.Gg@dz
        hz=(curvature_action(self.kQ,dQ)@self.GQ
            + self.p1*(curvature_action(self.kg,dg)@self.Gg)
            + self.p2*np.dot(self.grad_g,dz)*self.grad_g
            + self.args.beta*self.matvec(self.K,dz))
        for i,(m,u,a) in enumerate(zip(self.samples,self.states,self.adjs)):
            HQ,HI=self.p.hessian_actions(self.z,m,u,a,dz)
            Hg=self.s1[i]*HI+self.s2[i]*dI[i]*self.GI[i]
            hz += self.wQ[i]*HQ+self.p1*self.wg[i]*Hg
        return self.d*hz+self.dd*v*self.gz

    def report(self):
        return dict(cost=float(self.value),cvar_Q=self.rQ,cvar_g=self.rg,
                    eta_Q=self.tQ,eta_g=self.tg,regularization=float(self.reg),
                    penalty=float(self.pen),rho=self.rho,mean_Q=float(self.Q.mean()),
                    mean_g=float(self.g.mean()),sample_failure_fraction=float(np.mean(self.g>0)),
                    z_min=float(self.z.min()),z_max=float(self.z.max()))


