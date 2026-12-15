"""Shared reduced-space design model and derivative verification.

Connects either FE or surrogate risk evaluations to the Newton–CG solver.
The optimizer interface is kept separate from the physical forward models.
"""
from __future__ import annotations

import math
from types import SimpleNamespace

import dolfin as df
import hippylib as hp
import numpy as np

from mixture_model import set_vector


class ReducedModel:
    """Expose the reduced design objective to a Newton–CG solver.

    The risk object evaluates the fully reduced objective, gradient and
    Hessian actions. State and adjoint slots in the solver interface are
    therefore zero placeholders; no additional PDE solve is performed here.
    The Helmholtz operator serves only as a preconditioner.
    """
    def __init__(self,risk,args):
        self.risk=risk; self.V=risk.V
        # Helmholtz operator used ONLY as an SPD preconditioner.
        R=risk.M.copy(); R.axpy(args.filter_radius**2,risk.K,True)
        self.prior=SimpleNamespace(R=R)
        self.prec=df.LUSolver(risk.p.model.cfg['linear_solver']); self.prec.set_operator(R)
        self.gauss_newton_approx=False
        self.base=None

    def generate_vector(self,component='ALL'):
        if component=='ALL': return [self.generate_vector(i) for i in range(3)]
        return df.Function(self.V).vector()

    def init_parameter(self,x): self.prior.R.init_vector(x,0)
    def Rsolver(self): return self.prec
    def solveFwd(self,out,x): out.zero()
    def solveAdj(self,out,x):
        out.zero(); self.risk.gradient(x[hp.PARAMETER].get_local())
    def cost(self,x):
        self.risk.evaluate(x[hp.PARAMETER].get_local())
        return self.risk.value,self.risk.reg,self.risk.value-self.risk.reg
    def evalGradientParameter(self,x,out,misfit_only=False):
        if misfit_only: raise NotImplementedError('Only complete reduced derivatives are exposed.')
        g=self.risk.gradient(x[hp.PARAMETER].get_local()); set_vector(out,g)
        # L2 dual norm, using mass matrix inverse (not filtered gradient).
        if not hasattr(self,'mass_solver'):
            self.mass_solver=df.LUSolver(self.risk.p.model.cfg['linear_solver'])
            self.mass_solver.set_operator(self.risk.M)
        riesz=out.copy(); self.mass_solver.solve(riesz,out)
        return math.sqrt(max(0.,out.inner(riesz)))
    def setPointForHessianEvaluations(self,x,gauss_newton_approx=False):
        if gauss_newton_approx: raise ValueError('Set GN_iter=0 for exact reduced Hessian.')
        self.base=x[hp.PARAMETER].get_local().copy(); self.risk.gradient(self.base)
    def applyWmm(self,dm,out): set_vector(out,self.risk.hessian(self.base,dm.get_local()))
    def applyC(self,dm,out): out.zero()
    def applyCt(self,dp,out): out.zero()
    def applyWuu(self,du,out): out.zero()
    def applyWum(self,dm,out): out.zero()
    def applyWmu(self,du,out): out.zero()
    def solveFwdIncremental(self,out,rhs): out.zero()
    def solveAdjIncremental(self,out,rhs): out.zero()
    def applyR(self,dm,out): out.zero()  # H1 already included in applyWmm.


def verify_derivatives(risk,y):
    """Compare reduced gradient and Hessian actions with central differences."""
    rng=np.random.default_rng(19); v=rng.normal(size=y.size); v/=np.linalg.norm(v)
    g=risk.gradient(y).copy(); Hv=risk.hessian(y,v)
    rows=[]
    for h in (1e-2,1e-3,1e-4,1e-5):
        gp=risk.gradient(y+h*v).copy(); fp=risk.value
        gm=risk.gradient(y-h*v).copy(); fm=risk.value
        rows.append(dict(step=h,gradient_abs_error=float(abs((fp-fm)/(2*h)-g@v)),
                         hessian_relative_error=float(np.linalg.norm((gp-gm)/(2*h)-Hv)/max(np.linalg.norm(Hv),1e-15))))
    risk.evaluate(y)
    return rows
