"""FE-only thermal-break design with hIPPYlib reduced-space Newton-CG.

Legacy DOLFIN 2019.1 and hIPPYlib 3.1 API; serial. See README for the
risk formulation, the exact reduced Hessian and memory considerations.
"""
from __future__ import annotations

import argparse
import json
import logging
import math
from pathlib import Path
from types import SimpleNamespace

import dolfin as df
import hippylib as hp
import numpy as np
from scipy.special import expit, logit

from mixture_model import MixtureModel, FIELDS, settings, load_mesh, set_vector
from myqoi import thermal_form
from myqoi_constraint import stress_power_form
from reduced_risk import ReducedRisk

LOG = logging.getLogger(__name__)


class TractionModel(MixtureModel):
    """Optional original traction loading from the supplied FE driver."""
    def _make_boundary_conditions(self):
        bcs = []
        for i in (4,5):
            bcs.append(df.DirichletBC(self.W.sub(i), df.Constant((0.,0.,0.)), self.markers,2))
            for marker in (3,4):
                bcs.append(df.DirichletBC(self.W.sub(i).sub(0),df.Constant(0.),self.markers,marker))
        return bcs, list(bcs)

    def residual(self,u,m,v):
        R = super().residual(u,m,v)
        _,_,_,_,vs,vf = df.split(v)
        load = 0.5*(vs+vf)
        normal = df.FacetNormal(self.mesh)
        return (R + 3.26*df.dot(normal,load)*(self.ds(5)+self.ds(7))
                + 0.978*df.dot(normal,load)*self.ds(6))


def sample_prior(V, args):
    """Source Matérn calibration convention (ndim=2) or optional 3D."""
    nu = 2.-0.5*args.prior_dim
    kappa = math.sqrt(8*nu)/args.corr_len
    gamma = math.sqrt(math.gamma(nu))/( (4*math.pi)**(args.prior_dim/4)*kappa**nu*args.std )
    delta = gamma*kappa*kappa
    theta = df.Constant(((1.,0.,0.),(0.,args.anisotropy,0.),(0.,0.,args.anisotropy)))
    prior = hp.BiLaplacianPrior(V,gamma,delta,Theta=theta,robin_bc=args.robin_bc)
    rng = hp.Random(seed=args.seed)
    samples = np.empty((args.n_samples,V.dim()))
    noise = df.Vector(prior.R.mpi_comm()); prior.init_vector(noise,'noise')
    m = df.Vector(prior.R.mpi_comm()); prior.init_vector(m,0)
    for i in range(args.n_samples):
        rng.normal(1.,noise); prior.sample(noise,m)
        samples[i] = m.get_local()
    return samples, dict(gamma=gamma,delta=delta)


def assign(v,a):
    set_vector(v,np.asarray(a,dtype=float))


def overwrite(v,w):
    v.zero(); v.axpy(1.,w)


class SampleProblem:
    """One reusable FE workspace; derivatives are partials at fixed GRF."""
    def __init__(self, model, args):
        self.model, self.args = model,args
        self.V,self.W = model.Vm,model.W
        self.u = df.Function(self.W); self.z = df.Function(self.V); self.m = df.Function(self.V)
        self.du = df.Function(self.W); self.dz = df.Function(self.V)
        self.a = df.Function(self.W)
        self.vu,self.vz = df.TestFunction(self.W),df.TestFunction(self.V)
        self.tu,self.tz = df.TrialFunction(self.W),df.TrialFunction(self.V)
        # Preserve original symbolic (quadrature-point) design/uncertainty map.
        lo,hi = float(logit(model.cfg['phi_min'])),float(logit(model.cfg['phi_max']))
        phi = 1./(1.+df.exp(-(lo+(1.-self.z)*(hi-lo)+self.m)))
        self.phi = phi
        self.F = model.residual(self.u,phi,self.vu)
        self.A = df.derivative(self.F,self.u,self.tu)
        self.AT = df.adjoint(self.A)
        self.B = df.derivative(self.F,self.z,self.tz)
        self.BT = df.adjoint(self.B)
        self.forms = [thermal_form(model,self.u,phi),stress_power_form(model,self.u,phi,args.exponent)]
        self.Ls = []
        for J in self.forms:
            L = J + model.residual(self.u,phi,self.a)
            Lu,Lz = df.derivative(L,self.u,self.vu),df.derivative(L,self.z,self.vz)
            self.Ls.append((Lz, df.derivative(Lu,self.u,self.du)+df.derivative(Lu,self.z,self.dz),
                            df.derivative(Lz,self.u,self.du)+df.derivative(Lz,self.z,self.dz)))
        self.ju = [df.derivative(J,self.u,self.vu) for J in self.forms]
        self.problem = df.NonlinearVariationalProblem(self.F,self.u,model.bcs,self.A)
        self.solver = df.NonlinearVariationalSolver(self.problem)
        p = self.solver.parameters['newton_solver']; c=model.cfg
        p['linear_solver']=c['linear_solver']; p['relative_tolerance']=c['newton_rtol']
        p['absolute_tolerance']=c['newton_atol']; p['maximum_iterations']=c['newton_maxiter']
        p['error_on_nonconvergence']=True
        self.initial = np.zeros(self.W.dim())
        for i in range(3):
            zz=model.spaces[i].tabulate_dof_coordinates().reshape(-1,3)[:,2]
            self.initial[model.maps[i]]=c['theta_hot']+(c['theta_cold']-c['theta_hot'])*zz/0.5

    def load(self,z,m,u=None):
        assign(self.z.vector(),z); assign(self.m.vector(),m)
        assign(self.u.vector(),self.initial if u is None else u)
        for bc in self.model.bcs: bc.apply(self.u.vector())

    def forward(self,z,m):
        self.load(z,m)
        self.solver.solve()
        u=self.u.vector().get_local()
        vals=np.array([df.assemble(J) for J in self.forms])
        if not np.isfinite(u).all() or not np.isfinite(vals).all():
            raise RuntimeError('Nonfinite FE solution or QoI.')
        return u,vals

    def linear_solver(self,form):
        A=df.assemble(form)
        for bc in self.model.homogeneous_bcs: bc.apply(A)
        solver=df.LUSolver(self.model.cfg['linear_solver']); solver.set_operator(A)
        return solver

    def solve_linear(self,solver,rhs):
        for bc in self.model.homogeneous_bcs: bc.apply(rhs)
        out=df.Function(self.W).vector()
        solver.solve(out,rhs)
        if not np.isfinite(out.get_local()).all(): raise RuntimeError('Nonfinite linear solve.')
        return out

    def gradients(self,z,m,u):
        self.load(z,m,u)
        adj_solver=self.linear_solver(self.AT)
        grads,adjs=[],[]
        for Ju,(Lz,_,_) in zip(self.ju,self.Ls):
            rhs=df.assemble(Ju); rhs *= -1.
            a=self.solve_linear(adj_solver,rhs)
            overwrite(self.a.vector(),a)
            grads.append(df.assemble(Lz).get_local()); adjs.append(a.get_local())
        return np.array(grads),np.array(adjs)

    def hessian_actions(self,z,m,u,adjs,dz):
        """Exact reduced Hessian actions of Q and stress-power integral.

        One incremental state solve and two incremental adjoint solves.
        """
        self.load(z,m,u); assign(self.dz.vector(),dz)
        B=df.assemble(self.B); rhs=df.Function(self.W).vector()
        B.mult(self.dz.vector(),rhs); rhs *= -1.
        du=self.solve_linear(self.linear_solver(self.A),rhs)
        overwrite(self.du.vector(),du)
        adj_solver=self.linear_solver(self.AT)
        BT=df.assemble(self.BT)
        out=[]
        for a,(_,dLu,dLz) in zip(adjs,self.Ls):
            assign(self.a.vector(),a)
            rhs=df.assemble(dLu); rhs *= -1.
            da=self.solve_linear(adj_solver,rhs)
            h=df.assemble(dLz); tmp=df.Function(self.V).vector()
            BT.mult(da,tmp); h.axpy(1.,tmp)
            out.append(h.get_local())
        return np.array(out)


class HippyReducedModel:
    """Adapter for hIPPYlib 3.1 ReducedSpaceNewtonCG.

    The FE state and adjoints are eliminated sample by sample in ReducedRisk.
    The framework's incremental state slots are therefore zero placeholders;
    applyWmm supplies the *entire* reduced Hessian, not an FE partial block.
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
        g=self.risk.gradient(x[hp.PARAMETER].get_local()); assign(out,g)
        # L2 dual norm, using mass matrix inverse (not filtered gradient).
        if not hasattr(self,'mass_solver'):
            self.mass_solver=df.LUSolver(self.risk.p.model.cfg['linear_solver'])
            self.mass_solver.set_operator(self.risk.M)
        riesz=out.copy(); self.mass_solver.solve(riesz,out)
        return math.sqrt(max(0.,out.inner(riesz)))
    def setPointForHessianEvaluations(self,x,gauss_newton_approx=False):
        if gauss_newton_approx: raise ValueError('Set GN_iter=0 for exact reduced Hessian.')
        self.base=x[hp.PARAMETER].get_local().copy(); self.risk.gradient(self.base)
    def applyWmm(self,dm,out): assign(out,self.risk.hessian(self.base,dm.get_local()))
    def applyC(self,dm,out): out.zero()
    def applyCt(self,dp,out): out.zero()
    def applyWuu(self,du,out): out.zero()
    def applyWum(self,dm,out): out.zero()
    def applyWmu(self,du,out): out.zero()
    def solveFwdIncremental(self,out,rhs): out.zero()
    def solveAdjIncremental(self,out,rhs): out.zero()
    def applyR(self,dm,out): out.zero()  # H1 already included in applyWmm.


def verify_derivatives(risk,y):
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


def parse_args():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mesh',default='mesh_hole.xdmf'); p.add_argument('--config')
    p.add_argument('--output',default='fe_design'); p.add_argument('--loading',choices=['displacement','traction'],default='displacement')
    p.add_argument('--n-samples',type=int,default=1); p.add_argument('--seed',type=int,default=1234)
    p.add_argument('--corr-len',type=float,default=.1); p.add_argument('--std',type=float,default=.025)
    p.add_argument('--anisotropy',type=float,default=.01); p.add_argument('--prior-dim',type=int,choices=[2,3],default=2)
    p.add_argument('--robin-bc',action='store_true'); p.add_argument('--samples',help='Optional fixed latent GRF .npy matrix')
    p.add_argument('--alpha-Q',type=float,default=.95); p.add_argument('--alpha-f',type=float,default=.95)
    p.add_argument('--eps-Q',type=float,default=1e-3); p.add_argument('--eps-g',type=float,default=1e-4)
    p.add_argument('--threshold',type=float,default=.01); p.add_argument('--exponent',type=int,default=2)
    p.add_argument('--beta',type=float,default=5e-5); p.add_argument('--penalty',type=float,default=1.)
    p.add_argument('--penalty-factor',type=float,default=10.); p.add_argument('--stages',type=int,default=3)
    p.add_argument('--constraint-tol',type=float,default=1e-5); p.add_argument('--initial-design',type=float,default=.9)
    p.add_argument('--filter-radius',type=float,default=.035); p.add_argument('--max-iter',type=int,default=50)
    p.add_argument('--cg-max-iter',type=int,default=50); p.add_argument('--rtol',type=float,default=1e-6)
    p.add_argument('--atol',type=float,default=1e-10); p.add_argument('--check-derivatives',action='store_true')
    a=p.parse_args()
    if min(a.n_samples,a.stages,a.max_iter,a.cg_max_iter)<1 or a.exponent<2 or a.exponent%2:
        p.error('Require positive counts and even stress exponent >=2.')
    if not (0<a.initial_design<1 and 0<a.alpha_Q<1 and 0<a.alpha_f<1): p.error('Invalid probability or initial design.')
    if min(a.corr_len,a.std,a.anisotropy,a.eps_Q,a.eps_g,a.threshold,a.penalty,a.rtol,a.atol)<=0 or a.penalty_factor<1 or min(a.beta,a.filter_radius,a.constraint_tol)<0: p.error('Invalid scales.')
    return a


def main():
    logging.basicConfig(level=logging.INFO,format='%(levelname)s %(message)s')
    args=parse_args()
    if df.MPI.size(df.MPI.comm_world)!=1: raise RuntimeError('This reference implementation is serial.')
    out=Path(args.output); out.mkdir(parents=True,exist_ok=False)
    cfg=settings()
    if args.config:
        overrides=json.loads(Path(args.config).read_text()); unknown=set(overrides)-set(cfg)
        if unknown: raise ValueError(f'Unknown model settings: {unknown}')
        cfg.update(overrides)
    model=(MixtureModel if args.loading=='displacement' else TractionModel)(load_mesh(args.mesh),cfg)
    if args.samples:
        samples=np.load(args.samples); prior_info={'source':args.samples}
        if samples.shape!=(args.n_samples,model.Vm.dim()) or not np.isfinite(samples).all(): raise ValueError('Invalid fixed GRF sample shape/values.')
    else: samples,prior_info=sample_prior(model.Vm,args)
    np.save(out/'uncertainty_samples.npy',samples)
    (out/'settings.json').write_text(json.dumps(dict(arguments=vars(args),model=cfg,prior=prior_info),indent=2))
    df.File(str(out/'mesh.xml')) << model.mesh
    df.File(str(out/'boundaries.pvd')) << model.markers
    if args.n_samples*(1-args.alpha_f)<5 or args.n_samples*(1-args.alpha_Q)<5:
        LOG.warning('Very few empirical tail samples; use larger SAA for research results.')
    risk=ReducedRisk(SampleProblem(model,args),samples,args)
    adapter=HippyReducedModel(risk,args)
    y=np.full(model.Vm.dim(),logit(args.initial_design)); x=adapter.generate_vector(); assign(x[hp.PARAMETER],y)
    risk.evaluate(y); initial=risk.report()
    zfun=df.Function(model.Vm,name='design'); assign(zfun.vector(),risk.z)
    df.File(str(out/'initial_design.pvd')) << zfun
    if args.check_derivatives:
        checks=verify_derivatives(risk,y); (out/'derivative_check.json').write_text(json.dumps(checks,indent=2)); LOG.info('Derivative checks: %s',checks)
    history=[]; stages=[]
    for stage in range(args.stages):
        risk.rho=args.penalty*args.penalty_factor**stage; risk.invalidate()
        pars=hp.ReducedSpaceNewtonCG_ParameterList()
        pars['max_iter']=args.max_iter; pars['cg_max_iter']=args.cg_max_iter
        pars['rel_tolerance']=args.rtol; pars['abs_tolerance']=args.atol
        pars['GN_iter']=0; pars['globalization']='LS'; pars['LS']['max_backtracking_iter']=30
        def callback(it,x):
            yy=x[hp.PARAMETER].get_local(); risk.evaluate(yy)
            row=dict(stage=stage+1,iteration=it,**risk.report()); history.append(row)
            (out/'history.json').write_text(json.dumps(history,indent=2)); LOG.info('%s',row)
        solver=hp.ReducedSpaceNewtonCG(adapter,parameters=pars,callback=callback)
        x=solver.solve(x); y=x[hp.PARAMETER].get_local(); risk.evaluate(y)
        grad=adapter.generate_vector(hp.PARAMETER); gradnorm=adapter.evalGradientParameter(x,grad)
        converged=bool(solver.converged); feasible=risk.rg<=args.constraint_tol
        row=dict(stage=stage+1,solver_converged=converged,reason=int(solver.reason),
                 iterations=int(solver.it),cg_iterations=int(solver.total_cg_iter),gradient_norm=gradnorm,
                 constraint_satisfied=bool(feasible),
                 physical_projected_gradient_linf=float(np.max(np.abs(risk.z-np.clip(risk.z-risk.gz,0.,1.)))),
                 **risk.report()); stages.append(row)
        (out/'stages.json').write_text(json.dumps(stages,indent=2))
        np.save(out/f'design_stage_{stage+1:02d}.npy',risk.z)
        if converged and feasible: break
    # Export physical design, nominal material and a fresh representative FE state.
    assign(zfun.vector(),risk.z); df.File(str(out/'optimized_design.pvd')) << zfun
    np.save(out/'optimized_design.npy',risk.z); np.save(out/'unconstrained_design.npy',y)
    nominal=expit(logit(cfg['phi_min'])+(1-risk.z)*(logit(cfg['phi_max'])-logit(cfg['phi_min'])))
    fn=df.Function(model.Vm,name='nominal_fiber_fraction'); assign(fn.vector(),nominal)
    df.File(str(out/'nominal_fiber_fraction.pvd')) << fn
    np.save(out/'sample_qoi.npy',np.column_stack((risk.Q,risk.g)))
    for i in range(min(1,len(samples))):
        mfun=df.Function(model.Vm,name='latent_grf'); assign(mfun.vector(),samples[i]); df.File(str(out/'latent_grf.pvd')) << mfun
        model.export(out/'sample_0000',expit(logit(cfg['phi_min'])+(1-risk.z)*(logit(cfg['phi_max'])-logit(cfg['phi_min']))+samples[i]),risk.states[i])
    final=dict(initial=initial,final=stages[-1],success=bool(stages[-1]['solver_converged'] and stages[-1]['constraint_satisfied']))
    (out/'summary.json').write_text(json.dumps(final,indent=2)); LOG.info('Summary: %s',final)
    if not final['success']: LOG.warning('No converged solution satisfying the sampled constraint tolerance; inspect summary.json.')


if __name__=='__main__': main()
