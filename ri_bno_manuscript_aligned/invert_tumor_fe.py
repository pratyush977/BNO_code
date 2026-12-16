"""Finite-element MAP inversion of spatial mobility D and proliferation G.

Uses legacy DOLFIN (2019.1), NumPy, SciPy and tumor_model.py (mesh helper).
P2 states and P1 parameters by default; observation/ML outputs are vertex-sampled.
The discrete adjoint and exact second-order Hessian actions include every time step.
Run with one MPI rank. See --help. Research software, not clinical software.
"""
from __future__ import annotations

import argparse
import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import LinearOperator, cg, splu

try:
    import dolfin as df
except ImportError:
    df = None

LOG = logging.getLogger(__name__)


def require_dolfin():
    if df is None:
        raise ImportError('Legacy FEniCS/DOLFIN is required for FE inversion.')


@dataclass(frozen=True)
class Physics:
    dt: float = 1.0
    steps: int = 240
    formulation: str = 'phase_field'
    M: float = 1.0
    R: float = 10.0
    K: float = 0.025
    H: float | None = 0.01
    nutrient_boundary: float | None = 0.5
    linear_solver: str = 'lu'
    newton_atol: float = 1e-10
    newton_rtol: float = 1e-9
    newton_maxiter: int = 50
    state_degree: int = 2

    def __post_init__(self):
        if self.dt <= 0 or self.steps < 1 or min(self.M, self.R, self.K) < 0:
            raise ValueError('Invalid physics or time grid.')
        if self.state_degree not in (1,2): raise ValueError('State degree must be 1 or 2.')
        if self.formulation not in ('legacy', 'phase_field'):
            raise ValueError('Unknown formulation.')
        if self.formulation == 'phase_field' and (self.H is None or self.H <= 0):
            raise ValueError('phase_field requires a positive H.')


@dataclass(frozen=True)
class PriorSettings:
    mean: float = 1.0
    std: float = 0.1
    correlation_length: float = 40.0
    robin: bool = True


def matern_coefficients(length, std):
    """2-D, alpha=2 Matérn calibration (infinite-domain marginal std)."""
    if not np.isfinite([length, std]).all() or min(length, std) <= 0:
        raise ValueError('Prior length and std must be positive.')
    kappa = np.sqrt(8.0) / length
    gamma = 1.0 / (np.sqrt(4.0 * np.pi) * kappa * std)
    return gamma, kappa**2 * gamma


def set_field(f, values):
    f.vector().set_local(np.asarray(values, dtype=float))
    f.vector().apply('insert')


def field(V, values, name='field'):
    f = df.Function(V, name=name)
    a = np.asarray(values, dtype=float)
    if a.ndim == 0:
        a = np.full(V.dim(), a.item())
    if a.shape != (V.dim(),) or not np.isfinite(a).all():
        raise ValueError(f'Invalid values for {name}.')
    set_field(f, a)
    return f


def csr(form):
    """Assemble a serial UFL bilinear form in PETSc coefficient ordering."""
    mat = df.as_backend_type(df.assemble(form)).mat()
    indptr, indices, values = mat.getValuesCSR()
    return sparse.csr_matrix((values.copy(), indices.copy(), indptr.copy()),
                             shape=mat.getSize())


class BiLaplacianPrior:
    """R=A M^{-1} A; never forms the dense precision or covariance."""
    def __init__(self, V, settings, log_parameters=False):
        gamma, delta = matern_coefficients(settings.correlation_length, settings.std)
        if not np.isfinite(settings.mean) or settings.mean <= 0:
            raise ValueError('Physical reference mean must be positive.')
        mean = np.log(settings.mean) if log_parameters else settings.mean
        self.mean = np.full(V.dim(), mean)
        u, v = df.TrialFunction(V), df.TestFunction(V)
        dx = df.Measure('dx', domain=V.mesh())
        self.mass = csr(u*v*dx).tocsc()
        a = (gamma*df.inner(df.grad(u), df.grad(v)) + delta*u*v)*dx
        if settings.robin:
            # Standard approximate Robin boundary correction for Matérn prior.
            a += np.sqrt(gamma*delta)/1.42*u*v*df.Measure('ds', domain=V.mesh())
        self.A = csr(a).tocsc()
        self.M_lu = splu(self.mass)
        self.A_lu = splu(self.A)

    def precision(self, x):
        return self.A @ self.M_lu.solve(self.A @ x)

    def covariance(self, x):
        return self.A_lu.solve(self.mass @ self.A_lu.solve(x))


class JointPrior:
    def __init__(self, V, D, G, log_parameters=False):
        self.blocks = [BiLaplacianPrior(V, p, log_parameters) for p in (D, G)]
        self.mean = np.concatenate([p.mean for p in self.blocks])

    def precision(self, x):
        return np.concatenate([p.precision(y) for p, y in zip(self.blocks, np.split(x, 2))])

    def covariance(self, x):
        return np.concatenate([p.covariance(y) for p, y in zip(self.blocks, np.split(x, 2))])

    def value_gradient(self, x):
        d = x - self.mean
        g = self.precision(d)
        return 0.5*float(d @ g), g


def tangent(blocks, direction, state_size):
    """A_k dq_k = -B_k dq_{k-1} - C_k dm, dq_0=0."""
    dq = np.zeros(state_size)
    for solve, B, C in blocks:
        dq = solve.solve(-(B @ dq + C @ direction))
    return dq


def transpose(blocks, terminal_rhs, parameter_size):
    """Apply the transpose of the terminal-state sensitivity."""
    rhs = terminal_rhs.copy()
    result = np.zeros(parameter_size)
    for solve, B, C in blocks:
        adj = solve.solve(rhs, trans='T')
        result -= C.T @ adj
        rhs = -(B.T @ adj)
    return result


class TumorTrajectory:
    """Fixed initial data; exact discrete residuals of the staggered solver.

    State ordering in the mixed space is (u,n,z/mu). For derivatives only,
    assemble the coupled residual for the three equations at each step.
    The forward solves remain staggered, as in the reference script.
    """
    def __init__(self, V, u0, n0, config, z0=None, log_parameters=False):
        self.V, self.config, self.log_parameters = V, config, log_parameters
        mesh = V.mesh()
        if df.MPI.size(mesh.mpi_comm()) != 1:
            raise RuntimeError('Serial execution is required.')
        self.d = V.dim()
        self.S = V if config.state_degree == 1 else df.FunctionSpace(mesh,'CG',config.state_degree)
        S=self.S; ns=S.dim()
        from scipy.spatial import cKDTree
        dist,self.vertex_state_indices=cKDTree(S.tabulate_dof_coordinates().reshape(-1,2)).query(V.tabulate_dof_coordinates().reshape(-1,2))
        if dist.max()>1e-8 or len(np.unique(self.vertex_state_indices))!=self.d: raise ValueError('Cannot identify parameter vertices in state space.')
        self.W = df.FunctionSpace(mesh, df.MixedElement([S.ufl_element()]*3))
        self.pack = df.FunctionAssigner(self.W, [S]*3)
        self.unpack = df.FunctionAssigner([S]*3, self.W)
        self.q = df.Function(self.W)
        self.prev = df.Function(self.W)
        self.D, self.G = df.Function(V), df.Function(V)
        self.u0, self.n0 = (df.interpolate(field(V,a),S) for a in (u0,n0))
        self.z0 = df.interpolate(field(V,n0 if z0 is None else z0),S)
        # Discover the exact mixed-to-scalar DOF mapping through FunctionAssigner.
        tags = [field(S, np.arange(ns)+1+i*ns) for i in range(3)]
        self.pack.assign(self.q, tags)
        self.indices = np.argsort(self.q.vector().get_local()).reshape(3, ns)
        self.obs_indices = self.indices[:,self.vertex_state_indices]
        self.size = self.W.dim()
        dx = df.Measure('dx', domain=mesh)
        dt, M, R, K = config.dt, config.M, config.R, config.K
        self.dx = dx
        self.bc = [] if config.nutrient_boundary is None else [df.DirichletBC(
            self.W.sub(1), df.Constant(config.nutrient_boundary), 'on_boundary')]
        bd = np.array(sorted({i for bc in self.bc for i in bc.get_boundary_values()}), dtype=int)
        mask = np.ones(self.size); mask[bd] = 0
        self.free_rows = sparse.diags(mask, format='csr')
        self.boundary_rows = sparse.diags(1-mask, format='csr')
        u, n, z = df.split(self.q)
        up, np_, zp = df.split(self.prev)
        v, w, r = df.TestFunctions(self.W)
        if config.formulation == 'legacy':
            Fn = ((n-np_)*w - dt*M*df.inner(df.grad(n),df.grad(w))-dt*R*up*n*w)*dx
            Fu = ((u-up)*v-dt*self.D*u**2*(1-u)**2*df.inner(df.grad(zp),df.grad(v))
                  -dt*self.G*u*(1-u)*n*v)*dx
            Fz = (z+dt*3*K*u-dt*K*(4*up**3-6*up**2-up))*r*dx
        else:
            Fn = ((n-np_)*w + dt*M*df.inner(df.grad(n),df.grad(w))+dt*R*up*n*w)*dx
            Fu = ((u-up)*v+dt*self.D*u**2*(1-u)**2*df.inner(df.grad(z),df.grad(v))
                  -dt*self.G*u*(1-u)*n*v)*dx
            Fz = ((z-2*K*u*(2*u**2-3*u+1))*r-config.H**2*df.inner(df.grad(u),df.grad(r)))*dx
        F = Fu+Fn+Fz
        self.forms = [df.derivative(F, coefficient, df.TrialFunction(space)) for coefficient, space in
                      ((self.q,self.W),(self.prev,self.W),(self.D,V),(self.G,V))]
        # UFL directional derivatives of every residual Jacobian block.
        self.dq,self.dprev=df.Function(self.W),df.Function(self.W)
        self.dD,self.dG=df.Function(V),df.Function(V)
        coeffs=(self.q,self.prev,self.D,self.G)
        directions=(self.dq,self.dprev,self.dD,self.dG)
        self.second_forms=[sum(df.derivative(form,c,v) for c,v in zip(coeffs,directions)) for form in self.forms]
        self._build_forward()

    def _nonlinear(self, F, state):
        problem = df.NonlinearVariationalProblem(F, state, [], df.derivative(F,state))
        solver = df.NonlinearVariationalSolver(problem)
        p = solver.parameters['newton_solver']
        p['linear_solver'] = self.config.linear_solver
        p['absolute_tolerance'] = self.config.newton_atol
        p['relative_tolerance'] = self.config.newton_rtol
        p['maximum_iterations'] = self.config.newton_maxiter
        p['error_on_nonconvergence'] = True
        return solver

    def _linear(self, F, state, bcs=()):
        problem = df.LinearVariationalProblem(df.lhs(F),df.rhs(F),state,list(bcs))
        solver = df.LinearVariationalSolver(problem)
        solver.parameters['linear_solver'] = self.config.linear_solver
        return solver

    def _build_forward(self):
        c,V,dx = self.config,self.S,self.dx
        dt,M,R,K = c.dt,c.M,c.R,c.K
        self.old = [df.Function(V) for _ in range(3)]
        up,np_,zp = self.old
        self.current = [df.Function(V) for _ in range(3)]
        u,n,z = self.current
        a,v = df.TrialFunction(V),df.TestFunction(V)
        bcs = [] if c.nutrient_boundary is None else [df.DirichletBC(V,df.Constant(c.nutrient_boundary),'on_boundary')]
        sign = -1 if c.formulation == 'legacy' else 1
        self.n_solver = self._linear(((a-np_)*v+sign*dt*(M*df.inner(df.grad(a),df.grad(v))+R*up*a*v))*dx,n,bcs)
        if c.formulation == 'legacy':
            self.u_solver = self._nonlinear(((u-up)*v-dt*self.D*u**2*(1-u)**2*df.inner(df.grad(zp),df.grad(v))
                                            -dt*self.G*u*(1-u)*n*v)*dx,u)
            self.z_solver = self._linear((a+dt*3*K*u-dt*K*(4*up**3-6*up**2-up))*v*dx,z)
        else:
            W2 = df.FunctionSpace(V.mesh(),df.MixedElement([V.ufl_element()]*2))
            self.uz = df.Function(W2)
            self.pack2 = df.FunctionAssigner(W2,[V,V]); self.unpack2 = df.FunctionAssigner([V,V],W2)
            U,Z = df.split(self.uz); p,r = df.TestFunctions(W2)
            F = ((U-up)*p+dt*self.D*U**2*(1-U)**2*df.inner(df.grad(Z),df.grad(p))-dt*self.G*U*(1-U)*n*p)*dx
            F += ((Z-2*K*U*(2*U**2-3*U+1))*r-c.H**2*df.inner(df.grad(U),df.grad(r)))*dx
            self.uz_solver = self._nonlinear(F,self.uz)
            # Chemical potential at t0 is only a Newton initial guess.
            self._linear(((a-2*K*self.u0*(2*self.u0**2-3*self.u0+1))*v-c.H**2*df.inner(df.grad(self.u0),df.grad(v)))*dx,self.z0).solve()

    def physical(self,m):
        m = np.asarray(m,dtype=float)
        if m.shape != (2*self.d,) or not np.isfinite(m).all():
            raise ValueError('Invalid parameter vector.')
        if self.log_parameters:
            with np.errstate(over='raise',invalid='raise'):
                m = np.exp(m)
        if not np.isfinite(m).all() or np.any(m <= 0):
            raise ValueError('Physical D and G must be positive.')
        return m

    def forward(self,m):
        D,G = np.split(self.physical(m),2)
        set_field(self.D,D); set_field(self.G,G)
        for f,g in zip(self.old,(self.u0,self.n0,self.z0)): f.assign(g)
        self.pack.assign(self.prev,self.old)
        trajectory = [self.prev.vector().get_local().copy()]
        u,n,z = self.current
        for k in range(self.config.steps):
            self.n_solver.solve()
            if self.config.formulation == 'legacy':
                u.vector().zero(); u.vector().apply('insert')
                self.u_solver.solve(); self.z_solver.solve()
            else:
                self.pack2.assign(self.uz,[self.old[0],self.old[2]])
                self.uz_solver.solve(); self.unpack2.assign([u,z],self.uz)
            self.pack.assign(self.q,self.current)
            state = self.q.vector().get_local().copy()
            if not np.isfinite(state).all(): raise FloatingPointError(f'Nonfinite state at step {k+1}')
            trajectory.append(state)
            for f,g in zip(self.old,self.current): f.assign(g)
        return trajectory

    def blocks(self,m,trajectory,reverse=False):
        """Yield sparse linearizations; no dense space-time Jacobian is stored."""
        physical = self.physical(m)
        set_field(self.D,physical[:self.d]); set_field(self.G,physical[self.d:])
        indices = range(1,len(trajectory))
        if reverse: indices = reversed(indices)
        for k in indices:
            set_field(self.q,trajectory[k]); set_field(self.prev,trajectory[k-1])
            A,B,CD,CG = [csr(f) for f in self.forms]
            A = (self.free_rows @ A + self.boundary_rows).tocsc()
            B = self.free_rows @ B
            C = self.free_rows @ sparse.hstack((CD,CG),format='csr')
            if self.log_parameters: C = C @ sparse.diags(physical)
            yield splu(A),B,C


    def directional_blocks(self,m,trajectory,k,dq,dprev,dm):
        """Directional derivatives of the discrete Jacobians, including exp chain rule."""
        physical=self.physical(m)
        set_field(self.D,physical[:self.d]); set_field(self.G,physical[self.d:])
        set_field(self.q,trajectory[k]); set_field(self.prev,trajectory[k-1])
        set_field(self.dq,dq); set_field(self.dprev,dprev)
        dp=physical*dm if self.log_parameters else dm
        set_field(self.dD,dp[:self.d]); set_field(self.dG,dp[self.d:])
        A,B,CD,CG=[csr(f) for f in self.second_forms]
        C=self.free_rows@sparse.hstack((CD,CG),format='csr')
        if self.log_parameters:
            C0=self.free_rows@sparse.hstack((csr(self.forms[2]),csr(self.forms[3])),format='csr')
            C=C@sparse.diags(physical)+C0@sparse.diags(dp)
        return self.free_rows@A,self.free_rows@B,C


class MAPProblem:
    """Nodal independent Gaussian MRI observation noise, terminal u only."""
    def __init__(self, forward, prior, observed, noise_std):
        self.forward,self.prior = forward,prior
        self.obs = np.asarray(observed,dtype=float)
        self.idx = forward.obs_indices[0]
        if self.obs.shape != (forward.d,) or not np.isfinite(self.obs).all() or noise_std <= 0:
            raise ValueError('Invalid observation or noise std.')
        self.var = noise_std**2

    def objective(self,m):
        trajectory = self.forward.forward(m)
        residual = trajectory[-1][self.idx]-self.obs
        misfit = 0.5*float(residual@residual)/self.var
        prior,_ = self.prior.value_gradient(m)
        return misfit+prior,misfit,prior,trajectory

    def gradient(self,m,trajectory,cache=None):
        rhs = np.zeros(self.forward.size)
        rhs[self.idx]=(trajectory[-1][self.idx]-self.obs)/self.var
        blocks = reversed(cache) if cache is not None else self.forward.blocks(m,trajectory,True)
        return transpose(blocks,rhs,len(m))+self.prior.value_gradient(m)[1]

    def hessian_action(self,m,trajectory,direction,cache=None):
        """Exact reduced Hessian via tangent and second-order discrete adjoint."""
        f=self.forward
        dq=[np.zeros(f.size)]
        blocks=cache if cache is not None else f.blocks(m,trajectory)
        for lu,B,C in blocks:
            dq.append(lu.solve(-(B@dq[-1]+C@direction)))
        rhs=np.zeros(f.size); rhs[self.idx]=(trajectory[-1][self.idx]-self.obs)/self.var
        drhs=np.zeros(f.size); drhs[self.idx]=dq[-1][self.idx]/self.var
        result=self.prior.precision(direction)
        blocks=reversed(cache) if cache is not None else f.blocks(m,trajectory,True)
        for k,(lu,B,C) in zip(range(len(trajectory)-1,0,-1),blocks):
            dA,dB,dC=f.directional_blocks(m,trajectory,k,dq[k],dq[k-1],direction)
            adj=lu.solve(rhs,trans='T')
            dadj=lu.solve(drhs-dA.T@adj,trans='T')
            result-=dC.T@adj+C.T@dadj
            rhs=-B.T@adj; drhs=-dB.T@adj-B.T@dadj
        return result


def truncated_cg(H,b,P,tol,maxiter):
    """Preconditioned CG truncated on nonpositive curvature (Newton globalization)."""
    x=np.zeros_like(b); r=b.copy(); z=P@r; d=z.copy(); rz=float(r@z)
    target=tol*np.sqrt(max(rz,0.))
    if rz<=0: return x,0
    for i in range(maxiter):
        Hd=H@d; curv=float(d@Hd)
        if curv<=0 or not np.isfinite(curv): return (z if i==0 else x), i+1
        alpha=rz/curv; x+=alpha*d; r-=alpha*Hd; z=P@r; new=float(r@z)
        if np.sqrt(max(new,0.))<=target: return x,0
        d=z+(new/rz)*d; rz=new
    return x,maxiter


def solve_map(problem,initial,maxiter=10,cg_maxiter=20,rtol=1e-6,atol=1e-12,cache_blocks=False):
    """Prior-preconditioned truncated Newton CG with Armijo globalization."""
    m = initial.copy(); objective,misfit,prior,trajectory=problem.objective(m)
    n=len(m); P=LinearOperator((n,n),matvec=problem.prior.covariance,dtype=float)
    history=[]; g0=None; status='maximum_iterations'
    for k in range(maxiter+1):
        cache = list(problem.forward.blocks(m,trajectory)) if cache_blocks else None
        g=problem.gradient(m,trajectory,cache)
        pg=P@g; gn=np.sqrt(max(float(g@pg),0.0))
        if g0 is None: g0=gn
        row=dict(iteration=k,objective=objective,misfit=misfit,prior=prior,gradient_norm=gn)
        history.append(row); LOG.info('%s',row)
        if gn <= max(atol,rtol*g0): status='converged'; break
        if k == maxiter: break
        H=LinearOperator((n,n),matvec=lambda v:problem.hessian_action(m,trajectory,v,cache),dtype=float)
        cg_tol=min(0.5,max(1e-3,np.sqrt(gn/max(g0,1e-30))))
        direction,info=truncated_cg(H,-g,P,cg_tol,cg_maxiter)
        slope=float(g@direction)
        if info<0 or not np.isfinite(slope) or slope>=0:
            direction=-pg; slope=-float(g@pg)
        row['cg_info']=int(info); del H,cache
        alpha=1.0
        # Reject nonpositive physical fields rather than silently clipping them.
        for _ in range(20):
            try: trial=problem.objective(m+alpha*direction)
            except (RuntimeError,ValueError,FloatingPointError): trial=None
            if trial is not None and np.isfinite(trial[0]) and trial[0]<=objective+1e-4*alpha*slope:
                m=m+alpha*direction; objective,misfit,prior,trajectory=trial
                row['step_length']=alpha; break
            alpha*=0.5
        else: status='line_search_failed'; break
    return m,trajectory,history,status


def mask_values(V,path,smoothing=2.5,binary=False,pixel_spacing=(1.,1.)):
    """Largest tumor contour, pixel-to-Cartesian y flip, single common mesh."""
    import cv2
    from scipy.special import expit
    img=cv2.imread(str(path),cv2.IMREAD_GRAYSCALE)
    if img is None: raise ValueError(f'Cannot read {path}')
    contours=cv2.findContours((img>127).astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[-2]
    if not contours: raise ValueError(f'No tumor contour in {path}')
    contour=max(contours,key=cv2.contourArea)
    coords=V.tabulate_dof_coordinates().reshape(-1,2)/np.asarray(pixel_spacing)
    if np.any(coords<0) or np.any(coords[:,0]>img.shape[1]-1+1e-8) or np.any(coords[:,1]>img.shape[0]-1+1e-8):
        raise ValueError('Mesh must use the same image-pixel coordinate system as masks.')
    distance=np.array([cv2.pointPolygonTest(contour,(float(x),float(img.shape[0]-1-y)),True) for x,y in coords])
    if binary:
        from scipy.ndimage import map_coordinates
        values=map_coordinates((img>127).astype(float),[img.shape[0]-1-coords[:,1],coords[:,0]],order=1,mode='nearest')
    else: values=0.05+0.9*expit(distance/smoothing)
    return values,np.full_like(values,0.5)


def save_results(output,problem,m,trajectory,history,status,config):
    output.mkdir(parents=True,exist_ok=True); f=problem.forward; V=f.V
    D,G=np.split(f.physical(m),2); u,n,z=trajectory[-1][f.obs_indices]
    up=trajectory[-2][f.obs_indices[0]]
    fields=dict(D_MAP=D,G_MAP=G,log_D_MAP=np.log(D),log_G_MAP=np.log(G),u_T_MAP=u,
                u_T_minus_1_MAP=up,n_T_MAP=n,auxiliary_T_MAP=z,u_MRI=problem.obs,
                u_0=f.u0.vector().get_local()[f.vertex_state_indices],n_0=f.n0.vector().get_local()[f.vertex_state_indices],prediction_error=u-problem.obs)
    D0,G0=np.split(f.physical(problem.prior.mean),2)
    fields.update(D_prior_reference=D0,G_prior_reference=G0)
    with df.XDMFFile(V.mesh().mpi_comm(),str(output/'mesh.xdmf')) as file: file.write(V.mesh())
    for name,values in fields.items():
        fun=field(V,values,name); df.File(str(output/(name+'.pvd'))) << fun
        if name in ('D_MAP','G_MAP','u_T_MAP'):
            with df.XDMFFile(V.mesh().mpi_comm(),str(output/(name+'.xdmf'))) as file:
                file.write_checkpoint(fun,name,0,df.XDMFFile.Encoding.HDF5,False)
    np.savez_compressed(output/'map_estimate.npz',m=np.stack([D,G]),optimization_parameter=m.reshape(2,-1),
                        outputs=np.stack([u,up,n]),coordinates=V.tabulate_dof_coordinates(),
                        dof_coordinates=V.tabulate_dof_coordinates(),mesh_coordinates=V.mesh().coordinates(),
                        mesh_cells=V.mesh().cells(),vertex_to_dof=df.vertex_to_dof_map(V),
                        dt=f.config.dt,num_steps=f.config.steps,formulation=f.config.formulation,state_degree=f.config.state_degree,K=f.config.K,H=f.config.H,M=f.config.M,R=f.config.R,nutrient_boundary=np.nan if f.config.nutrient_boundary is None else f.config.nutrient_boundary,
                        pixel_spacing=np.asarray(config["arguments"].get("pixel_spacing",(1.,1.))),state_coordinates=f.S.tabulate_dof_coordinates(),full_state_T=trajectory[-1][f.indices],**fields)
    a=u>=0.2; b=problem.obs>=0.5; den=a.sum()+b.sum()
    metrics=dict(status=status,converged=status=='converged',dice=float(2*np.sum(a&b)/den) if den else 1.,
                 relative_nodal_l2=float(np.linalg.norm(u-problem.obs)/max(np.linalg.norm(problem.obs),1e-15)),
                 final_objective=history[-1]['objective'],final_gradient_norm=history[-1]['gradient_norm'])
    for name,value in [('history',history),('metrics',metrics),('config',config)]:
        (output/(name+'.json')).write_text(json.dumps(value,indent=2)+'\n')
    LOG.info('Results: %s',metrics)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--brain-mask',type=Path,required=True)
    parser.add_argument('--initial-mask',type=Path,required=True)
    parser.add_argument('--observation-mask',type=Path,required=True)
    parser.add_argument('--mesh',type=Path,help='Existing XDMF brain mesh in pixel units')
    parser.add_argument('--output-dir',type=Path,default=Path('inversion_fe'))
    parser.add_argument('--resolution',type=int,default=64)
    parser.add_argument('--pixel-spacing',type=float,nargs=2,default=(1.,1.))
    parser.add_argument('--state-degree',type=int,choices=(1,2),default=2)
    parser.add_argument('--smoothing',type=float,default=2.5)
    parser.add_argument('--binary-observation',action=argparse.BooleanOptionalAction,default=True)
    parser.add_argument('--dt',type=float,default=1.); parser.add_argument('--num-steps',type=int,default=240)
    parser.add_argument('--formulation',choices=['legacy','phase_field'],default='phase_field')
    parser.add_argument('--M',type=float,default=1.); parser.add_argument('--R',type=float,default=10.)
    parser.add_argument('--K',type=float,default=.025); parser.add_argument('--H',type=float,default=.01)
    parser.add_argument('--nutrient-boundary',type=float,default=.5); parser.add_argument('--nutrient-no-flux',action='store_true')
    parser.add_argument('--D-mean',type=float,default=float(np.exp(-3.3))); parser.add_argument('--G-mean',type=float,default=float(np.exp(-5.)))
    parser.add_argument('--D-std',type=float,default=float(np.sqrt(.15))); parser.add_argument('--G-std',type=float,default=float(np.sqrt(.1)))
    parser.add_argument('--D-length',type=float,default=30.); parser.add_argument('--G-length',type=float,default=20.)
    parser.add_argument('--prior-neumann',action='store_true'); parser.add_argument('--log-parameters',action=argparse.BooleanOptionalAction,default=True)
    parser.add_argument('--noise-std',type=float,default=.1)
    parser.add_argument('--max-iter',type=int,default=50); parser.add_argument('--cg-maxiter',type=int,default=20)
    parser.add_argument('--rtol',type=float,default=1e-6); parser.add_argument('--atol',type=float,default=1e-12)
    parser.add_argument('--cache-blocks',action='store_true',help='Cache all sparse factorizations per MAP iteration; high RAM')
    parser.add_argument('--check-gradient',action='store_true'); parser.add_argument('--linear-solver',default='lu')
    args=parser.parse_args(); require_dolfin()
    logging.basicConfig(level=logging.INFO,format='%(levelname)s: %(message)s')
    if min(args.smoothing,args.noise_std,args.rtol,args.atol,*args.pixel_spacing)<=0 or min(args.max_iter,args.cg_maxiter)<1:
        parser.error('Invalid solver settings.')
    df.parameters['linear_algebra_backend']='PETSc'; df.set_log_level(df.LogLevel.WARNING)
    import cv2
    from tumor_model import mesh_from_brain_mask
    images=[cv2.imread(str(p),cv2.IMREAD_GRAYSCALE) for p in (args.brain_mask,args.initial_mask,args.observation_mask)]
    if any(i is None for i in images) or len({i.shape for i in images})!=1: raise ValueError('All three images must be readable and registered on the same pixel grid.')
    if args.mesh:
        mesh=df.Mesh()
        with df.XDMFFile(str(args.mesh)) as file: file.read(mesh)
    else: mesh=mesh_from_brain_mask(args.brain_mask,resolution=args.resolution,pixel_spacing=args.pixel_spacing)
    V=df.FunctionSpace(mesh,'CG',1)
    u0,n0=mask_values(V,args.initial_mask,args.smoothing,pixel_spacing=args.pixel_spacing)
    obs,_=mask_values(V,args.observation_mask,args.smoothing,args.binary_observation,args.pixel_spacing)
    physics=Physics(dt=args.dt,steps=args.num_steps,formulation=args.formulation,M=args.M,R=args.R,K=args.K,H=args.H,
                    nutrient_boundary=None if args.nutrient_no_flux else args.nutrient_boundary,linear_solver=args.linear_solver,state_degree=args.state_degree)
    if physics.formulation=='legacy': LOG.warning('Legacy residual has negative nutrient diffusion and consumption signs; reproduces source, may be unstable.')
    dp=PriorSettings(args.D_mean,args.D_std,args.D_length,not args.prior_neumann)
    gp=PriorSettings(args.G_mean,args.G_std,args.G_length,not args.prior_neumann)
    forward=TumorTrajectory(V,u0,n0,physics,log_parameters=args.log_parameters)
    prior=JointPrior(V,dp,gp,args.log_parameters); problem=MAPProblem(forward,prior,obs,args.noise_std)
    if args.check_gradient:
        x=prior.mean.copy(); direction=np.random.default_rng(42).normal(size=len(x)); direction/=np.linalg.norm(direction)
        j,_,_,traj=problem.objective(x); g=problem.gradient(x,traj); analytic=float(g@direction)
        for h in (1e-3,1e-4,1e-5):
            fd=(problem.objective(x+h*direction)[0]-problem.objective(x-h*direction)[0])/(2*h)
            LOG.info('Gradient check h=%g adjoint=%g FD=%g abs error=%g',h,analytic,fd,abs(fd-analytic))
    m,traj,history,status=solve_map(problem,prior.mean,args.max_iter,args.cg_maxiter,args.rtol,args.atol,args.cache_blocks)
    config=dict(physics=asdict(physics),D_prior=asdict(dp),G_prior=asdict(gp),arguments={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()})
    save_results(args.output_dir,problem,m,traj,history,status,config)


if __name__=='__main__':
    main()
