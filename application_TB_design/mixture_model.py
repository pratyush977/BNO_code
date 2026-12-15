"""Three-phase thermomechanical mixture model for thermal-break design.

Defines the six state fields, constitutive relations, boundary conditions,
nonlinear FE solver, and tangent and adjoint actions.
"""

import math
from pathlib import Path

import dolfin as df
import numpy as np

FIELDS = ('theta_s', 'theta_g', 'theta_f', 'p', 'u_s', 'u_f')
HOLE_MARKERS = {'top_left': 5, 'top_right': 6, 'bottom_right': 7}


def settings():
    """Return the default model configuration.
    The displacement vectors point toward the hole centers. Magnitudes are
    illustrative and should be calibrated for the intended loading.
    """
    large, small = 0.01 / math.sqrt(2), 0.003 / math.sqrt(2)
    return dict(
        K=[0.5, 0.025, 0.066], H=[81059., 81059., 81059.],
        H_amb=25., theta_hot=1., theta_cold=0.,
        E_s=734845.3608247422, E_f=9985598.335067637, nu_s=0.36082474226804123, nu_f=0.30020811654526536,
        C=8.5e-9, coupling=1., debond_length=0., solid_share=0.5,
        displacement_top_left=[-large, large, 0.],
        displacement_top_right=[small, small, 0.],
        displacement_bottom_right=[large, -large, 0.],
        phi_min=0.1, phi_max=0.9, phi_weighted_robin=False, phase_weighted_stress=False,
        quadrature_degree=6, linear_solver='mumps',
        newton_rtol=1e-8, newton_atol=1e-10, newton_maxiter=50,
    )


def load_mesh(path):
    """Read the original three-dimensional tetrahedral mesh."""
    path = str(path)
    if path.endswith('.xml'):
        mesh = df.Mesh(path)
    else:
        mesh = df.Mesh()
        with df.XDMFFile(path) as f:
            f.read(mesh)
    if mesh.geometry().dim() != 3 or mesh.topology().dim() != 3:
        raise ValueError('Expected a three-dimensional tetrahedral mesh.')
    return mesh


class PlaneBoundary(df.SubDomain):
    def __init__(self, axis, value, tol=1e-5):
        super().__init__()
        self.axis, self.value, self.tol = axis, value, tol

    def inside(self, x, on_boundary):
        return bool(on_boundary and df.near(x[self.axis], self.value, self.tol))


class HoleSegment(df.SubDomain):
    """Original quarter-cylinder loading segment, including axial limits."""

    def __init__(self, center, signs, radius=0.1, tol=1e-2):
        super().__init__()
        self.cx, self.cy = center
        self.sx, self.sy = signs
        self.radius, self.tol = radius, tol

    def inside(self, x, on_boundary):
        dx, dy = x[0] - self.cx, x[1] - self.cy
        return bool(
            on_boundary
            and df.near(math.hypot(dx, dy), self.radius, self.tol)
            and self.sx * dx >= -self.tol
            and self.sy * dy >= -self.tol
            and 0.15 - 1e-8 < x[2] < 0.35 + 1e-8
        )


def mass_matrix(V):
    """Assemble the scalar or vector L2 mass matrix."""
    a, b = df.TrialFunction(V), df.TestFunction(V)
    return df.assemble(df.inner(a, b) * df.dx(domain=V.mesh()))


def set_vector(v, a):
    v.set_local(np.asarray(a, dtype=np.float64))
    v.apply('insert')


def as_function(V, a, name):
    f = df.Function(V)
    set_vector(f.vector(), a)
    f.rename(name, name)
    return f


class MixtureModel:
    """FE parameter-to-state map, with tangent and adjoint actions (serial)."""

    def __init__(self, mesh, cfg=None):
        if df.MPI.size(mesh.mpi_comm()) != 1:
            raise RuntimeError('This implementation uses serial DOF arrays.')
        self.cfg = c = settings()
        if cfg is not None:
            unknown = set(cfg) - set(c)
            if unknown:
                raise ValueError(f'Unknown model settings: {sorted(unknown)}')
            c.update(cfg)
        self.mesh = mesh
        if not 0 < c['phi_min'] < c['phi_max'] < 1 or not np.isclose(c['phi_min']+c['phi_max'],1.):
            raise ValueError('Require 0 < phi_min < phi_max < 1.')
        if not 0 < c['solid_share'] < 1:
            raise ValueError('Invalid solid_share.')
        if (len(c['K']) != 3 or len(c['H']) != 3 or min(c['K']) <= 0
                or min(c['H']) < 0
                or min(c['C'], c['H_amb'], c['E_s'], c['E_f']) <= 0
                or min(c['coupling'], c['debond_length']) < 0):
            raise ValueError('Invalid constitutive coefficients.')
        if not all(-1 < c[k] < 0.5 for k in ('nu_s', 'nu_f')):
            raise ValueError('Invalid Poisson ratio.')
        for name in HOLE_MARKERS:
            d = np.asarray(c['displacement_' + name], dtype=float)
            if d.shape != (3,) or not np.isfinite(d).all():
                raise ValueError(f'Invalid prescribed displacement for {name}.')
        self.Vm = df.FunctionSpace(mesh, 'CG', 1)
        cell = mesh.ufl_cell()
        scalar = df.FiniteElement('CG', cell, 1)
        vector = df.VectorElement('CG', cell, 1, dim=3)
        self.W = df.FunctionSpace(mesh, df.MixedElement([scalar]*4 + [vector]*2))
        self.spaces, self.maps = [], []
        for i in range(6):
            V, mapping = self.W.sub(i).collapse(collapsed_dofs=True)
            self.spaces.append(V)
            self.maps.append(np.array([mapping[j] for j in range(V.dim())], dtype=int))
        self.mass = [mass_matrix(V) for V in self.spaces]
        self.Mm = mass_matrix(self.Vm)
        self.markers = self._mark_boundaries()
        metadata = {'quadrature_degree': c['quadrature_degree']}
        self.dx = df.Measure('dx', domain=mesh, metadata=metadata)
        self.ds = df.Measure('ds', domain=mesh, subdomain_data=self.markers,
                             metadata=metadata)
        for i in range(2, 10):
            if df.assemble(df.Constant(1.) * self.ds(i)) <= 0:
                raise ValueError(f'Boundary marker {i} empty: check mesh geometry.')
        self.bcs, self.homogeneous_bcs = self._make_boundary_conditions()
        constrained = set()
        for bc in self.bcs:
            constrained.update(bc.get_boundary_values())
        self.constrained_dofs = np.array(sorted(constrained), dtype=int)
        self.m = df.Function(self.Vm, name='phi_f')
        self.u = df.Function(self.W, name='state')
        self.F = self.residual(self.u, self.m, df.TestFunction(self.W))
        self.A = df.derivative(self.F, self.u, df.TrialFunction(self.W))
        self.B = df.derivative(self.F, self.m, df.TrialFunction(self.Vm))
        problem = df.NonlinearVariationalProblem(self.F, self.u, self.bcs, self.A)
        self.solver = df.NonlinearVariationalSolver(problem)
        p = self.solver.parameters['newton_solver']
        p['linear_solver'] = c['linear_solver']
        p['relative_tolerance'] = c['newton_rtol']
        p['absolute_tolerance'] = c['newton_atol']
        p['maximum_iterations'] = c['newton_maxiter']
        p['error_on_nonconvergence'] = True

    def _mark_boundaries(self):
        boundaries = [
            PlaneBoundary(1, 1.5), PlaneBoundary(1, 0.),
            PlaneBoundary(0, 0.), PlaneBoundary(0, 1.),
            HoleSegment((0.25, 1.25), (1, -1)),
            HoleSegment((0.75, 1.25), (-1, -1)),
            HoleSegment((0.75, 0.25), (-1, 1)),
            PlaneBoundary(2, 0.), PlaneBoundary(2, 0.5),
        ]
        marks = df.MeshFunction('size_t', self.mesh, self.mesh.topology().dim()-1, 0)
        for i, boundary in enumerate(boundaries, 1):
            boundary.mark(marks, i)
        return marks

    def _make_boundary_conditions(self):
        bcs, homogeneous = [], []
        zero = df.Constant((0., 0., 0.))
        for i in (4, 5):
            V = self.W.sub(i)
            bcs.append(df.DirichletBC(V, zero, self.markers, 2))
            homogeneous.append(df.DirichletBC(V, zero, self.markers, 2))
            for marker in (3, 4):
                for collection in (bcs, homogeneous):
                    collection.append(df.DirichletBC(V.sub(0), df.Constant(0.),
                                                      self.markers, marker))
            for name, marker in HOLE_MARKERS.items():
                value = df.Constant(tuple(self.cfg['displacement_' + name]))
                bcs.append(df.DirichletBC(V, value, self.markers, marker))
                homogeneous.append(df.DirichletBC(V, zero, self.markers, marker))
        # Reject overlapping constraints with incompatible prescribed values.
        values = {}
        for bc in bcs:
            for dof, value in bc.get_boundary_values().items():
                if dof in values and not np.isclose(values[dof], value, atol=1e-12, rtol=0):
                    raise ValueError(f'Conflicting displacement constraints at DOF {dof}.')
                values[dof] = value
        return bcs, homogeneous

    def fractions(self, m):
        """m is the physical fiber fraction, not the latent Gaussian field."""
        s = self.cfg['solid_share']
        return s*(1-m), (1-s)*(1-m), m

    @staticmethod
    def stress(u, E, nu):
        mu = E/(2*(1+nu))
        lam = E*nu/((1+nu)*(1-2*nu))
        return 2*mu*df.sym(df.grad(u)) + lam*df.div(u)*df.Identity(3)

    def residual(self, u, m, v):
        """Weak residual (S.45) with prescribed displacement loading."""
        c, dx, ds = self.cfg, self.dx, self.ds
        ts, tg, tf, p, us, uf = df.split(u)
        zs, zg, zf, vp, vs, vf = df.split(v)
        phis, phig, phif = self.fractions(m)
        Ts = self.stress(us, c['E_s']*(phis if c['phase_weighted_stress'] else 1.), c['nu_s'])
        Tf = self.stress(uf, c['E_f']*(phif if c['phase_weighted_stress'] else 1.), c['nu_f'])
        slip = uf-us
        k = df.Constant(c['coupling'])*phis*phif
        if c['debond_length'] > 0:
            k *= df.exp(-df.inner(slip, slip)/c['debond_length']**2)
        X = k*slip
        R = (c['C']*p + df.div(us) + df.div(uf))*vp*dx
        R += (-df.inner(Ts, df.grad(vs)) + p*df.div(phis*vs) + df.inner(X, vs))*dx
        R += (-df.inner(Tf, df.grad(vf)) + p*df.div(phif*vf) - df.inner(X, vf))*dx
        theta, z, phi = (ts, tg, tf), (zs, zg, zf), (phis, phig, phif)
        for a in range(3):
            h = c['H_amb']*phi[a] if c['phi_weighted_robin'] else c['H_amb']
            R += phi[a]*c['K'][a]*df.dot(df.grad(theta[a]), df.grad(z[a]))*dx
            R += h*(theta[a]-c['theta_hot'])*z[a]*ds(8)
            R += h*(theta[a]-c['theta_cold'])*z[a]*ds(9)
        for (a, b), h in zip(((0, 1), (0, 2), (1, 2)), c['H']):
            R += h*(theta[a]-theta[b])**3*(z[a]-z[b])*dx
        return R

    def solve(self, m):
        """Solve at a physical parameter sample with a reproducible cold start."""
        c = self.cfg
        m = np.asarray(m, dtype=float)
        if (m.shape != (self.Vm.dim(),) or not np.isfinite(m).all()
                or m.min() <= 0 or m.max() >= 1):
            raise ValueError('Invalid physical fiber volume fraction.')
        set_vector(self.m.vector(), m)
        a = np.zeros(self.W.dim())
        for i in range(3):
            z = self.spaces[i].tabulate_dof_coordinates().reshape(-1, 3)[:, 2]
            a[self.maps[i]] = c['theta_hot'] + (c['theta_cold']-c['theta_hot'])*z/0.5
        set_vector(self.u.vector(), a)
        for bc in self.bcs:
            bc.apply(self.u.vector())
        self.solver.solve()
        out = self.u.vector().get_local()
        if not np.isfinite(out).all():
            raise RuntimeError('Nonfinite FE state.')
        return out.copy()

    def set_linearization(self, m, u):
        """Restore a stored converged state before computing derivatives."""
        set_vector(self.m.vector(), m)
        set_vector(self.u.vector(), u)
        for bc in self.bcs:
            bc.apply(self.u.vector())

    def tangent_solver(self):
        """Return J dm = -R_u^{-1} R_m dm at the current state."""
        A, B = df.assemble(self.A), df.assemble(self.B)
        for bc in self.homogeneous_bcs:
            bc.apply(A)
        solver = df.LUSolver(self.cfg['linear_solver'])
        solver.set_operator(A)

        def action(dm):
            d = self.m.vector().copy()
            set_vector(d, dm)
            rhs, du = self.u.vector().copy(), self.u.vector().copy()
            B.mult(d, rhs)
            rhs *= -1
            for bc in self.homogeneous_bcs:
                bc.apply(rhs)
            solver.solve(du, rhs)
            return du.get_local()
        return action

    def adjoint_solver(self):
        """Return J^T w, where w is a dual vector in mixed state coordinates.

        Assemble the transpose of the unconstrained Jacobian first, then impose
        homogeneous Dirichlet conditions on the adjoint. This solves the
        transpose of the free-DOF system and gives zero adjoint on fixed DOFs.
        """
        AT = df.assemble(df.adjoint(self.A))
        B = df.assemble(self.B)
        for bc in self.homogeneous_bcs:
            bc.apply(AT)
        solver = df.LUSolver(self.cfg['linear_solver'])
        solver.set_operator(AT)

        def action(w):
            rhs, lam = self.u.vector().copy(), self.u.vector().copy()
            set_vector(rhs, w)
            for bc in self.homogeneous_bcs:
                bc.apply(rhs)
            solver.solve(lam, rhs)
            for bc in self.homogeneous_bcs:
                bc.apply(lam)
            gradient = self.m.vector().copy()
            B.transpmult(lam, gradient)
            return -gradient.get_local()
        return action

    def qoi(self):
        """Squared axial flux and volume-normalized stress p-mean (MPa)."""
        ts, tg, tf, p, us, uf = df.split(self.u)
        phi, c = self.fractions(self.m), self.cfg
        q = -sum(phi[i]*c['K'][i]*df.grad(t) for i, t in enumerate((ts, tg, tf)))
        T = (self.stress(us, c['E_s']*(phi[0] if c['phase_weighted_stress'] else 1.), c['nu_s'])
             + self.stress(uf, c['E_f']*(phi[2] if c['phase_weighted_stress'] else 1.), c['nu_f']) - p*df.Identity(3))
        dev = T-df.tr(T)*df.Identity(3)/3
        return (float(df.assemble(q[2]**2*self.dx)),
                (float(df.assemble((1.5*df.inner(dev/1e6, dev/1e6))**3*self.dx))/float(df.assemble(df.Constant(1.)*self.dx)))**(1/6))

    def export(self, folder, m, u):
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        df.File(str(folder/'phi_f.pvd')) << as_function(self.Vm, m, 'phi_f')
        for name, V, idx in zip(FIELDS, self.spaces, self.maps):
            df.File(str(folder/(name+'.pvd'))) << as_function(V, u[idx], name)
