"""Example 1: nonlinear reaction-diffusion model, fixed Matérn prior.

The manuscript specifies quadratic solution elements; the parameter is
represented with scalar CG1 elements (an explicit repository choice).
"""
from __future__ import annotations
import math
import os
import sys
import numpy as np
import dolfin as dl
for path in (os.environ.get('HIPPYLIB_PATH'), os.environ.get('HIPPYLIB_BASE_DIR')):
    if path and path not in sys.path:
        sys.path.insert(0, path)
import hippylib as hp


def nrd_settings():
    return dict(nx=40, state_degree=2, parameter_degree=1, m_mean=0.0,
                variance=0.2, corr_len=0.3, seed=1234, quadrature_degree=16)


def computeGammaDelta(corr_len, std, alpha=2, ndim=2):
    nu = alpha - ndim / 2
    if min(corr_len, std, nu) <= 0:
        raise ValueError('Positive correlation length, standard deviation and nu required.')
    kappa = math.sqrt(8 * nu) / corr_len
    gamma = math.sqrt(math.gamma(nu) / math.gamma(alpha)) / (
        (4 * math.pi)**(ndim/4) * kappa**nu * std)
    return gamma, kappa**2 * gamma


class BottomBoundary(dl.SubDomain):
    def inside(self, x, on_boundary):
        return on_boundary and dl.near(x[1], 0.)


def make_source_term(mesh):
    return dl.Expression('exp(-4*pow(0.75-x[0],2))*pow(cos(8*pi*x[0]),2)',
                         pi=math.pi, degree=12)


def pde_varf(u, m, v, f, degree=16):
    dx = dl.dx(metadata={'quadrature_degree': degree})
    return (dl.exp(m)*dl.inner(dl.grad(u), dl.grad(v)) + u**3*v - f*v)*dx


def field(space, values=None):
    f = dl.Function(space)
    if values is not None:
        f.vector().set_local(np.asarray(values, dtype=float)); f.vector().apply('insert')
    return f


def sparse_matrix(form):
    from scipy.sparse import csr_matrix
    A = dl.as_backend_type(dl.assemble(form)).mat()
    rows, cols, vals = A.getValuesCSR()
    return csr_matrix((vals.copy(), cols.copy(), rows.copy()), shape=A.getSize())


class NRDModel:
    def __init__(self, settings=None):
        self.settings = {**nrd_settings(), **(settings or {})}
        s = self.settings
        if dl.MPI.size(dl.MPI.comm_world) != 1:
            raise RuntimeError('Use one MPI rank for native coefficient ordering.')
        if min(s['nx'], s['variance'], s['corr_len']) <= 0:
            raise ValueError('Invalid mesh or prior parameters.')
        self.mesh = dl.UnitSquareMesh(s['nx'], s['nx'])
        self.V = dl.FunctionSpace(self.mesh, 'CG', s['state_degree'])
        self.Vm = dl.FunctionSpace(self.mesh, 'CG', s['parameter_degree'])
        self.bc = dl.DirichletBC(self.V, dl.Constant(0.), BottomBoundary())
        self.bottom = np.array(sorted(self.bc.get_boundary_values()), dtype=int)
        self.coords = self.V.tabulate_dof_coordinates().reshape(-1, 2).copy()
        self.param_coords = self.Vm.tabulate_dof_coordinates().reshape(-1, 2).copy()
        self.f = make_source_term(self.mesh)
        gamma, delta = computeGammaDelta(s['corr_len'], math.sqrt(s['variance']))
        mean = dl.interpolate(dl.Constant(s['m_mean']), self.Vm).vector()
        self.prior = hp.BiLaplacianPrior(self.Vm, gamma, delta, mean=mean, Theta=None, robin_bc=True)

    def residual(self, u, m, v):
        return pde_varf(u, m, v, self.f, self.settings['quadrature_degree'])

    def sampler(self, seed):
        rng = hp.Random(seed=int(seed))
        noise = dl.Vector(self.prior.R.mpi_comm()); self.prior.init_vector(noise, 'noise')
        out = dl.Vector(self.prior.R.mpi_comm()); self.prior.init_vector(out, 0)
        while True:
            rng.normal(1., noise); self.prior.sample(noise, out)
            yield out.get_local().copy()

    def solve(self, parameter):
        m, u = field(self.Vm, parameter), field(self.V)
        v = dl.TestFunction(self.V)
        F = self.residual(u, m, v)
        J = dl.derivative(F, u, dl.TrialFunction(self.V))
        dl.solve(F == 0, u, self.bc, J=J, solver_parameters={'newton_solver': {
            'absolute_tolerance': 1e-10, 'relative_tolerance': 1e-8,
            'maximum_iterations': 50, 'error_on_nonconvergence': True}})
        result = u.vector().get_local()
        if not np.isfinite(result).all():
            raise FloatingPointError('Nonfinite solution.')
        result[self.bottom] = 0.
        return result

    def linearization(self, parameter, prediction):
        m, u = field(self.Vm, parameter), field(self.V, prediction)
        self.bc.apply(u.vector())
        v = dl.TestFunction(self.V)
        F = self.residual(u, m, v)
        J = dl.derivative(F, u, dl.TrialFunction(self.V))
        A, b = dl.assemble_system(J, -F, self.bc)
        return m, u, F, A, b

    def correction(self, parameter, prediction):
        _, _, _, A, b = self.linearization(parameter, prediction)
        e = field(self.V)
        dl.solve(A, e.vector(), b, 'lu')
        values = e.vector().get_local(); values[self.bottom] = 0.
        if not np.isfinite(values).all():
            raise FloatingPointError('Nonfinite residual correction.')
        return values

    def sensitivity_rows(self, parameter, solution, n_probes, rng):
        m, u, F, A, _ = self.linearization(parameter, solution)
        C = dl.assemble(dl.derivative(F, m, dl.TrialFunction(self.Vm)))
        solver = dl.LUSolver(A)
        rhs, adj, result = field(self.V), field(self.V), field(self.Vm)
        rows = []
        # A is symmetric for this PDE. The zero-trace adjoint eliminates
        # constrained rows of the parameter Jacobian without modifying C.
        for _ in range(n_probes):
            z = rng.choice([-1., 1.], size=self.V.dim()); z[self.bottom] = 0.
            rhs.vector().set_local(z); rhs.vector().apply('insert')
            solver.solve(adj.vector(), rhs.vector())
            C.transpmult(adj.vector(), result.vector())
            rows.append(-result.vector().get_local())
        return np.asarray(rows)

    def prior_covariance(self):
        """Exact discrete prior covariance through precision solves (small CG1 mesh)."""
        d = self.Vm.dim()
        rhs = dl.Vector(self.prior.R.mpi_comm()); self.prior.init_vector(rhs, 0)
        out = dl.Vector(self.prior.R.mpi_comm()); self.prior.init_vector(out, 0)
        C = np.empty((d, d))
        for j in range(d):
            v = np.zeros(d); v[j] = 1.
            rhs.set_local(v); rhs.apply('insert')
            self.prior.Rsolver.solve(out, rhs)
            C[:, j] = out.get_local()
        return (C + C.T)/2

    def state_mass(self):
        return sparse_matrix(dl.TrialFunction(self.V)*dl.TestFunction(self.V)*dl.dx)

    def parameter_grams(self):
        u, v = dl.TrialFunction(self.Vm), dl.TestFunction(self.Vm)
        return sparse_matrix(u*v*dl.dx), sparse_matrix(dl.inner(dl.grad(u),dl.grad(v))*dl.dx)

    def evaluate(self, state, coordinates):
        u = field(self.V, state)
        return np.array([u(dl.Point(float(x),float(y))) for x,y in coordinates])

    def export(self, path, state, name):
        u = field(self.V, state); u.rename(name, '')
        dl.File(str(path)) << u
