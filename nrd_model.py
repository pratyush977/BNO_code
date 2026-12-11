import os
import math
import dolfin as dl
dl.set_log_level(dl.LogLevel.ERROR)
import numpy as np
import hippylib as hp
import geometric_mcmc as gmc


def nrd_settings(settings=None):
    """
    Settings for the nonlinear reaction-diffusion model.
    """
    if settings is None:
        settings = {}

    settings["seed"] = 0      # Random seed
    settings["nx"] = 26       # Number of cells in each direction

    # Prior statistics (Matérn-type / BiLaplacian prior)
    settings["corr_len"] = 0.3
    settings["std"] = 0.2

    # Uniform range for the mean of the uncertain parameter field m
    settings["m_mean_min"] = 0.0
    settings["m_mean_max"] = 0.0

    # Likelihood specs
    settings["ntargets"] = 26
    settings["rel_noise"] = 0.001

    # Printing and saving
    settings["verbose"] = False
    settings["output_path"] = None
    settings["save_setup"] = False

    return settings


def computeGammaDelta(corr_len, std, alpha=2, ndim=2):
    nu = alpha - 0.5 * float(ndim)
    assert alpha > 0.0, "Alpha must be larger than ndim/2"
    kappa = math.sqrt(8.0 * nu) / corr_len
    gamma = (
        math.sqrt(math.gamma(nu) / math.gamma(alpha))
        / (math.pow(4.0 * math.pi, 0.25 * float(ndim)) * math.pow(kappa, nu) * std)
    )
    delta = kappa * kappa * gamma
    return gamma, delta


# Domain
L = 1.0


class BottomBoundary(dl.SubDomain):
    def inside(self, x, on_boundary):
        return on_boundary and dl.near(x[1], 0.0)


def make_source_term(mesh):
    """
    f(x1, x2) = exp(-4 * (0.75 - x1)^2) * cos^2(8 * pi * x1)
    """
    f_expr = dl.Expression(
        "exp(-4.0 * pow(0.75 - x[0], 2)) * pow(cos(8.0 * pi * x[0]), 2)",
        degree=4,
        pi=np.pi,
    )
    return dl.interpolate(f_expr, dl.FunctionSpace(mesh, "Lagrange", 1))


def pde_varf(u, m, p, f):
    """
    Weak form for:
      -div(exp(m) * grad(u)) + u^3 = f  in Omega
      u = 0                              on Gamma_b (bottom edge)
      exp(m) * grad(u) . n = 0           on Gamma_c (remaining boundary)
    """
    a = dl.exp(m)
    F = (
        dl.inner(a * dl.grad(u), dl.grad(p)) * dl.dx
        + (u ** 3) * p * dl.dx
        - f * p * dl.dx
    )
    return F


def set_prior_mean_scalar(prior, Vh_param, mean_val):
    """
    Sets `prior.mean` to a spatially uniform constant `mean_val` on `Vh_param`.
    """
    mean_vec = dl.interpolate(dl.Constant(float(mean_val)), Vh_param).vector()
    prior.mean.zero()
    prior.mean.axpy(1.0, mean_vec)


def nrd_model(mpi_comm, settings):
    """
    Create the nonlinear reaction-diffusion hIPPYlib model class.
    """
    np.random.seed(settings["seed"])

    output_path = settings["output_path"]
    if settings["save_setup"] and output_path is None:
        raise Exception("The output path is not set in the model setting.")
    if settings["save_setup"] and not os.path.exists(os.path.join(output_path, "bip_setup")):
        os.makedirs(os.path.join(output_path, "bip_setup"), exist_ok=True)

    nx = settings["nx"]
    mesh = dl.RectangleMesh(mpi_comm, dl.Point(0.0, 0.0), dl.Point(L, L), nx, nx)

    Vh1 = dl.FunctionSpace(mesh, "Lagrange", 1)
    Vh2 = dl.FunctionSpace(mesh, "Lagrange", 1)
    Vh = [Vh1, Vh2, Vh1]

    bottom_domain = BottomBoundary()
    bc = [dl.DirichletBC(Vh1, dl.Constant(0.0), bottom_domain)]
    bc0 = [dl.DirichletBC(Vh1, dl.Constant(0.0), bottom_domain)]

    f = make_source_term(mesh)
    varf = lambda u, m, p: pde_varf(u, m, p, f)

    pde = hp.PDEVariationalProblem(Vh, varf, bc, bc0, is_fwd_linear=False)

    # Note: computeGammaDelta expects standard deviation; if 0.2 is variance rather than std,
    # use math.sqrt(0.2) for std.
    corr_len = settings["corr_len"]
    std = settings["std"]
    gamma, delta = computeGammaDelta(corr_len, std)

    m_mean_min = settings.get("m_mean_min", 0.0)
    m_mean_max = settings.get("m_mean_max", 0.0)
    initial_mean = float(np.random.uniform(m_mean_min, m_mean_max))
    mean_vec = dl.interpolate(dl.Constant(initial_mean), Vh[hp.PARAMETER]).vector()

    prior = hp.BiLaplacianPrior(
        Vh[hp.PARAMETER], gamma, delta, mean=mean_vec, Theta=None, robin_bc=True
    )

    ntargets = settings["ntargets"]
    rel_noise = settings["rel_noise"]
    x_targets = np.linspace(0.0, L, ntargets)
    y_targets = np.linspace(0.0, L, ntargets)
    targets = np.array([(xi, yi) for xi in x_targets for yi in y_targets])

    observable = gmc.PointwiseObservation(Vh[hp.STATE], targets)

    mtrue = true_parameter(prior, random=True)
    utrue = pde.generate_state()
    x = [utrue, mtrue, None]

    pde.solveFwd(x[hp.STATE], x)
    observable_prediction = observable.eval(x)

    max_val = np.max(np.abs(observable_prediction))
    noise_std_dev = rel_noise * max_val
    data = observable_prediction + np.random.normal(
        scale=noise_std_dev, size=observable_prediction.shape
    )
    noise_precision = np.diag(1.0 / (noise_std_dev ** 2) * np.ones_like(data))
    misfit = gmc.ObservableMisfit(Vh, observable, data=data, noise_precision=noise_precision)

    model = hp.Model(pde, prior, misfit)
    model.set_parameter_mean = lambda val: set_prior_mean_scalar(
        model.prior, Vh[hp.PARAMETER], val
    )
    return model, mtrue


class LogPermField(dl.UserExpression):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    def inside_ring(self, x, length):
        dist_sq = (x[0] - 0.8 * length) ** 2 + (x[1] - 0.2 * length) ** 2
        return (
            (dist_sq <= (0.6 * length) ** 2)
            and (dist_sq >= (0.5 * length) ** 2)
            and x[1] >= 0.2 * length
            and x[0] <= 0.8 * length
        )

    def inside_square(self, x, length):
        return (
            x[0] >= 0.6 * length
            and x[0] <= 0.8 * length
            and x[1] >= 0.2 * length
            and x[1] <= 0.4 * length
        )

    def eval(self, value, x):
        if self.inside_ring(x, 1.0) or self.inside_square(x, 1.0):
            value[0] = 3.0
        else:
            value[0] = -3.0

    def value_shape(self):
        return ()


def true_parameter(prior, random=True):
    if random:
        noise = dl.Vector(prior.R.mpi_comm())
        prior.init_vector(noise, "noise")
        hp.parRandom.normal(1.0, noise)
        mtrue = dl.Vector(prior.R.mpi_comm())
        prior.init_vector(mtrue, 0)
        prior.sample(noise, mtrue)
        return mtrue
    else:
        mtrue_expression = LogPermField()
        mtrue_func = dl.interpolate(mtrue_expression, prior.Vh)
        return mtrue_func.vector()
