"""Finite-element forward model of tumor growth 



Two discretizations are available:
* legacy: the staggered residuals and coefficients in the supplied script;
* phase_field: a mixed tumor/chemical-potential formulation with positive
  nutrient diffusion, nutrient consumption and a gradient-energy term.

"""
from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple, Optional, Sequence, Union

import dolfin as df
import numpy as np

LOGGER = logging.getLogger(__name__)
Field = Union[float, np.ndarray, df.Function]


@dataclass(frozen=True)
class TumorConfig:
    """Time integration, material coefficients and solver settings.

    Defaults follow manuscript Section 4.5 and Supplementary Table S7.
    ``interface_length`` is H, not H squared, and must be provided explicitly
    for the phase_field formulation. Units must match the mesh coordinates.
    """

    dt: float = 1.0
    num_steps: int = 240
    nutrient_diffusivity: float = 1.0  # M
    nutrient_consumption: float = 10.0  # R
    potential_coefficient: float = 0.025  # K
    interface_length: Optional[float] = 0.01  # H (phase_field only)
    nutrient_boundary: Optional[float] = 0.5  # None: zero normal flux
    formulation: str = "phase_field"
    linear_solver: str = "lu"
    newton_atol: float = 1.0e-9
    newton_rtol: float = 1.0e-8
    newton_maxiter: int = 50
    log_every: int = 0
    state_degree: int = 2

    def __post_init__(self) -> None:
        if not np.isfinite(self.dt) or self.dt <= 0:
            raise ValueError("dt must be finite and positive.")
        if not isinstance(self.num_steps, int) or self.num_steps < 1:
            raise ValueError("num_steps must be a positive integer.")
        if self.formulation not in {"legacy", "phase_field"}:
            raise ValueError("Unknown tumor formulation.")
        for name in ("nutrient_diffusivity", "nutrient_consumption", "potential_coefficient"):
            value = getattr(self, name)
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative.")
        if self.formulation == "phase_field" and (
            self.interface_length is None or not np.isfinite(self.interface_length)
            or self.interface_length <= 0
        ):
            raise ValueError("phase_field requires a positive interface_length (H).")
        if self.nutrient_boundary is not None and (
            not np.isfinite(self.nutrient_boundary) or self.nutrient_boundary < 0
        ):
            raise ValueError("nutrient_boundary must be nonnegative or None.")
        if (not np.isfinite(self.newton_atol) or not np.isfinite(self.newton_rtol)
                or self.newton_atol <= 0 or self.newton_rtol <= 0
                or self.newton_maxiter < 1 or self.log_every < 0):
            raise ValueError("Invalid solver tolerances or iteration settings.")

    @property
    def final_time(self) -> float:
        """Final time, measured relative to t=0."""
        return self.dt * self.num_steps


class TumorState(NamedTuple):
    """Independent scalar CG1 Functions, in neural-operator output order."""

    u_T: df.Function
    u_T_minus_1: df.Function
    n_T: df.Function

    def as_array(self) -> np.ndarray:
        """Return shape (3, n_dofs), in scalar CG1 DOF order."""
        return np.stack([field.vector().get_local() for field in self], axis=0)


def _require_serial(mesh: df.Mesh) -> None:
    if df.MPI.size(mesh.mpi_comm()) != 1:
        raise NotImplementedError("Use one MPI rank; array I/O assumes serial DOF ordering.")


def _read_grayscale(path: Union[str, Path]) -> np.ndarray:
    import cv2

    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"Cannot read grayscale image: {path}")
    return image


def _largest_contour(mask: np.ndarray) -> np.ndarray:
    import cv2

    # [-2] works with both OpenCV 3 and OpenCV 4 return conventions.
    contours = cv2.findContours(mask.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[-2]
    if not contours:
        raise ValueError("No foreground contour found in mask.")
    contour = max(contours, key=cv2.contourArea)
    if cv2.contourArea(contour) <= 0:
        raise ValueError("Foreground contour has zero area.")
    return contour


def mesh_from_brain_mask(
    brain_mask: Union[str, Path],
    resolution: int = 64,
    threshold: int = 50,
    contour_tolerance: float = 1.5,
    pixel_spacing=(1.,1.),
) -> df.Mesh:
    """Build a 2-D triangular brain mesh in image-pixel coordinates.

    Uses the largest external contour, morphological closing, and polygon
    simplification as in the source script. Holes and disconnected regions
    are not retained. mshr and OpenCV are needed only for image preprocessing.
    """
    import cv2
    import mshr

    if resolution < 1 or not 0 <= threshold <= 255 or contour_tolerance < 0 or np.any(np.asarray(pixel_spacing)<=0):
        raise ValueError("Invalid mesh generation settings.")
    image = _read_grayscale(brain_mask)
    binary = cv2.inRange(image, threshold, 255)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    contour = _largest_contour(binary)
    polygon = cv2.approxPolyDP(contour, contour_tolerance, True).reshape(-1, 2)
    if len(polygon) < 3:
        raise ValueError("Simplified brain contour has fewer than three points.")
    xy = polygon.astype(float)
    xy[:, 1] = image.shape[0] - 1 - xy[:, 1]
    # Orient the polygon counterclockwise in Cartesian coordinates.
    signed_area = np.sum(xy[:, 0] * np.roll(xy[:, 1], -1)
                         - xy[:, 1] * np.roll(xy[:, 0], -1))
    if signed_area < 0:
        xy = xy[::-1]
    points = [df.Point(float(x), float(y)) for x, y in xy]
    mesh = mshr.generate_mesh(mshr.Polygon(points), resolution)
    mesh.coordinates()[:]*=np.asarray(pixel_spacing,dtype=float)
    _require_serial(mesh)
    return mesh


def initial_fields_from_mask(
    V: df.FunctionSpace,
    tumor_mask: Union[str, Path],
    *,
    brain_mask: Optional[Union[str, Path]] = None,
    smoothing: float = 2.5,
    pixel_spacing=(1.,1.),
) -> tuple[df.Function, df.Function, df.Function]:
    """Initialize u, n, and legacy auxiliary field z on one common mesh.

    Preserves the source's sigmoid tumor profile (inside=1, outside=0.05)
    and piecewise nutrient/auxiliary values (inside=0.4, outside=0.5).
    The smoothing parameter is the sigmoid length in pixels.
    """
    import cv2

    _require_serial(V.mesh())
    if not np.isfinite(smoothing) or smoothing <= 0:
        raise ValueError("smoothing must be finite and positive.")
    image = _read_grayscale(tumor_mask)
    if brain_mask is not None and _read_grayscale(brain_mask).shape != image.shape:
        raise ValueError("Brain and tumor masks must have the same image dimensions.")
    _, binary = cv2.threshold(image, 127, 255, cv2.THRESH_BINARY)
    contour = _largest_contour(binary)
    coords = V.tabulate_dof_coordinates().reshape((-1, 2))/np.asarray(pixel_spacing)
    distances = np.array([
        cv2.pointPolygonTest(contour, (float(x), float(image.shape[0] - 1 - y)), True)
        for x, y in coords
    ])
    sigmoid = 1.0 / (1.0 + np.exp(-np.clip(distances / smoothing, -700, 700)))
    tumor = 0.05 + 0.90 * sigmoid
    nutrient = np.full_like(distances, 0.5)
    return (_make_field(V, tumor, "u_0"), _make_field(V, nutrient, "n_0"),
            _make_field(V, nutrient, "z_0"))


def _make_field(V: df.FunctionSpace, values: Field, name: str) -> df.Function:
    """Copy a scalar, scalar FE function or DOF array into a fresh function."""
    field = df.Function(V)
    if isinstance(values, df.Function):
        if values.ufl_shape != () or values.function_space().mesh().id() != V.mesh().id():
            raise ValueError(f"{name} must be a scalar function on the model mesh.")
        if values.function_space().id() == V.id():
            field.assign(values)
        else:
            field.assign(df.interpolate(values, V))
    else:
        array = np.asarray(values, dtype=float)
        if array.ndim == 0:
            array = np.full(V.dim(), float(array))
        if array.shape != (V.dim(),):
            raise ValueError(f"{name} must have shape ({V.dim()},), got {array.shape}.")
        field.vector().set_local(array)
        field.vector().apply("insert")
    if not np.isfinite(field.vector().get_local()).all():
        raise ValueError(f"{name} contains nonfinite values.")
    field.rename(name, name)
    return field


class TumorModel:
    """Reusable deterministic forward solver with fixed mesh and initial data.

    P2 state solves are restricted to the P1 vertex grid for ML interoperability.

    Parameters are physical, nonnegative D and G; logarithmic inputs must be
    exponentiated by the caller. Each solve starts from the same initial data.
    """

    def __init__(self, V: df.FunctionSpace, u0: Field, n0: Field,
                 z0: Optional[Field] = None, config: Optional[TumorConfig] = None):
        _require_serial(V.mesh())
        element = V.ufl_element()
        if element.family() != "Lagrange" or element.degree() != 1 or element.value_shape() != ():
            raise ValueError("The shared parameter/output grid must be scalar CG1.")
        self.V = V
        self.mesh = V.mesh()
        self.config = config if config is not None else TumorConfig()
        self.V_param = df.VectorFunctionSpace(self.mesh, "CG", 1, dim=2)
        self._u0 = _make_field(V, u0, "u_0")
        self._n0 = _make_field(V, n0, "n_0")
        self._z0 = _make_field(V, n0 if z0 is None else z0, "z_0")
        u_values = self._u0.vector().get_local()
        if np.any((u_values < 0) | (u_values > 1)):
            raise ValueError("Initial tumor volume fraction must lie in [0, 1].")
        if np.any(self._n0.vector().get_local() < 0):
            raise ValueError("Initial nutrient must be nonnegative.")

    @classmethod
    def from_masks(cls, brain_mask: Union[str, Path], tumor_mask: Union[str, Path], *,
                   resolution: int = 64, smoothing: float = 2.5,
                   config: Optional[TumorConfig] = None, pixel_spacing=(1.,1.)) -> "TumorModel":
        """Generate the mesh exactly once and initialize every field on it."""
        mesh = mesh_from_brain_mask(brain_mask, resolution=resolution,pixel_spacing=pixel_spacing)
        V = df.FunctionSpace(mesh, "CG", 1)
        u0, n0, z0 = initial_fields_from_mask(V, tumor_mask, brain_mask=brain_mask,
                                               smoothing=smoothing,pixel_spacing=pixel_spacing)
        return cls(V, u0, n0, z0, config=config)

    def _parameters(self, m: Union[Sequence[Field], np.ndarray, df.Function]) -> tuple[df.Function, df.Function]:
        if isinstance(m, df.Function):
            if m.ufl_shape != (2,) or m.function_space().mesh().id() != self.mesh.id():
                raise ValueError("Combined parameter must have two components on the model mesh.")
            m = m.split(deepcopy=True)
        if len(m) != 2:
            raise ValueError("Provide m=(D, G), or an array of shape (2, n_dofs).")
        D = _make_field(self.V, m[0], "D")
        G = _make_field(self.V, m[1], "G")
        if any(np.any(f.vector().get_local() < 0) for f in (D, G)):
            raise ValueError("D and G must be nonnegative physical parameters.")
        return D, G

    def pack_parameters(self, m: Union[Sequence[Field], np.ndarray, df.Function]) -> df.Function:
        """Pack (D,G) into the model's vector CG1 space without guessing DOF layout."""
        D, G = self._parameters(m)
        combined = df.Function(self.V_param)
        df.FunctionAssigner(self.V_param, [self.V, self.V]).assign(combined, [D, G])
        combined.rename("m", "D, G")
        return combined

    def solve(self, m: Union[Sequence[Field], np.ndarray, df.Function]) -> TumorState:
        """Evaluate the forward operator; return three independent FE fields.

        Accepted inputs: tuple (D,G) of constants, DOF arrays or scalar FE
        functions; a (2,n_dofs) array; or a two-component FE function.
        """
        D, G = self._parameters(m)
        if self.config.formulation == "phase_field":
            # One shared forward discretization for dataset generation and inversion.
            from invert_tumor_fe import Physics,TumorTrajectory
            c=self.config
            if not hasattr(self,'_trajectory'):
                physics=Physics(dt=c.dt,steps=c.num_steps,formulation=c.formulation,M=c.nutrient_diffusivity,R=c.nutrient_consumption,K=c.potential_coefficient,H=c.interface_length,nutrient_boundary=c.nutrient_boundary,linear_solver=c.linear_solver,newton_atol=c.newton_atol,newton_rtol=c.newton_rtol,newton_maxiter=c.newton_maxiter,state_degree=c.state_degree)
                self._trajectory=TumorTrajectory(self.V,self._u0.vector().get_local(),self._n0.vector().get_local(),physics)
            f=self._trajectory
            trajectory=f.forward(np.concatenate([D.vector().get_local(),G.vector().get_local()]))
            u,n,_=trajectory[-1][f.obs_indices]
            previous=trajectory[-2][f.obs_indices[0]]
            return TumorState(*[_make_field(self.V,a,k) for a,k in zip((u,previous,n),TumorState._fields)])
        if self.config.formulation == "legacy":
            return self._solve_legacy(D, G)
        return self._solve_phase_field(D, G)

    def solve_array(self, m: Union[Sequence[Field], np.ndarray, df.Function]) -> np.ndarray:
        """Evaluate the operator and return shape (3, n_dofs)."""
        return self.solve(m).as_array()

    def _newton_solver(self, residual, state):
        problem = df.NonlinearVariationalProblem(residual, state, [], df.derivative(residual, state))
        solver = df.NonlinearVariationalSolver(problem)
        prm = solver.parameters["newton_solver"]
        prm["absolute_tolerance"] = self.config.newton_atol
        prm["relative_tolerance"] = self.config.newton_rtol
        prm["maximum_iterations"] = self.config.newton_maxiter
        prm["linear_solver"] = self.config.linear_solver
        prm["error_on_nonconvergence"] = True
        prm["report"] = False
        return solver

    def _linear_solver(self, residual, field, bcs=None):
        problem = df.LinearVariationalProblem(df.lhs(residual), df.rhs(residual), field, bcs or [])
        solver = df.LinearVariationalSolver(problem)
        solver.parameters["linear_solver"] = self.config.linear_solver
        return solver

    def _nutrient_bcs(self):
        value = self.config.nutrient_boundary
        if value is None:
            return []
        return [df.DirichletBC(self.V, df.Constant(value), "on_boundary")]

    def _log_step(self, step, *fields):
        for field in fields:
            if not np.isfinite(field.vector().get_local()).all():
                raise RuntimeError(f"Nonfinite solution at step {step}.")
        if self.config.log_every and (step % self.config.log_every == 0 or step == self.config.num_steps):
            LOGGER.info("Step %d/%d (t=%.4g)", step, self.config.num_steps, step * self.config.dt)

    def _solve_legacy(self, D, G) -> TumorState:
        """Source residuals, including their original signs and time scaling."""
        c, V = self.config, self.V
        dx = df.Measure("dx", domain=self.mesh)
        dt = df.Constant(c.dt)
        M, R, K = (df.Constant(x) for x in (c.nutrient_diffusivity,
                                            c.nutrient_consumption, c.potential_coefficient))
        u_old = _make_field(V, self._u0, "u_old")
        n_old = _make_field(V, self._n0, "n_old")
        z_old = _make_field(V, self._z0, "z_old")
        u, n, z = (df.Function(V) for _ in range(3))
        u_previous = df.Function(V)
        v = df.TestFunction(V)
        a = df.TrialFunction(V)

        # Nutrient -> tumor -> auxiliary field, as in the source time loop.
        # WARNING: the negative diffusion and consumption terms below are
        # retained for reproducibility, not endorsed as physical signs.
        F_n = ((a - n_old) * v - dt * M * df.dot(df.grad(a), df.grad(v))
               - dt * R * u_old * a * v) * dx
        F_u = ((u - u_old) * v
               - dt * D * u**2 * (1.0 - u)**2 * df.dot(df.grad(z_old), df.grad(v))
               - dt * G * u * (1.0 - u) * n * v) * dx
        F_z = (a * v + dt * 3.0 * K * u * v
               - dt * K * (4.0 * u_old**3 - 6.0 * u_old**2 - u_old) * v) * dx
        n_solver = self._linear_solver(F_n, n, self._nutrient_bcs())
        u_solver = self._newton_solver(F_u, u)
        z_solver = self._linear_solver(F_z, z)

        for step in range(1, c.num_steps + 1):
            u_previous.assign(u_old)  # snapshot before overwriting the old state
            try:
                n_solver.solve()
                # Original script creates a zero-initialized u at every step.
                u.vector().zero()
                u.vector().apply("insert")
                u_solver.solve()
                z_solver.solve()
                self._log_step(step, u, n, z)
            except RuntimeError as exc:
                raise RuntimeError(f"Legacy tumor solve failed at step {step}.") from exc
            u_old.assign(u)
            n_old.assign(n)
            z_old.assign(z)
        return self._outputs(u_old, u_previous, n_old)

    def _solve_phase_field(self, D, G) -> TumorState:
        """Alternative PDE with mixed CG1 tumor and chemical-potential fields.

        Nutrient: backward Euler with lagged tumor in the consumption term.
        Tumor and chemical potential: coupled backward Euler; nutrient at the
        current time step. Natural zero-flux BCs for tumor and potential.
        """
        c, V = self.config, self.V
        dx = df.Measure("dx", domain=self.mesh)
        dt = df.Constant(c.dt)
        M, R, K, H = (df.Constant(x) for x in (c.nutrient_diffusivity,
                                               c.nutrient_consumption,
                                               c.potential_coefficient, c.interface_length))
        u_old = _make_field(V, self._u0, "u_old")
        n_old = _make_field(V, self._n0, "n_old")
        n = df.Function(V)
        u_previous = df.Function(V)
        W = df.FunctionSpace(self.mesh, df.MixedElement([V.ufl_element(), V.ufl_element()]))
        state = df.Function(W)
        u, mu = df.split(state)
        v, q = df.TestFunctions(W)
        a, w = df.TrialFunction(V), df.TestFunction(V)
        F_n = ((a - n_old) * w + dt * M * df.dot(df.grad(a), df.grad(w))
               + dt * R * u_old * a * w) * dx
        F_u = ((u - u_old) * v + dt * D * u**2 * (1.0 - u)**2
               * df.dot(df.grad(mu), df.grad(v)) - dt * G * u * (1.0 - u) * n * v) * dx
        F_mu = ((mu - 2.0 * K * u * (2.0 * u**2 - 3.0 * u + 1.0)) * q
                - H**2 * df.dot(df.grad(u), df.grad(q))) * dx
        # Start Newton with the initial tumor and a consistent weak potential.
        mu0 = df.Function(V)
        F_mu0 = ((a - 2.0 * K * u_old * (2.0 * u_old**2 - 3.0 * u_old + 1.0)) * w
                 - H**2 * df.dot(df.grad(u_old), df.grad(w))) * dx
        self._linear_solver(F_mu0, mu0).solve()
        df.FunctionAssigner(W, [V, V]).assign(state, [u_old, mu0])
        unpack = df.FunctionAssigner([V, V], W)
        mu_field = df.Function(V)
        n_solver = self._linear_solver(F_n, n, self._nutrient_bcs())
        state_solver = self._newton_solver(F_u + F_mu, state)
        for step in range(1, c.num_steps + 1):
            u_previous.assign(u_old)
            try:
                n_solver.solve()
                state_solver.solve()
                unpack.assign([u_old, mu_field], state)
                self._log_step(step, u_old, n, mu_field)
            except RuntimeError as exc:
                raise RuntimeError(f"Phase-field tumor solve failed at step {step}.") from exc
            n_old.assign(n)
        return self._outputs(u_old, u_previous, n_old)

    def _outputs(self, u, u_previous, n) -> TumorState:
        return TumorState(_make_field(self.V, u, "u_T"),
                          _make_field(self.V, u_previous, "u_T_minus_1"),
                          _make_field(self.V, n, "n_T"))

    def save(self, output_dir: Union[str, Path], m, result: TumorState) -> None:
        """Export named FE checkpoints, ParaView fields, and arrays for ML."""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        D, G = self._parameters(m)
        with df.XDMFFile(self.mesh.mpi_comm(), str(output_dir / "mesh.xdmf")) as xdmf:
            xdmf.write(self.mesh)
        fields = (D, G, self._u0, self._n0, *result)
        for field in fields:
            name = field.name()
            df.File(str(output_dir / f"{name}.pvd")) << field
            with df.XDMFFile(self.mesh.mpi_comm(), str(output_dir / f"{name}.xdmf")) as xdmf:
                xdmf.write_checkpoint(field, name, 0, df.XDMFFile.Encoding.HDF5, False)
        if self.config.formulation == "legacy":
            with df.XDMFFile(self.mesh.mpi_comm(), str(output_dir / "z_0.xdmf")) as xdmf:
                xdmf.write_checkpoint(self._z0, "z_0", 0, df.XDMFFile.Encoding.HDF5, False)
        np.savez_compressed(
            output_dir / "solution.npz",
            m=np.stack([D.vector().get_local(), G.vector().get_local()]),
            outputs=result.as_array(),
            D=D.vector().get_local(), G=G.vector().get_local(),
            u_T=result.u_T.vector().get_local(),
            u_T_minus_1=result.u_T_minus_1.vector().get_local(),
            n_T=result.n_T.vector().get_local(),
            u_0=self._u0.vector().get_local(), n_0=self._n0.vector().get_local(),
            z_0=self._z0.vector().get_local(),
            dof_coordinates=self.V.tabulate_dof_coordinates(),
            vertex_to_dof=df.vertex_to_dof_map(self.V),
            mesh_coordinates=self.mesh.coordinates(), mesh_cells=self.mesh.cells(),
            dt=self.config.dt, num_steps=self.config.num_steps,
            final_time=self.config.final_time,
            previous_time=self.config.final_time - self.config.dt,
            input_names=np.array(["D", "G"]),
            output_names=np.array(TumorState._fields),
            formulation=self.config.formulation, state_degree=self.config.state_degree,
        )
        # Record all coefficients and solver choices for reproducibility.
        import json
        from dataclasses import asdict
        (output_dir / "config.json").write_text(json.dumps(asdict(self.config), indent=2) + "\n")


def main() -> None:
    """Run one forward simulation from the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--brain-mask", type=Path, required=True)
    parser.add_argument("--tumor-mask", type=Path, required=True, help="Initial tumor mask")
    parser.add_argument("--output-dir", type=Path, default=Path("output/tumor"))
    parser.add_argument("--resolution", type=int, default=64)
    parser.add_argument("--pixel-spacing",type=float,nargs=2,default=(1.,1.))
    parser.add_argument("--state-degree",type=int,choices=(1,2),default=2)
    parser.add_argument("--smoothing", type=float, default=2.5)
    parser.add_argument("--dt", type=float, default=1.0)
    parser.add_argument("--num-steps", type=int, default=240)
    parser.add_argument("--formulation", choices=["legacy", "phase_field"], default="phase_field")
    parser.add_argument("--interface-length", type=float, default=0.01)
    parser.add_argument("--nutrient-no-flux", action="store_true")
    parser.add_argument("--D", type=float, default=float(np.exp(-3.3)), help="Constant physical mobility")
    parser.add_argument("--G", type=float, default=float(np.exp(-5.0)), help="Constant physical proliferation")
    parser.add_argument("--parameters", type=Path,
                        help="Optional .npy array of shape (2,n_dofs) on this exact CG1 mesh")
    parser.add_argument("--linear-solver", default="lu")
    parser.add_argument("--log-every", type=int, default=50)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    config = TumorConfig(dt=args.dt, num_steps=args.num_steps, formulation=args.formulation,
                         interface_length=args.interface_length,
                         nutrient_boundary=None if args.nutrient_no_flux else 0.5,
                         linear_solver=args.linear_solver, log_every=args.log_every,state_degree=args.state_degree)
    model = TumorModel.from_masks(args.brain_mask, args.tumor_mask, resolution=args.resolution,
                                  smoothing=args.smoothing, config=config,pixel_spacing=args.pixel_spacing)
    # Arrays are meaningful only on the identical mesh and DOF ordering.
    m = (args.D, args.G) if args.parameters is None else np.load(args.parameters, allow_pickle=False)
    if config.formulation == "legacy":
        LOGGER.warning("Using source residuals with negative nutrient diffusion/consumption signs.")
    LOGGER.info("Scalar CG1 DOFs: %d; final time: %g", model.V.dim(), config.final_time)
    result = model.solve(m)
    model.save(args.output_dir, m, result)
    LOGGER.info("Saved outputs with shape %s to %s", result.as_array().shape, args.output_dir)


if __name__ == "__main__":
    main()
