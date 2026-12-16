"""Residual-informed a posteriori error estimation for the final tumor field.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import logging
from pathlib import Path

import numpy as np
import dolfin as df
from scipy.spatial import cKDTree

LOGGER = logging.getLogger(__name__)
TARGETS = ("u_T", "u_T_minus_1", "n_T")


@dataclass(frozen=True)
class ResidualConfig:
    """Parameters of the final-time residual; match the forward FE model."""

    dt: float
    K: float
    H: float
    linear_solver: str = "lu"
    state_degree: int = 2

    def __post_init__(self):
        if not all(np.isfinite(x) for x in (self.dt, self.K, self.H)):
            raise ValueError("Residual parameters must be finite.")
        if self.dt <= 0 or self.K < 0 or self.H <= 0:
            raise ValueError("Require dt > 0, K >= 0 and H > 0.")


@dataclass
class ErrorEstimate:
    """Independent FE fields and algebraic residual diagnostics."""

    u_pred: df.Function
    u_previous: df.Function
    nutrient: df.Function
    mu_pred: df.Function
    e_est: df.Function
    delta_mu: df.Function
    u_corrected: df.Function
    residual_before: float
    residual_after: float
    linear_relative_residual: float


class TumorErrorEstimator:
    
    

    def __init__(self, V: df.FunctionSpace, config: ResidualConfig):
        self.V, self.config = V, config
        self.mesh = V.mesh()
        if df.MPI.size(self.mesh.mpi_comm()) != 1:
            raise ValueError("This implementation expects a serial FE mesh.")
        element = V.ufl_element()
        if element.family() != "Lagrange" or element.degree() != 1 or element.value_shape() != ():
            raise ValueError("Expected a scalar CG1 function space.")
        self.S = V if config.state_degree==1 else df.FunctionSpace(self.mesh,'CG',config.state_degree)
        S=self.S; se=S.ufl_element()
        self.W = df.FunctionSpace(self.mesh, df.MixedElement([se,se]))
        self.pack = df.FunctionAssigner(self.W, [S,S])
        self.unpack = df.FunctionAssigner([S,S], self.W)
        self.dx = df.Measure("dx", domain=self.mesh)
        self.D, self.G = df.Function(V), df.Function(V)
        self.u_previous, self.nutrient = df.Function(S), df.Function(S)
        self.state = df.Function(self.W)
        self.mu = df.Function(S)
        self.u_scalar = df.Function(S)
        dt, K, H = (df.Constant(x) for x in (config.dt, config.K, config.H))
        self.K, self.H = K, H
        u, mu = df.split(self.state)
        v, q = df.TestFunctions(self.W)
        # R_u = ((u-u^-)/dt - G*u*(1-u)*n, v) + (D*a(u)*grad(mu), grad(v)).
        self.F_u = (((u-self.u_previous)/dt - self.G*u*(1-u)*self.nutrient)*v
                    + self.D*u**2*(1-u)**2*df.inner(df.grad(mu), df.grad(v))) * self.dx
        # R_mu = (mu-f'(u), q) - H^2*(grad(u),grad(q)).
        self.F_mu = ((mu-self.potential(u))*q
                     - H**2*df.inner(df.grad(u),df.grad(q))) * self.dx
        self.residual = self.F_u + self.F_mu
        self.jacobian = df.derivative(self.residual, self.state, df.TrialFunction(self.W))
        # Recover the weak chemical potential using the scalar mass matrix.
        a, b = df.TrialFunction(S), df.TestFunction(S)
        self.mass = df.assemble(a*b*self.dx)
        self.mass_solver = df.LUSolver(self.mass)
        self.mu_rhs = (self.potential(self.u_scalar)*b
                       + H**2*df.inner(df.grad(self.u_scalar),df.grad(b))) * self.dx
        # A separate scalar residual allows mesh-consistent diagnostics in V*.
        self.scalar_residual = (((self.u_scalar-self.u_previous)/dt
                                 - self.G*self.u_scalar*(1-self.u_scalar)*self.nutrient)*b
                                + self.D*self.u_scalar**2*(1-self.u_scalar)**2
                                *df.inner(df.grad(self.mu),df.grad(b))) * self.dx

    def potential(self, u):
        """Derivative of the double-well potential."""
        return 2*self.K*u*(2*u**2-3*u+1)

    def field(self, values, name):
        """Copy a scalar FE function or a DOF array into this space."""
        f = df.Function(self.V)
        if isinstance(values, df.Function):
            if values.function_space().id() != self.V.id():
                raise ValueError(f"{name}: supply a function on the estimator's V.")
            f.assign(values)
        else:
            x = np.asarray(values, dtype=np.float64)
            if x.ndim == 0:
                x = np.full(self.V.dim(), x.item())
            if x.shape != (self.V.dim(),):
                raise ValueError(f"{name}: expected ({self.V.dim()},), got {x.shape}.")
            f.vector().set_local(x)
            f.vector().apply("insert")
        if not np.isfinite(f.vector().get_local()).all():
            raise ValueError(f"{name} contains nonfinite values.")
        f.rename(name, name)
        return f

    def recover_potential(self, u):
        """Solve (mu,q)=(f'(u),q)+H^2(grad(u),grad(q))."""
        self.u_scalar.assign(u)
        rhs = df.assemble(self.mu_rhs)
        self.mass_solver.solve(self.mu.vector(), rhs)
        return self.mu.copy(deepcopy=True)

    def residual_norm(self):
        """Discrete L2 Riesz-representative norm sqrt(r^T M^{-1} r)."""
        r = df.assemble(self.scalar_residual)
        z = df.Function(self.S)
        self.mass_solver.solve(z.vector(), r)
        return float(np.sqrt(max(r.inner(z.vector()), 0.0)))

    def estimate(self, D, G, u_T, u_T_minus_1, n_T) -> ErrorEstimate:
        """Estimate the final tumor error, without using an FE reference."""
        self.D.assign(self.field(D, "D"))
        self.G.assign(self.field(G, "G"))
        if min(self.D.vector().min(), self.G.vector().min()) < 0:
            raise ValueError("D and G must be nonnegative physical coefficients.")
        u = df.interpolate(self.field(u_T, "u_T_pred"),self.S)
        self.u_previous.assign(df.interpolate(self.field(u_T_minus_1, "u_T_minus_1_pred"),self.S))
        self.nutrient.assign(df.interpolate(self.field(n_T, "n_T_pred"),self.S))
        mu = self.recover_potential(u)
        self.pack.assign(self.state, [u, mu])
        before = self.residual_norm()
        # Differentiate the coupled residual using UFL automatic differentiation.
        A = df.assemble(self.jacobian)
        rhs = df.assemble(-self.residual)
        correction = df.Function(self.W)
        try:
            df.solve(A, correction.vector(), rhs, self.config.linear_solver)
        except RuntimeError as exc:
            raise RuntimeError("Mixed Jacobian solve failed; check parameters, "
                               "prediction and Jacobian conditioning.") from exc
        if not np.isfinite(correction.vector().get_local()).all():
            raise RuntimeError("Mixed Jacobian solve returned nonfinite values.")
        defect = rhs.copy()
        A.mult(correction.vector(), defect)
        defect.axpy(-1.0, rhs)
        relative_defect = float(defect.norm("l2")/max(rhs.norm("l2"), 1e-14))
        e, dmu = df.Function(self.S), df.Function(self.S)
        self.unpack.assign([e, dmu], correction)
        e.rename("e_est", "e_est")
        dmu.rename("delta_mu", "delta_mu")
        corrected = u.copy(deepcopy=True)
        corrected.vector().axpy(1.,e.vector())
        # Recompute mu at the corrected u for the *nonlinear* residual check.
        # This diagnostic is not an extra Newton step.
        self.recover_potential(corrected)
        after = self.residual_norm()
        def restrict(f,name):
            result=df.interpolate(f,self.V); result.rename(name,name); return result
        fields=[restrict(f,name) for f,name in zip((u,self.u_previous,self.nutrient,mu,e,dmu,corrected),('u_T_pred','u_previous','nutrient','mu_T','e_est','delta_mu','u_T_corrected'))]
        return ErrorEstimate(*fields,before,after,relative_defect)


class DofOrdering:
    """Explicit permutation between dataset and runtime CG1 DOF order."""

    def __init__(self, V, coordinates, tolerance=1e-8):
        source = np.asarray(coordinates, dtype=float)
        target = V.tabulate_dof_coordinates().reshape(V.dim(), -1)
        if source.shape != target.shape or not np.isfinite(source).all():
            raise ValueError("Dataset DOF coordinates do not match the FE space dimensions.")
        if not np.isfinite(tolerance) or tolerance <= 0:
            raise ValueError("Coordinate tolerance must be positive.")
        dist, idx = cKDTree(source).query(target)
        if np.max(dist) > tolerance or len(np.unique(idx)) != V.dim():
            raise ValueError("No bijective DOF-coordinate match; use the training mesh.")
        self.to_fe_indices = idx
        self.to_data_indices = np.argsort(idx)

    def to_fe(self, values):
        return np.asarray(values)[..., self.to_fe_indices]

    def to_data(self, values):
        return np.asarray(values)[..., self.to_data_indices]


def mesh_and_coordinates(data, mesh_path=None):
    """Read an XDMF mesh or reconstruct exactly from dataset triangle metadata."""
    points = data.get("mesh_coordinates")
    cells = data.get("mesh_cells")
    if mesh_path is not None:
        mesh = df.Mesh()
        with df.XDMFFile(mesh.mpi_comm(), str(mesh_path)) as xdmf:
            xdmf.read(mesh)
    else:
        if points is None or cells is None:
            raise ValueError("Supply --mesh or store mesh_coordinates and mesh_cells in the dataset.")
        points = np.asarray(points, dtype=float)
        cells = np.asarray(cells, dtype=np.int64)
        if (points.ndim != 2 or points.shape[1] != 2 or cells.ndim != 2
                or cells.shape[1] != 3 or len(cells) == 0 or np.any(cells < 0)
                or np.any(cells >= len(points)) or not np.isfinite(points).all()):
            raise ValueError("Expected valid 2D triangular mesh metadata.")
        mesh = df.Mesh()
        editor = df.MeshEditor()
        editor.open(mesh, "triangle", 2, 2)
        editor.init_vertices(len(points))
        editor.init_cells(len(cells))
        for i, point in enumerate(points):
            editor.add_vertex(i, point)
        for i, cell in enumerate(cells):
            editor.add_cell(i, np.asarray(cell, dtype=np.uintp))
        editor.close()
    coords = data.get("dof_coordinates", data.get("coordinates"))
    if coords is None:
        if points is None or "vertex_to_dof" not in data:
            raise ValueError("Store dataset DOF coordinates to verify field ordering.")
        v2d = np.asarray(data["vertex_to_dof"], dtype=int)
        if not np.array_equal(np.sort(v2d), np.arange(len(points))):
            raise ValueError("Invalid vertex_to_dof permutation.")
        coords = np.empty_like(points)
        coords[v2d] = points
    # If both mesh sources are available, verify connectivity as well as geometry.
    if mesh_path is not None and points is not None and cells is not None:
        dist, idx = cKDTree(points).query(mesh.coordinates())
        if len(idx) != len(points) or len(np.unique(idx)) != len(points) or np.max(dist) > 1e-8:
            raise ValueError("XDMF mesh differs from the dataset mesh vertices.")
        actual = {tuple(sorted(row)) for row in idx[mesh.cells()]}
        expected = {tuple(sorted(row)) for row in np.asarray(cells)}
        if actual != expected:
            raise ValueError("XDMF connectivity differs from dataset connectivity.")
    return mesh, np.asarray(coords)


class SurrogateTriplet:
    """Load the three checkpoints created by train_tumor_bno.py."""

    def __init__(self, training_dir, n_dof, device="cpu", coordinates=None, dt=None):
        import torch
        from train_tumor_bno import load_surrogate

        self.torch = torch
        self.device = device
        self.models = []
        for target in TARGETS:
            folder = Path(training_dir)/target
            model = load_surrogate(folder/"surrogate_lrsfn_laplace.pt", device=device)
            if model.target != target or model.n_dof != n_dof:
                raise ValueError(f"Incompatible surrogate checkpoint for {target}.")
            # Training script stores mesh metadata in the adjacent test archive.
            sidecar = folder/"test_predictions.npz"
            verified = False
            if sidecar.exists():
                with np.load(sidecar, allow_pickle=False) as meta:
                    key = "dof_coordinates" if "dof_coordinates" in meta else "coordinates"
                    if key in meta and coordinates is not None:
                        if meta[key].shape != coordinates.shape or not np.allclose(meta[key], coordinates, rtol=0, atol=1e-8):
                            raise ValueError(f"{target}: training DOF ordering differs from the supplied dataset.")
                        verified = True
                    if "dt" in meta and dt is not None and not np.isclose(float(meta["dt"]), dt):
                        raise ValueError(f"{target}: training time step differs from residual dt.")
                    if "formulation" in meta and str(meta["formulation"].item()) != "phase_field":
                        raise ValueError(f"{target}: training data does not use the phase_field formulation.")
            if not verified:
                LOGGER.warning("%s: no training coordinates to independently verify ordering.", target)
            self.models.append(model)

    def predict(self, m):
        """Return three MAP predictions in the training data's DOF order."""
        m = np.asarray(m, dtype=float)
        if not np.isfinite(m).all() or np.any(m < 0):
            raise ValueError("Supply finite, nonnegative physical D and G fields.")
        outputs = []
        with self.torch.no_grad():
            for model in self.models:
                if model.log_inputs and np.any(m <= 0):
                    raise ValueError("A log-input surrogate requires strictly positive D and G.")
                x = self.torch.as_tensor(m, dtype=model.input_encoder.dtype, device=self.device)
                u = model(x.unsqueeze(0)).squeeze(0).cpu().numpy().astype(np.float64)
                if not np.isfinite(u).all():
                    raise RuntimeError(f"Nonfinite prediction for {model.target}.")
                outputs.append(u)
        return np.stack(outputs)


def run(args):
    if args.start < 0 or (args.count is not None and args.count <= 0) or args.n_export < 0:
        raise ValueError("Invalid sample selection or export count.")
    with np.load(args.data_file, allow_pickle=False) as source:
        # Read arrays once (including optional FE references for diagnostics).
        data = {key: source[key] for key in source.files}
    m = np.asarray(data.get("inputs", data.get("m")), dtype=float)
    if m.ndim == 2 and m.shape[0] == 2:
        m = m[None, ...]
    if m.ndim != 3 or m.shape[1] != 2 or not np.isfinite(m).all():
        raise ValueError("Expected inputs (N,2,n_dof), or one m (2,n_dof).")
    if "input_names" in data and tuple(data["input_names"].astype(str)) != ("D", "G"):
        raise ValueError("Input channels must be D, G.")
    if "output_names" in data and tuple(data["output_names"].astype(str)) != TARGETS:
        raise ValueError("Output channels must be u_T, u_T_minus_1, n_T.")
    if "formulation" in data and str(data["formulation"].item()) != "phase_field":
        raise ValueError("This residual is inconsistent with legacy-formulation data.")
    if "state_degree" in data and int(data["state_degree"])!=args.state_degree: raise ValueError("State-degree mismatch.")
    if "dt" in data and not np.isclose(float(data["dt"]), args.dt):
        raise ValueError("Dataset dt differs from the specified residual dt.")
    mesh, coordinates = mesh_and_coordinates(data, args.mesh)
    V = df.FunctionSpace(mesh, "CG", 1)
    if V.dim() != m.shape[-1]:
        raise ValueError("Input dimensions do not match the FE mesh.")
    order = DofOrdering(V, coordinates)
    config = ResidualConfig(args.dt, args.K, args.H, args.linear_solver, args.state_degree)
    estimator = TumorErrorEstimator(V, config)
    surrogates = SurrogateTriplet(args.training_dir, V.dim(), args.device, coordinates, args.dt)
    end = len(m) if args.count is None else args.start + args.count
    if not args.start < end <= len(m):
        raise ValueError("Requested samples are outside the dataset.")
    ids = np.arange(args.start, end)
    predictions = np.empty((len(ids), 3, V.dim()))
    errors = np.empty((len(ids), V.dim()))
    corrected = np.empty_like(errors)
    diagnostics = np.empty((len(ids), 3))
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    for j, i in enumerate(ids):
        p = surrogates.predict(m[i])
        D, G = order.to_fe(m[i])
        result = estimator.estimate(D, G, *order.to_fe(p))
        predictions[j] = p
        errors[j] = order.to_data(result.e_est.vector().get_local())
        corrected[j] = p[0]+errors[j]
        diagnostics[j] = [result.residual_before, result.residual_after, result.linear_relative_residual]
        LOGGER.info("Sample %d | ||R|| %.4e -> %.4e | linear defect %.3e", i,
                    *diagnostics[j])
        if result.residual_after > result.residual_before:
            LOGGER.warning("Sample %d: nonlinear residual increased after one correction.", i)
        if j < args.n_export:
            folder = out/f"sample_{i:05d}"
            folder.mkdir(exist_ok=True)
            for f in (result.u_pred, result.u_previous, result.nutrient, result.mu_pred,
                      result.e_est, result.delta_mu, result.u_corrected):
                df.File(str(folder/f"{f.name()}.pvd")) << f
    payload = dict(inputs=m[ids], predictions=predictions, e_est=errors,
                   u_T_pred=predictions[:, 0], u_T_minus_1_pred=predictions[:, 1],
                   n_T_pred=predictions[:, 2], u_T_corrected=corrected,
                   sample_indices=ids, dof_coordinates=coordinates,
                   residual_before=diagnostics[:, 0], residual_after=diagnostics[:, 1],
                   linear_relative_residual=diagnostics[:, 2], dt=args.dt, K=args.K, H=args.H,
                   input_names=np.array(["D", "G"]), prediction_names=np.array(TARGETS),
                   formulation=np.array("phase_field"))
    # Optional true FE errors are used only for evaluation, never for e_est.
    if "outputs" in data:
        ref = np.asarray(data["outputs"], dtype=float)
        if ref.ndim == 2 and len(m) == 1:
            ref = ref[None, ...]
        if ref.shape != (len(m), 3, V.dim()):
            raise ValueError("Reference outputs must have shape (N,3,n_dof).")
        true = ref[ids, 0]
        actual_error = true-predictions[:, 0]
        payload.update(u_T_true=true, e_true=actual_error,
                       prediction_relative_l2=np.linalg.norm(actual_error, axis=1)/np.maximum(np.linalg.norm(true, axis=1), 1e-14),
                       corrected_relative_l2=np.linalg.norm(true-corrected, axis=1)/np.maximum(np.linalg.norm(true, axis=1), 1e-14))
    # Preserve runtime mesh connectivity with its vertex-to-*dataset* DOF map.
    payload.update(mesh_coordinates=mesh.coordinates(), mesh_cells=mesh.cells(),
                   vertex_to_dof=order.to_fe_indices[df.vertex_to_dof_map(V)])
    np.savez_compressed(out/"error_dataset.npz", **payload)
    mean_error = estimator.field(order.to_fe(errors.mean(axis=0)), "mean_e_est")
    df.File(str(out/"mean_e_est.pvd")) << mean_error
    (out/"config.json").write_text(json.dumps(vars(args), indent=2, default=str)+"\n")
    LOGGER.info("Saved %d residual-informed observations to %s", len(ids), out)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-file", required=True, help="NPZ containing inputs and mesh/DOF metadata")
    parser.add_argument("--training-dir", default="training_result")
    parser.add_argument("--mesh", help="Optional original brain mesh XDMF")
    parser.add_argument("--output-dir", default="error_data")
    parser.add_argument("--dt", type=float, default=1.0)
    parser.add_argument("--K", type=float, default=0.025)
    parser.add_argument("--H", type=float, default=0.01, help="Interface length, NOT its square; match FE model")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--linear-solver", default="lu")
    parser.add_argument("--state-degree",type=int,choices=(1,2),default=2)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--count", type=int, help="Number of samples; default all remaining")
    parser.add_argument("--n-export", type=int, default=5)
    return parser.parse_args(argv)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    run(parse_args())
