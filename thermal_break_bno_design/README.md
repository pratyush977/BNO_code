# Thermal-break design with trained Bayesian neural operators

Risk-averse topology optimization of the six-field, displacement-controlled
thermal-break mixture model. The forward map and the sample QoI derivatives are
computed with PyTorch, while the outer algorithm calls hIPPYlib 3.1's
`ReducedSpaceNewtonCG`. No FE PDE forward/adjoint/incremental solves are used.

## Requirements

- Python environment with legacy DOLFIN/FEniCS 2019.1, FIAT, PETSc/MUMPS and
  hIPPYlib 3.1 (same environment as the preceding FE code).
- NumPy, SciPy and PyTorch >= 2.0 (a recent 2.x version is recommended).
- Original `topology_data/` directory and the trained checkpoint. For RI-BNO,
  also supply `gp_results/`. These large training artifacts and the original
  mesh are not bundled. The driver reads the exact mesh and material constants
  from the dataset; it verifies the stored FE coordinates, mixed DOF maps,
  boundary layout and checkpoint reduction fingerprint.
- Serial DOLFIN. PyTorch inference and derivatives can use CPU or CUDA.

The package includes unchanged shared modules from the preceding FE/BNO/GP
stages so it can be extracted separately. For an existing repository, the new
files are `run_BNO_mixture.py`, `bno_design_model.py`, `torch_postprocess.py`,
`gp_mean.py`, `surrogate_risk.py` and `test_bno_design.py`.

## Quick start

```bash
python run_BNO_mixture.py --data topology_data \
    --checkpoint bno_results/bno_checkpoint.pt --output bno_smoke \
    --n-samples 1 --stages 1 --max-iter 3 --cg-max-iter 5 \
    --check-qoi --check-derivatives
```

Use a new output directory each time. Use the same fixed latent GRF samples as
FE optimization to compare designs. The array must be in the exact original
CG1 input DOF order (the file alone has no mesh fingerprint).

```bash
python run_BNO_mixture.py --data topology_data \
    --checkpoint bno_results/bno_checkpoint.pt --output vbno_design \
    --samples fe_design/uncertainty_samples.npy --n-samples 100 \
    --alpha-Q .95 --alpha-f .95 --exponent 2 --threshold .01 \
    --beta 5e-5 --penalty 1 --penalty-factor 10 --stages 4 \
    --max-iter 50 --cg-max-iter 50 --device cuda
```

RI-BNO: change the checkpoint and add `--gp gp_results`:

```bash
python run_BNO_mixture.py --data topology_data \
    --checkpoint ri_bno_results/ri_bno_checkpoint.pt --gp gp_results \
    --output ri_bno_design --samples fe_design/uncertainty_samples.npy \
    --n-samples 100 --device cuda --stages 4
```

## Mathematical and numerical choices

- `y` is the unconstrained optimizer variable; physical nodal design `z =
  sigmoid(y)`. The material at the input nodes is
  `phi = sigmoid(logit(phi_min) + (1-z)*(logit(phi_max)-logit(phi_min)) + m)`.
  Here `m` denotes the fixed latent Gaussian realization, not the BNO's input.
  No clipping of the material field is done. Values outside the training range
  are reported at the final design; extrapolation can invalidate the surrogate.
- Both phases' prescribed displacements are explicitly restored in the decoded
  fields by differentiable indexed replacement. Thermal and mechanical fields
  retain the native FE ordering when exported. All input/output vertex maps
  are checked against the actual FE coordinates and component subspaces.
- Thermal and stress QoIs are integrated using CG1 tetrahedral shape gradients
  and quadrature, in PyTorch. Hydrostatic pressure and the volumetric Lamé
  terms cancel from the deviatoric stress; the BNO still predicts pressure.
  The default uses the same FIAT default reference quadrature convention as
  legacy FFC with the stored quadrature degree. `--check-qoi` compares the
  Torch and UFL integrals on the **same predicted state**, not an FE solution.
- The original FE optimizer evaluates the material sigmoid at quadrature points
  from interpolated design and latent fields. Training uses CG1 nodal material
  fields. By default `--material-quadrature symbolic` matches the original
  FE QoI convention; `--material-quadrature nodal` integrates the CG1 field
  supplied to the BNO. These agree only in special cases. For a strictly
  matched nodal-discretization FE baseline, the FE residual and QoIs must both
  use the same nodal map with its chain-rule derivatives. The original FE
  symbolic map is left unchanged in this package. Quadrature degree can be
  increased for nonlinear material mapping; `--quadrature-rule duffy` is a
  standalone Gauss-Jacobi rule and can differ for nonpolynomial integrands.
- Smooth SAA CVaR with eliminated scalar thresholds is shared with FE design.
  The same stress power/root, positive-part squared constraint penalty,
  H1 regularization and exact logistic chain rule are used. Autograd produces
  the two per-sample gradients and Hessian-vector products. Analytical CVaR
  and regularization chain rules assemble the reduced risk derivatives. The
  preconditioner is Helmholtz, not a gradient filter. The penalty is C1 and
  piecewise C2; at the constraint kink the inactive second derivative is used.
- MAP weights are the default (`--weight-mode map`), so the risk is over
  material randomness only. `--weight-mode posterior --n-weight-draws 8`
  draws a fixed bank from the Laplace weight posterior and forms its Cartesian
  product with the material samples. This multiplies cost by the draw count;
  each pair is equally weighted. The weight bank is saved and never resampled
  during line search, CG or continuation.
- RI-BNO uses the full spatial **conditional GP mean** (including outside-POD
  corrections), with an algebraically equivalent separable kernel evaluation
  that supports second derivatives in the material input. GP covariance is
  not sampled or integrated in this design script, even in posterior mode.
  Do not describe the result as fully marginalized RI-BNO predictive risk.
  `--cache-gp-spatial` optionally caches large fixed spatial kernels. By
  default it recomputes them in chunks to reduce memory use.
- For memory efficiency, sample risk derivatives are streamed, never storing
  all sample-state/gradient arrays. Per-sample forward graphs are recomputed
  at each Hessian action. `--cell-chunk` controls temporary cell activation
  size; PyTorch non-reentrant checkpointing is enabled by default. Large
  sample sets and exact Newton-CG remain computationally expensive. The
  generated latent GRF matrix and the network bases still occupy memory.
- Optimization uses the same provisional stress exponent (2), threshold
  (0.01) and risk settings as the preceding FE driver. Calibrate mechanical
  threshold and use identical loading/units before comparing results. No
  surrogate result certifies FE safety; re-evaluate the optimized design
  using independent FE uncertainty realizations.

## Outputs

`settings.json` includes checkpoint and reduction hashes, model config, fixed
sample provenance and uncertainty mode; `complete` is true only after exports.
The main outputs are `optimized_design.npy/.pvd`, `unconstrained_design.npy`,
`nominal_fiber_fraction.pvd`, `sample_qoi.npy` (columns Q and g),
`sample_indices.npy` (material row, weight row or -1 for MAP),
`uncertainty_samples.npy`, optional `weight_draws.npy`, `history.json`,
`stages.json`, `summary.json`, and representative six-field NumPy/ParaView
predictions. The optional checks save `qoi_check.json` and
`derivative_check.json`. A sampled feasible design and solver convergence
are reported separately. The summary also reports a physical projected
(coefficient) gradient diagnostic because logistic saturation can hide a
large physical gradient. Sample tail estimates need enough material draws.

## Tests

```bash
python test_bno_design.py
```

Dependency-light tests use PyTorch, NumPy and SciPy and verify tetrahedral
geometry and quadrature, analytical affine QoIs, first/second derivatives with
chunk checkpointing, the exact separable GP mean and its Hessian, and smooth
CVaR plus penalty derivatives. They do not require the original thermal-break
mesh or DOLFIN. All five tests passed in the development environment (CPU).
The real FE-layout checks, FIAT/UFL comparison, hIPPYlib integration and
production design convergence must be verified in the target environment.
