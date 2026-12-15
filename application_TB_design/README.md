# Risk-Averse Design of Fiber-Reinforced Aerogel Thermal Breaks

This application implements FE-, vanilla Bayesian neural operator (vBNO)-, and residual-informed Bayesian neural operator (RI-BNO)-based design for the six-field thermomechanical mixture problem in Example 3 of *Residual-informed Bayesian neural operators for reliable model-based decisions*. The workflow generates FE snapshots around a uniform nominal design, constructs active-subspace (AS) and joint POD bases, trains the preliminary BNO, learns its inadequacy from coupled residual linearizations using sparse variational Gaussian processes (GPs), and trains the final RI-BNO. All three forward models can then be used in risk-averse Newton–CG design; optimized designs are assessed on common independent FE validation samples.

## Repository files

| File | Description |
| --- | --- |
| `mixture_model.py` | Defines the three-phase PDE residual, six state fields, material properties, prescribed displacement conditions, and FE tangent/adjoint operations. |
| `model_config.json` | Holds configurable physical inputs not numerically specified in the supplied manuscript; review these before generating any data. |
| `generate_topology_data.py` | Generates FE snapshots from manufacturing realizations and constructs a covariance-preconditioned AS and joint POD basis, or reuses a preliminary basis. |
| `bno_train.py` | Implements the latent ResNet, LRSFN optimizer, low-rank Laplace approximation, and BNO prediction. |
| `nodal_likelihood.py` | Compresses the full nodal Gaussian likelihood into a small quadratic and estimates data noise through approximate Laplace-EM evidence maximization. |
| `train_bno.py` | Trains the preliminary or vanilla BNO and exports posterior predictions and diagnostics. |
| `pde_error.py` | Computes a six-field a posteriori error estimate using one linearization of the coupled FE residual. |
| `generate_error_dataset.py` | Generates independent residual-informed observations and stores spatial layouts and input-basis Gram matrices. |
| `train_gp_inadequacy.py` | Trains sparse variational GPs with a normalized H¹-type functional kernel and a spatial Matérn-5/2 kernel. |
| `train_ri_bno.py` | Trains the final RI-BNO on independent FE data using the learned GP mean and covariance in the nodal likelihood. |
| `qoi.py` | Computes the squared through-thickness heat-flux integral. |
| `qoi_constraint.py` | Computes the volume-normalized stress-power integral and mechanical constraint derivatives. |
| `risk.py` | Implements smooth sample-average CVaR and its derivative weights and constraint penalty. |
| `reduced_risk.py` | Computes FE risk gradients and Hessian actions from state, adjoint and incremental solves. |
| `reduced_model.py` | Provides the shared reduced-space Newton–CG model interface and derivative checks. |
| `run_FE_mixture.py` | Runs full FE-based risk-averse optimization. |
| `bno_design_model.py` | Loads a trained BNO or RI-BNO and evaluates sample QoIs and design derivatives. |
| `torch_postprocess.py` | Computes differentiable heat flux and von Mises stress using tetrahedral quadrature. |
| `gp_mean.py` | Evaluates the differentiable GP mean correction for RI-BNO optimization. |
| `surrogate_risk.py` | Computes sample-streamed surrogate risk gradients and Hessian actions. |
| `run_BNO_mixture.py` | Runs vBNO- or RI-BNO-based risk-averse optimization using autograd. |
| `validate_designs.py` | Evaluates the three optimized designs with FE on independent common manufacturing realizations and reports risk statistics. |
| `test_manuscript_alignment.py` | Runs dependency-light numerical tests for the sigmoid, stress/flux QoIs, CVaR, kernel, nodal likelihood and noise estimation. |

## Requirements

Python 3.10+ with legacy FEniCS/DOLFIN (2019.1), FIAT, MUMPS, and hIPPYlib for FE computations and reduced-space Newton–CG; NumPy, SciPy, and PyTorch 2.x for training and surrogate evaluation. CUDA is optional. This implementation uses serial FE coefficient ordering; the original study's parallel MPI runtime is not reproduced by this package.

Provide the original `mesh_hole.xdmf` and associated HDF5 mesh data (641,880 linear tetrahedra in the study). **Before running, calibrate the unspecified physical inputs in `model_config.json`**; see [MANUSCRIPT_ALIGNMENT.md](MANUSCRIPT_ALIGNMENT.md). All data and checkpoints must be regenerated because the physical model and reduction artifacts have changed.

## Running the workflow

Run commands from this directory. The commands below use the manuscript's reported training and optimization sample counts; use smaller counts, ranks, and iteration budgets for smoke tests. All output directories must be new. Helper modules are imported automatically.

### 1. Generate the independent FE solution datasets

```bash
# Preliminary RI-BNO data: 512 FE solutions; fit AS/POD on these only.
python generate_topology_data.py --mesh mesh_hole.xdmf --config model_config.json --output topology_pre --n_samples 512 --seed 1234

# Final RI-BNO data: 512 new FE solutions using the original bases.
python generate_topology_data.py --mesh mesh_hole.xdmf --config model_config.json --output topology_fit --n_samples 512 --seed 2345 --basis-data topology_pre

# Vanilla BNO baseline: 2,048 FE solutions and its own bases.
python generate_topology_data.py --mesh mesh_hole.xdmf --config model_config.json --output topology_vbno --n_samples 2048 --seed 3456
```

### 2. Train the preliminary and vanilla BNOs

```bash
python train_bno.py --data topology_pre --output bno_pre --device cuda
python train_bno.py --data topology_vbno --output bno_results --device cuda
```

The default latent dimensions are capped at 25, network width is 100, and the architecture contains 20 affine layers (nine two-layer residual blocks plus input/output layers). The Hessian rank is 30 and the weight prior standard deviation is 0.3. Evidence noise updates and 2,500 posterior draws are enabled by default.

### 3. Estimate residual-informed errors and train the GPs

```bash
# Optional single-observation check
python pde_error.py --data topology_pre --checkpoint bno_pre/bno_checkpoint.pt --output error_check

python generate_error_dataset.py --data topology_pre --checkpoint bno_pre/bno_checkpoint.pt --output error_data --n_train 1024 --seed 5678
python train_gp_inadequacy.py --data error_data --output gp_results --device cuda
```

### 4. Train the final RI-BNO

```bash
python train_ri_bno.py --data topology_pre --final-data topology_fit --gp gp_results --output ri_bno_results --device cuda
```

### 5. Optimize the thermal-break designs

```bash
python run_FE_mixture.py --mesh mesh_hole.xdmf --config model_config.json --output fe_design --n-samples 5000 --seed 4321

python run_BNO_mixture.py --data topology_vbno --checkpoint bno_results/bno_checkpoint.pt --samples fe_design/uncertainty_samples.npy --n-samples 5000 --output vbno_design --device cuda

python run_BNO_mixture.py --data topology_pre --checkpoint ri_bno_results/ri_bno_checkpoint.pt --gp gp_results --samples fe_design/uncertainty_samples.npy --n-samples 5000 --output ri_bno_design --device cuda
```

Defaults: stress exponent 6, critical stress 3.9 MPa, CVaR confidence levels 0.95, H¹ regularization coefficient 1e-4, softplus smoothing 0.01, and fixed common manufacturing realizations. MAP weights (and GP mean for RI-BNO) are used for design. The FE driver uses a disk-backed cache for large state and derivative arrays; ensure adequate scratch space or specify `--cache-dir /path/to/new/cache`. For checks use `--check-derivatives` and, for surrogate optimization, `--check-qoi`.

### 6. Validate all optimized designs independently

```bash
python validate_designs.py --data topology_pre --fe fe_design --vbno vbno_design --ri-bno ri_bno_design --n-samples 5000 --seed 9876 --output fe_validation
```

The output includes `risk_statistics.json` and per-design arrays with columns `Q` (W²/m), `g_MPa`, `r_Q`, and `r_T`. The validation uses Qcr = 2.32 W²/m and a fresh common sample set, following Section 4.6 and Supplementary Section 6.2.

### 7. Run numerical checks

```bash
python -m unittest test_manuscript_alignment -v
```

The tests are small synthetic checks; actual FE solves, mesh-specific derivatives, optimization convergence, reported risk statistics, and wall-clock timings must be verified in the full solver environment. See [MANUSCRIPT_ALIGNMENT.md](MANUSCRIPT_ALIGNMENT.md) for the changes and remaining reproduction limitations.
