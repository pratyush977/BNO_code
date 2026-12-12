# Risk-Averse Design of Thermal Breaks Using Bayesian Neural Operators

This repository implements finite element (FE), vanilla Bayesian neural operator (vBNO), and residual-informed Bayesian neural operator (RI-BNO) approaches for the risk-averse design of three-phase thermal breaks. The design objective is to improve thermal insulation while satisfying a mechanical safety constraint under material uncertainty.

## Overview

The workflow first generates six-field FE solutions (solid, gas and fiber temperatures, pressure, and solid and fiber displacements) for random material realizations. Active subspace (AS) and proper orthogonal decomposition (POD) reduce the input and output dimensions, respectively. A vBNO is trained using low-rank saddle-free Newton (LRSFN) optimization and a Laplace approximation. Linearizing the governing residual at the preliminary BNO prediction provides a posteriori error observations, which are used to train sparse variational Gaussian processes (GPs). The learned GP means and covariances inform the final RI-BNO training. Finally, FE, vBNO and RI-BNO predictions are used to evaluate conditional value-at-risk (CVaR) objectives and mechanical constraints, with a reduced-space Newton–CG optimizer computing the design updates. FE derivatives are obtained through adjoint and incremental equations, while surrogate-based derivatives are computed using PyTorch automatic differentiation.

## Repository files

The files below are included in the repository. Supporting modules are imported automatically; the executable scripts are listed in the workflow section.

| File | Description |
| --- | --- |
| `mixture_model.py` | Defines the coupled six-field FE mixture model, material properties, boundary conditions, and tangent and adjoint operators. |
| `model_config.json` | Specifies the prescribed displacement vectors at the three bolt-hole segments and can override the model defaults. |
| `generate_topology_data.py` | Generates FE solution snapshots from random material fields and constructs sensitivity-based AS input and field-wise POD output bases. |
| `bno_train.py` | Implements the latent ResNet, Bayesian weight objective, LRSFN optimizer, low-rank Laplace approximation and differentiable BNO inference. |
| `train_bno.py` | Trains the preliminary vBNO and saves its checkpoint, posterior predictions and test diagnostics. |
| `pde_error.py` | Estimates the six-field approximation error by solving one coupled linear system obtained from the PDE residual at the BNO prediction. |
| `generate_error_dataset.py` | Generates independent material realizations and their full-dimensional residual-informed error observations for GP training. |
| `train_gp_inadequacy.py` | Trains sparse variational GPs using joint AS and spatial inputs; provides predictive error means, variances and projected covariances. |
| `train_ri_bno.py` | Trains the final RI-BNO using the fixed GP inadequacy statistics in the Bayesian likelihood, followed by a new Laplace approximation. |
| `qoi.py` | Defines the FE thermal objective as the integral of the squared through-thickness heat flux. |
| `qoi_constraint.py` | Defines the von Mises stress-power integral and the first- and second-order chain rules for the mechanical constraint. |
| `risk.py` | Implements smooth sample-average CVaR, its reduced derivatives and the squared positive-part constraint penalty. |
| `reduced_risk.py` | Assembles the FE-based risk objective, design gradient and Hessian-vector products, including regularization and the bounded design transformation. |
| `reduced_model.py` | Defines the shared `ReducedModel` interface for FE and surrogate risk objectives, with a Helmholtz preconditioner and derivative verification. |
| `run_FE_mixture.py` | Runs FE-based risk-averse optimization using nonlinear state solves, adjoint derivatives and reduced-space Newton–CG. |
| `bno_design_model.py` | Loads the trained vBNO or RI-BNO, verifies FE degree-of-freedom mappings and computes sample QoIs and derivatives through autograd. |
| `torch_postprocess.py` | Evaluates thermal flux and von Mises stress integrals using differentiable tetrahedral quadrature in PyTorch. |
| `gp_mean.py` | Evaluates the learned GP mean correction efficiently, supporting second-order differentiation for RI-BNO design. |
| `surrogate_risk.py` | Computes surrogate-based risk gradients and Hessian actions by processing individual samples to limit memory usage. |
| `run_BNO_mixture.py` | Runs vBNO- or RI-BNO-based risk-averse optimization using the shared reduced model interface, Newton–CG and differentiable post-processing. |
| `test_bno.py` | Tests the Bayesian objective, low-rank curvature and BNO training/checkpoint workflow. |
| `test_gp_inadequacy.py` | Tests GP training, predictive statistics and covariance projections on synthetic data. |
| `test_ri_bno.py` | Tests the inadequacy-aware likelihood, final training and corrected predictions. |
| `test_bno_design.py` | Tests differentiable tetrahedral post-processing, GP mean derivatives and the reduced risk Hessian. |

## Requirements and setup

- Python environment with legacy FEniCS/DOLFIN (2019.1), hIPPYlib, FIAT and MUMPS for FE computations and optimization.
- NumPy, SciPy and PyTorch 2.x; CUDA is optional for neural operator and GP computations.
- Original three-dimensional tetrahedral mesh (`mesh_hole.xdmf` and its associated HDF5 file).

With FEniCS and hIPPYlib already installed, install the remaining Python dependencies if needed:

```bash
python -m pip install numpy scipy torch
```

Run all commands from the repository root. Use the same displacement-controlled mixture model and FE ordering throughout. Supply the original mesh and its associated HDF5 file before running the FE stages.

## Running the workflow

The commands below use small illustrative sample counts for initial verification. Increase the sample counts, basis ranks, and optimization budgets for production studies. Use new output directories for subsequent runs. Supporting modules and the JSON configuration are imported or read automatically; they do not need to be executed separately.

### 1. Generate FE training and testing data

```bash
python generate_topology_data.py --mesh mesh_hole.xdmf --config model_config.json --output topology_data --n_samples 20 --n_test 5 --n_input_bases 10 --n_output_bases 20
```

### 2. Train the preliminary vBNO

```bash
python train_bno.py --data topology_data --output bno_results
```

### 3. Estimate PDE error and generate error observations

The first command is an optional single-sample diagnostic; the second generates the GP dataset.

```bash
python pde_error.py --data topology_data --checkpoint bno_results/bno_checkpoint.pt --output pde_error_results --reference saved
python generate_error_dataset.py --data topology_data --checkpoint bno_results/bno_checkpoint.pt --output error_data --n_train 100 --n_test 20 --seed 5678
```

### 4. Train the GP inadequacy models

```bash
python train_gp_inadequacy.py --data error_data --output gp_results --inducing 256 --steps 2000
```

### 5. Train the final RI-BNO

```bash
python train_ri_bno.py --data topology_data --gp gp_results --output ri_bno_results
```

### 6. Perform FE-based optimization

```bash
python run_FE_mixture.py --mesh mesh_hole.xdmf --config model_config.json --output fe_design --loading displacement --n-samples 20 --check-derivatives
```

### 7. Perform vBNO-based optimization

```bash
python run_BNO_mixture.py --data topology_data --checkpoint bno_results/bno_checkpoint.pt --samples fe_design/uncertainty_samples.npy --n-samples 20 --output vbno_design --check-qoi --check-derivatives
```

### 8. Perform RI-BNO-based optimization

```bash
python run_BNO_mixture.py --data topology_data --checkpoint ri_bno_results/ri_bno_checkpoint.pt --gp gp_results --samples fe_design/uncertainty_samples.npy --n-samples 20 --output ri_bno_design
```

Use `--help` with any executable script for its configuration options. The training and surrogate optimization scripts support `--device cuda` when CUDA is available. The FE workflows use serial DOLFIN coefficient ordering.

## Results and comparison

The data-generation and training stages save the AS/POD dataset (`reduced_data.npz`), BNO checkpoints and GP models. Each optimization driver saves the optimized design (`optimized_design.npy` and `optimized_design.pvd`), sample QoIs (`sample_qoi.npy`), optimization history and convergence/feasibility summary (`summary.json`). ParaView can be used to visualize the exported fields.

For a fair comparison, use identical meshes, model configurations, material realizations, CVaR confidence levels and mechanical thresholds across the three design approaches. The surrogate optimizer uses MAP weights by default and optionally supports fixed posterior weight draws (`--weight-mode posterior`); RI-BNO design uses the GP mean, not GP covariance draws. The nodal material representation used by the BNO can differ from the symbolic quadrature-point material representation of the FE model. Validate the optimized designs independently using the full FE model and a separate, sufficiently large uncertainty sample set.

The material constants and prescribed displacement magnitudes are illustrative defaults; calibrate them before production studies. Small sample counts in the example commands are intended for smoke tests, not converged estimates of tail risk.

## Numerical checks

Run the dependency-light regression tests from the repository root:

```bash
python test_bno.py
python test_gp_inadequacy.py
python test_ri_bno.py
python test_bno_design.py
```

These tests use synthetic data and do not require a full FE mesh. The FE and surrogate drivers also provide `--check-derivatives`, and the surrogate driver provides `--check-qoi` to compare the PyTorch and FE post-processing integrals. Full FE execution requires the installed FE/solver environment and original mesh.
