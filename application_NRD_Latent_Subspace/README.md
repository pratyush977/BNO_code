# Residual-Informed Bayesian Neural Operator (RI-BNO)

## Nonlinear reaction–diffusion: latent-subspace architecture

This example implements the latent-subspace benchmark in Example 1 of *Residual-informed Bayesian neural operators for reliable model-based decisions*. FE solutions are reduced using Active Subspace (AS) and Proper Orthogonal Decomposition (POD) to train a preliminary Bayesian ResNet. Residual-informed error observations train a Gaussian process (GP), whose mean and latent covariance enter the final RI-BNO likelihood and prediction. The workflow also supports the vanilla BNO (vBNO) and direct FE-error BNO comparisons.

## Requirements

Use the repository's legacy FEniCS 2019.1/hIPPYlib 3.x environment, with NumPy, SciPy, PyTorch, Matplotlib and GPyTorch (1.14–1.15). The current GPyTorch backend requires a compatible PyTorch 2.x installation; the manuscript reports PyTorch 1.13.1 for the original runs. The repository environment is a proposed updated environment, not a verified historical environment export. Use one MPI rank for FE generation; add `--device cuda` to the training commands for GPU execution. No external `data_generation.py` or `geometric_mcmc` module is needed by these revised scripts.

```bash
# From the repository root, if using its environment file:
conda env create -f environment.yml
conda activate ri-bno
cd application_NRD_Latent_Subspace
```

If using an existing compatible FEniCS environment, ensure hIPPYlib is importable (or set `HIPPYLIB_PATH` to its source root) and install the missing learning packages. Run the commands below from this application directory.

## Benchmark settings

| Setting | Value |
| --- | --- |
| Domain and mesh | Unit square, 40 × 40 subdivisions (3,200 triangles) |
| State / parameter FE space | CG2 / CG1 (6,561 / 1,681 scalar DOFs) |
| Log-diffusivity prior | Mean 0, marginal variance 0.2, correlation length 0.3 |
| AS and POD dimensions | 20 / 20 |
| Latent network | ResNet, 10 residual stages, width 50 |
| Weight prior standard deviation | 0.3 |
| LRSFN / Laplace rank | 30 |
| RI-BNO solution data | 256 preliminary + 256 final-fitting fields |
| RI-BNO error observations | 512 independent parameter–error fields |
| vBNO solution data | 1,024 fields |
| Independent test data | 256 fields, shared by all methods |
| Posterior samples | 2,500 per test field |

The benchmark values follow main manuscript Sections 4.1–4.4 and Supplementary Sections 1–4 (Table S1 and Tables S2–S6). The paper specifies quadratic solution elements, but does not separately specify the parameter element degree for Example 1; CG1 parameters are used here. The exact residual-block layout, random seeds, quadrature, GP observation resolution (26 × 26), inducing count (128), and training schedules are configurable repository choices, not additional settings reported by the paper.

## Running the example

### 1. `nrd_model.py` — Problem definition

Defines the nonlinear reaction–diffusion PDE, boundary conditions, CG2 state discretization, CG1 parameter representation and Matérn-type prior. This shared module is imported automatically and does not need to be executed separately.

### 2. `run_data_generation.py` — FE data generation

Generates independent preliminary, final-fitting and test datasets; computes prior-weighted AS and mass-matrix POD bases on preliminary data only and reuses them in final fitting. The `vanilla` stage generates the 1,024-pair baseline and constructs its own training-only bases.

```bash
python run_data_generation.py --stage pre
python run_data_generation.py --stage fit
python run_data_generation.py --stage test
python run_data_generation.py --stage vanilla
```

Each dataset is saved as `data/<stage>/data.pkl`. The `vanilla` stage is optional if only RI-BNO is needed.

### 3. `train_bno_ls.py` — Preliminary and vanilla Bayesian training

Trains the Bayesian latent ResNet using LRSFN, scalar data-noise evidence maximization and rank-30 Laplace approximation. The preliminary checkpoint is used for error generation; the vanilla checkpoint is used for the baseline comparison on the independent test set.

```bash
python train_bno_ls.py --data_file data/pre/data.pkl \
    --output_path training_result --skip_evaluation
python train_bno_ls.py --data_file data/vanilla/data.pkl \
    --output_path vanilla_result
```

### 4. `estimate_surrogate_error.py` — Residual error estimation (optional)

Evaluates the preliminary MAP prediction and computes the linearized residual correction on the same CG2 mesh. The standalone diagnostic compares corrected predictions with FE solutions; it is not required before Step 5.

```bash
python estimate_surrogate_error.py --n_samples 25
```

### 5. `generate_gp_error_dataset.py` — Residual-informed observations

Generates 512 independent error fields using one linearized PDE solve per input and saves `error_data/error_data.pkl` together with the exact parameter Gram matrices. With `--mode fe_error`, the same input stream is used to generate direct FE errors for the comparison in the supplementary material.

```bash
python generate_gp_error_dataset.py
```

### 6. `train_gp_inadequacy.py` — GP inadequacy learning

Trains the Sobolev-informed sparse variational GP using all 512 error fields and saves `gp_result/gp_inadequacy.pt`. The default kernel is the manuscript's functional RBF × spatial Matérn-5/2 kernel (without an additional hard-boundary envelope).

```bash
python train_gp_inadequacy.py --basis active_subspace \
    --n_inducing 128 --epochs 1000 --batch_size 128
```

### 7. `train_ri_bno_ls.py` — Final RI-BNO training

Trains a newly initialized Bayesian ResNet using only the 256 final-fitting solutions and the fixed GP mean and full within-field nodal covariance. The final checkpoint is saved in `ri_bno_result/surrogate_ri_bno_lrsfn_laplace.pt` along with independent test predictions, relative L2 error, CV, MPIW and PICP.

```bash
python train_ri_bno_ls.py
```

## Direct FE-error BNO comparison (optional)

Use the same preliminary checkpoint, error inputs, GP settings, final-fitting dataset and test dataset, changing only the method of generating error observations:

```bash
python generate_gp_error_dataset.py --mode fe_error --output_path fe_error_data
python train_gp_inadequacy.py --data_file fe_error_data/error_data.pkl \
    --output_path fe_error_gp_result --basis active_subspace \
    --n_inducing 128 --epochs 1000 --batch_size 128
python train_ri_bno_ls.py --gp_checkpoint fe_error_gp_result/gp_inadequacy.pt \
    --output_path fe_error_bno_result
```

The RI-BNO and FE-error BNO test metrics also include the preliminary-plus-GP-mean error (Supplementary Table S2). Training outputs include `evidence_search.json`, `training_history.csv`, `training_convergence.png`, `test_metrics.json`, and representative `test_field_*.npz` files. GP training exports the ELBO history and trained variational parameters; error-generation stages optionally export ParaView fields.

## Notes

- The numerical search for evidence maximization is not specified in the paper. This implementation selects an isotropic solution-data noise variance by comparing rank-30 Laplace evidence over a configurable grid (`--noise_ratios`); each candidate has a separate MAP fit. Inspect `evidence_search.json`, refine the grid if the selected value is at an endpoint, and check convergence. `--data_noise_std` bypasses evidence selection for diagnostics only.
- The GP is evaluated on the native CG2 nodal grid during final training. The likelihood uses full spatial covariance within each field and treats fields as independent blocks. This is an implementation approximation to the stacked covariance in manuscript Eq. (8): cross-input GP covariance is not included. Data noise and GP observation noise are excluded from the latent predictive samples. Dense nodal covariance preprocessing and 2,500 posterior samples can be expensive; use a suitable compute node.
- Test L2 errors and CV use the FE mass matrix; MPIW/PICP use positive trapezoidal spatial quadrature on the structured nodal grid. The point prediction is the MAP network (plus GP mean for RI-BNO), while uncertainty is obtained by sampling weights and, for RI-BNO, independent latent GP fields.
- For other observation budgets, set `--n_samples` separately for the stages and keep the allocation and test set consistent. At the smallest budgets in Figure 3, a centered 20-mode POD cannot be computed from fewer than 21 preliminary snapshots; use a feasible rank via `--n_output_bases` (the paper does not specify the small-budget rank adjustment). Use new output directories or `--overwrite` for data regeneration. Only load trusted datasets and checkpoints.
- The updated code is a manuscript-aligned implementation, not a verified reproduction of the reported test errors or wall-clock times. Python syntax checks and synthetic LRSFN/Laplace, checkpoint restoration, posterior sampling, and compressed within-field Gaussian likelihood checks passed. The latter was compared against direct dense Gaussian evaluation. Full FE and GPyTorch execution still needs validation in the target environment. Regenerate datasets and retrain all models because the old CG1/FFN checkpoints are incompatible.
