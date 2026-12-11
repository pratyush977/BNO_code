# Residual-Informed Bayesian Neural Operator (RI-BNO)

## Nonlinear reaction–diffusion: latent-subspace architecture

This example implements a residual-informed Bayesian neural operator for a nonlinear reaction–diffusion problem. Finite element (FE) solution data are first generated and reduced using Active Subspace (AS) and Proper Orthogonal Decomposition (POD) to train a preliminary BNO. Residual-informed error estimates are then used to train a Gaussian process (GP), whose predicted mean and covariance are incorporated into the final RI-BNO training and prediction.

## Requirements

The example requires legacy FEniCS (`dolfin`), hIPPYlib, MPI/mpi4py, `geometric_mcmc`, and the companion `learning_utilities/data_generation.py` module. In a compatible FE environment, install the remaining Python packages:

```bash
python -m pip install numpy scipy torch matplotlib "gpytorch>=1.14,<1.16"
```

If needed, set `HIPPYLIB_PATH` to the directory containing the `hippylib` package. Run all commands from the example directory, using one MPI rank for FE stages. Use `--device cuda` for the training scripts if CUDA is available.

Use the filenames below without upload suffixes such as `(1)`. In `estimate_surrogate_error.py` and `train_ri_bno_ls.py`, change imports from `train_bno_lrsfn_laplace` to `train_bno_ls` (or keep a copy of `train_bno_ls.py` under the old module name).

## Running the example

### 1. `nrd_model.py` — Problem definition

Defines the nonlinear reaction–diffusion PDE, boundary conditions, FE mesh, and Gaussian prior. This is a shared module imported by the data-generation and error-estimation scripts; no separate execution is required.

### 2. `run_data_generation.py` — Solution data generation

Generates 1,024 noise-free FE parameter–solution snapshots with a fixed prior mean of zero and constructs 20 AS and 20 POD basis vectors. The dataset is saved under `data/` as `*_data_set.pkl`; settings can be changed in the script.

```bash
python run_data_generation.py
DATA_FILE=$(python -c 'from pathlib import Path; print(max(Path("data").glob("*_data_set.pkl"), key=lambda p: p.stat().st_mtime))')
echo "$DATA_FILE"
```

Verify the printed dataset path before continuing. The companion generator must provide noise-free observations in the expected FE ordering.

### 3. `train_bno_ls.py` — Preliminary BNO training

Trains the latent-subspace BNO using LRSFN optimization and a low-rank Laplace approximation. Saves the trained model in `training_result/surrogate_lrsfn_laplace.pt` along with convergence plots and test predictions.

```bash
python train_bno_ls.py --data_file "$DATA_FILE" \
    --n_train 768 --n_validation 128 --n_test 128
```

### 4. `estimate_surrogate_error.py` — A posteriori error estimation (optional)

Estimates the preliminary surrogate error using the PDE residual and compares corrected predictions with reference FE solutions. Results are saved in `error_estimation/`; this standalone validation run is optional, but the module is required by Step 5.

```bash
python estimate_surrogate_error.py --data_file "$DATA_FILE" \
    --n_samples 25 --nx 40 --m_mean 0.0
```

### 5. `generate_gp_error_dataset.py` — Residual-informed data generation

Generates 512 new parameter–error pairs from the preliminary BNO without nonlinear reference solves. Saves the GP training dataset in `error_data/error_data.pkl`.

```bash
python generate_gp_error_dataset.py --data_file "$DATA_FILE" \
    --n_samples 512 --nx 40 --m_mean 0.0 --seed 5678
```

### 6. `train_gp_inadequacy.py` — GP inadequacy training

Trains a sparse variational GP using GPyTorch to learn the mean and covariance of the residual-informed errors. Saves the GP checkpoint in `gp_result/gp_inadequacy.pt` along with convergence plots and prediction statistics.

```bash
python train_gp_inadequacy.py --data_file error_data/error_data.pkl \
    --basis active_subspace --n_inducing 128 --epochs 1000
```

### 7. `train_ri_bno_ls.py` — Final RI-BNO training

Trains the final BNO using the learned GP mean and covariance in the inadequacy-aware likelihood. Saves the final model in `ri_bno_result/surrogate_ri_bno_lrsfn_laplace.pt`, together with predictive statistics and convergence plots.

```bash
python train_ri_bno_ls.py --data_file "$DATA_FILE" \
    --gp_checkpoint gp_result/gp_inadequacy.pt \
    --n_train 768 --n_validation 128 --n_test 128
```

## Notes

The commands use the same solution dataset and a 768/128/128 field split for both training stages for simplicity; the preliminary script's default split exceeds the generated sample count. For independent evaluation, generate separate fitting and test data and construct the reduction bases using training fields only. Keep the mesh, prior settings, and coefficient ordering consistent throughout. Add `--skip_paraview` to the BNO training and error-estimation/generation commands to omit ParaView exports. Only load trusted pickle datasets and checkpoints.
