# Residual-Informed Variational Bayesian DeepONet (RI-VB-DeepONet)

## Nonlinear reaction–diffusion: branch–trunk architecture

This example implements a residual-informed variational Bayesian DeepONet for a nonlinear reaction–diffusion problem. Finite element (FE) solution data are first generated to train a preliminary VB-DeepONet. Residual-informed error estimates are then used to train a Gaussian process (GP), whose predicted mean and covariance are incorporated into the final RI-VB-DeepONet training and prediction.

## Requirements

Use a Python environment with legacy FEniCS (`dolfin`), MPI/PETSc, hIPPYlib, and the shared `nrd_model.py` from the reaction–diffusion example (including its dependencies, such as `geometric_mcmc`). Install the remaining numerical packages:

```bash
python -m pip install numpy scipy torch matplotlib
```

The supplied GP implementation uses PyTorch directly; GPyTorch is not required. If needed, set `HIPPYLIB_PATH` to the directory containing the `hippylib` package. Place `nrd_model.py` alongside the scripts or in `learning_utilities/`, and remove upload suffixes such as `(2)` from the filenames. Run the commands from the example directory, using one MPI rank for FE stages; use `--device cuda` for training if CUDA is available.

## Running the example

### 1. `nrd_model.py` — Problem definition

Defines the nonlinear reaction–diffusion PDE, boundary conditions, source term, and prior settings. It is a shared module imported by the FE data-generation and error-estimation scripts; no separate execution is required.

### 2. `generate_deeponet_data.py` — Solution data generation

Generates FE parameter–solution pairs and their corresponding branch sensor values and trunk coordinates. Separate preliminary (`pre`), final-fitting (`fit`), and test datasets are saved as `data_deeponet/<stage>/data.pkl`, using distinct random streams.

```bash
python generate_deeponet_data.py --stage pre --n_samples 1024 \
    --nx 40 --nsensors 40 --ntargets 26 --m_mean 0.0
python generate_deeponet_data.py --stage fit --n_samples 1024 \
    --nx 40 --nsensors 40 --ntargets 26 --m_mean 0.0
python generate_deeponet_data.py --stage test --n_samples 512 \
    --nx 40 --nsensors 40 --ntargets 26 --m_mean 0.0
```

### 3. `train_vb_deeponet.py` — Preliminary VB-DeepONet training

Trains the preliminary Bayesian DeepONet using variational inference and saves the model in `vb_deeponet_result/vb_deeponet.pt`. Convergence plots and test predictions are also exported.

```bash
python train_vb_deeponet.py --data_file data_deeponet/pre/data.pkl \
    --test_data_file data_deeponet/test/data.pkl --epochs 5000
```

### 4. `estimate_deeponet_error.py` — A posteriori error estimation (optional)

Estimates the preliminary DeepONet inadequacy through PDE residual corrections and compares the results with reference FE solutions. Results are saved in `deeponet_error_estimation/`; this standalone run is optional, but the module is required by Step 5.

```bash
python estimate_deeponet_error.py --checkpoint vb_deeponet_result/vb_deeponet.pt \
    --data_file data_deeponet/test/data.pkl --n_samples 25 --mc_samples 100
```

### 5. `generate_deeponet_error_dataset.py` — Residual-informed data generation

Generates 1,000 new parameter–error pairs without nonlinear reference solves. Saves the GP training dataset in `deeponet_error_data/error_data.pkl` and, with the option below, the FE Gram matrices in `gram_matrices.npz` in the same directory.

```bash
python generate_deeponet_error_dataset.py \
    --checkpoint vb_deeponet_result/vb_deeponet.pt \
    --n_samples 1000 --mc_samples 100 --save_gram_matrices
```

### 6. `train_gp_inadequacy.py` — GP inadequacy training

Trains a sparse variational GP to learn the mean and covariance of the residual-informed errors using the full FE parameter representation. Saves the model in `deeponet_gp_result/gp_inadequacy.pt` along with convergence plots and prediction statistics.

```bash
python train_gp_inadequacy.py --data_file deeponet_error_data/error_data.pkl \
    --gram_file deeponet_error_data/gram_matrices.npz \
    --basis finite_element --n_inducing 256 --epochs 100 --enforce_bottom_bc
```

### 7. `train_ri_vb_deeponet.py` — Final RI-VB-DeepONet training

Trains a new Bayesian DeepONet using the fixed GP mean and covariance in the inadequacy-aware likelihood. Saves the final model in `ri_vb_deeponet_result/ri_vb_deeponet.pt`, together with predictive statistics and convergence plots.

```bash
python train_ri_vb_deeponet.py --data_file data_deeponet/fit/data.pkl \
    --test_data_file data_deeponet/test/data.pkl \
    --gp_checkpoint deeponet_gp_result/gp_inadequacy.pt --epochs 300
```

## Notes

The sample counts, mesh and grid resolutions above are example run settings; keep the mesh, prior and sensor ordering consistent across datasets. Final training caches full GP covariance factors on disk by default, so allow sufficient free space (about 5.2 GB for the example fitting and test datasets). Use `--help` for additional settings, `--n_export 0` in solution generation or `--skip_paraview` in residual estimation/generation to disable ParaView exports. Only load trusted datasets and checkpoints.
