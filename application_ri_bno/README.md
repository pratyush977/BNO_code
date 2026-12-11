# Residual-Informed Bayesian Neural Operator (RI-BNO)

## Nonlinear reaction–diffusion: latent-subspace architecture

This example implements a residual-informed Bayesian neural operator for a nonlinear reaction–diffusion equation with a spatially varying uncertain coefficient. The neural operator combines **Active Subspace (AS)** input reduction, **Proper Orthogonal Decomposition (POD)** output reduction, and a feedforward neural network (FFN) in the latent space. The network is trained using low-rank saddle-free Newton (LRSFN) optimization, and weight uncertainty is represented by a low-rank Laplace approximation.

To account for operator inadequacy, a preliminary surrogate is used to generate residual-informed error observations through linearized PDE solves. A sparse variational Gaussian process (SVGP) learns the inadequacy mean and covariance. These quantities enter the likelihood in the final Bayesian training stage and are subsequently used to construct corrected predictions and predictive uncertainty.

## 1. Problem description

The governing equation is

$$
-\nabla\cdot\left(\exp(m)\nabla u\right)+u^3=f
\quad \text{in }\Omega=(0,1)^2,
$$

with homogeneous Dirichlet conditions on the bottom boundary $\Gamma_b$ and homogeneous Neumann conditions on the remaining boundary $\Gamma_c$:

$$
u=0\quad\text{on }\Gamma_b,\qquad
\exp(m)\nabla u\cdot\mathbf n=0\quad\text{on }\Gamma_c.
$$

The source term is defined by

$$
f(x_1,x_2)=\exp[-4(0.75-x_1)^2]\cos^2(8\pi x_1).
$$

In the implementation, the source is interpolated into the CG1 finite element space. The uncertain log-diffusion coefficient $m$ is modeled as a Matérn-type Gaussian random field using a BiLaplacian prior with Robin boundary conditions. All realizations are sampled with a fixed spatially uniform prior mean; the realizations themselves remain random.

| Model setting | Default |
| --- | ---: |
| Domain | Unit square |
| FE discretization | CG1 for parameter and state |
| `nx` (mesh subdivisions per direction) | 26 |
| Parameter/state DOFs on the default mesh | 729 each |
| `ntargets` (observation points per direction) | 26 |
| Solution observations per field | 676 |
| Prior mean `m_mean` | 0.0 |
| Prior correlation length `corr_len` | 0.3 |
| Prior standard deviation `std` | 0.2 |

The PDE, source, prior, and observation operator are defined in `nrd_model.py`. Its `rel_noise=0.001` setting is used in constructing the model's synthetic inverse-problem misfit; the solution snapshots used in this workflow must be noise-free (see Step 1).

## 2. Workflow

```mermaid
flowchart TD
    A[FE solution data generation] --> B[Active Subspace and boundary-constrained POD]
    B --> C[Preliminary BNO: LRSFN and Laplace]
    C --> D[Residual-based error estimation]
    D --> E[Residual-informed error dataset]
    E --> F[Sobolev-informed sparse variational GP]
    F --> G[Final RI-BNO: inadequacy-aware likelihood]
    B --> G
    G --> H[Corrected prediction and predictive covariance]
```

The standalone error-estimation script in Step 3 is a diagnostic and validation stage. The error-dataset generator in Step 4 imports its reusable functions but does not require its output files or a preceding execution of Step 3.

## 3. Repository organization

Use the following filenames for this example:

```text
.
├── README.md
├── nrd_model.py
├── run_data_generation.py
├── train_bno_ls.py
├── estimate_surrogate_error.py
├── generate_gp_error_dataset.py
├── train_gp_inadequacy.py
├── train_ri_bno_ls.py
└── learning_utilities/
    └── data_generation.py
```

| File | Description |
| --- | --- |
| `nrd_model.py` | Constructs the nonlinear reaction–diffusion PDE, boundary conditions, Gaussian prior, pointwise observation operator, and hIPPYlib model. Provides parameter sampling and shared PDE utilities. |
| `run_data_generation.py` | Generates FE parameter–solution pairs and computes randomized adjoint-based AS input and boundary-constrained POD output bases. |
| `train_bno_ls.py` | Trains the preliminary latent-subspace FFN using LRSFN and constructs a stabilized low-rank Laplace weight approximation. |
| `estimate_surrogate_error.py` | Computes one residual-based Newton correction at the preliminary surrogate prediction; optionally compares with a nonlinear FE reference solution. |
| `generate_gp_error_dataset.py` | Samples new parameter fields and generates residual-informed error observations for GP training without nonlinear reference solves. |
| `train_gp_inadequacy.py` | Fits a Sobolev-informed SVGP to the parameter–error observations, using a functional RBF and spatial Matérn-5/2 product kernel. |
| `train_ri_bno_ls.py` | Trains the final RI-BNO using the fixed GP mean and full covariance in the Gaussian likelihood, followed by a low-rank Laplace approximation. |
| `learning_utilities/data_generation.py` | Required companion module providing `generate_data_serial` and `data_generation_settings`. |

### Filename and import compatibility

If the source files were downloaded with numerical suffixes, rename `run_data_generation(2).py`, `estimate_surrogate_error(1).py`, `generate_gp_error_dataset(1).py`, and `train_gp_inadequacy(4).py` to the unsuffixed names in the tree above.

The supplied `estimate_surrogate_error.py` and `train_ri_bno_ls.py` still import the preliminary training utilities using the older module name `train_bno_lrsfn_laplace`. With the current filename `train_bno_ls.py`, update these imports before running:

In `estimate_surrogate_error.py`:

```python
from train_bno_ls import FFN
```

In `train_ri_bno_ls.py`:

```python
from train_bno_ls import (
    FFN, get_param_layout, copy_flat_to_model, functional_forward, lrsfn_update,
)
```

Alternatively, retain a copy of the preliminary script under the original module name. Do not mix incompatible versions of the training utilities.

## 4. Dependencies and environment

Run the example from its root directory in a Python environment containing:

- Python 3.9+ (and a version compatible with the installed numerical libraries).
- NumPy, SciPy, PyTorch, and Matplotlib.
- Legacy FEniCS (`dolfin`), **not** FEniCSx (`dolfinx`).
- MPI and `mpi4py`, compatible with the FEniCS installation.
- hIPPYlib, with the `PDEVariationalProblem`, prior, and incremental solver interfaces used by these scripts.
- `geometric_mcmc`, providing `PointwiseObservation` and `ObservableMisfit`.
- The project-specific `learning_utilities/data_generation.py` module.
- ParaView (optional, for visualization of `.pvd` outputs).

In an existing compatible FEniCS environment, install missing Python numerical packages if necessary:

```bash
python -m pip install numpy scipy torch matplotlib
```

Install FEniCS, MPI, hIPPYlib, and `geometric_mcmc` according to the instructions for your chosen environment. If hIPPYlib is not already on the Python import path, set its location (the directory containing the `hippylib` package):

```bash
export HIPPYLIB_PATH=/path/to/hippylib
```

Ensure `geometric_mcmc` is importable as well. A quick dependency check is:

```bash
python -c "import numpy, scipy, torch, matplotlib, dolfin, mpi4py"
PYTHONPATH="${HIPPYLIB_PATH:-.}:./learning_utilities:${PYTHONPATH:-}" \
  python -c "import hippylib, geometric_mcmc, data_generation"
```

**Required companion code:** `data_generation.py` and `geometric_mcmc` were not part of the seven files used to prepare this README. They must be supplied by the project/environment. A complete environment lock file and end-to-end execution have not been verified here.

The FE data-generation and error-estimation stages must be run in serial to preserve finite element DOF ordering. Do not launch these stages with multiple MPI ranks. The training scripts accept `--device cuda` if a compatible CUDA-enabled PyTorch installation is available. The commands below use CPU by default for portability. The GP is implemented directly in PyTorch; GPyTorch is not required.

## 5. Running the example

Execute the following steps in order from the example root. All paths are relative to that directory. Use a fresh output directory for each experiment or archive previous results to avoid overwriting checkpoints.

### Step 1 — Generate FE data and construct AS/POD bases

**Script:** `run_data_generation.py`

This script samples parameter fields from the Gaussian prior, solves the nonlinear reaction–diffusion model through the companion data generator, and constructs fixed reduction bases.

The AS basis is obtained from the dominant eigenspace of the expected parameter-to-observable sensitivity matrix,

$$
\mathbf H_{\rm AS}=\mathbb E_m[\mathbf J_m(m)^T\mathbf J_m(m)],
$$

using randomized adjoint probes. The output POD basis is computed by SVD of centered solution snapshots restricted to the unconstrained observation points. Zero rows are restored at the bottom boundary so that the decoded state satisfies the homogeneous Dirichlet condition.

Configure the settings in the `if __name__ == "__main__":` block of `run_data_generation.py` (this script does not expose command-line arguments):

| Setting | Default |
| --- | ---: |
| `m_mean` | 0.0 |
| `data_settings["n_samples"]` | 5000 |
| `n_input_bases` | 25 |
| `n_output_bases` | 25 |
| `n_as_samples` | 100 |
| `n_probes` | 32 |
| AS random seed | 42 |
| Output directory | `./data/` |

The scalar mean is passed to the existing model and data-generator interfaces through equal `m_mean_min` and `m_mean_max` settings. No range of prior means is used.

Run:

```bash
python run_data_generation.py
```

The script finds the most recently modified `*_data_set.pkl` under `./data/` and adds the reduction components to that file in place. It does **not** rename the result to `data.pkl`. After a successful run, set a shell variable to the actual generated dataset and keep it for the remaining commands:

```bash
DATA_FILE=$(python -c 'from pathlib import Path; p = max(Path("data").glob("*_data_set.pkl"), key=lambda f: f.stat().st_mtime); print(p)')
echo "$DATA_FILE"
```

Verify that the printed path belongs to the intended run. If using another terminal, set `DATA_FILE` manually to that path. The default output is expected to contain 5,000 parameter and observable snapshots, subject to the behavior of the companion generator.

The dataset contains `parameter`, `observable`, `targets`, `parameter_mean`, `observable_mean`, `input_encoder`, `input_decoder`, `output_encoder`, `output_decoder`, retained eigenvalues and ranks, and AS diagnostics. The default reduced dimensions are 25 for both input and output.

**Consistency check:** the AS routine recomputes FE observations for selected parameter realizations and compares them to the saved snapshots. The companion data generator must save noise-free observations in the same coordinate/DOF ordering; otherwise the AS routine raises an error. Do not disable the check merely to bypass mismatched data.

### Step 2 — Train the preliminary BNO

**Script:** `train_bno_ls.py`

The preliminary neural operator maps centered AS coordinates to POD solution coefficients:

$$
\boldsymbol\xi=\mathbf E_m(\mathbf m-\overline{\mathbf m}),\qquad
\mathcal F_{\mathbf w}(m)=\overline{\mathbf u}_{\rm train}+\mathbf\Phi_u\mathcal N_{\mathbf w}(\boldsymbol\xi).
$$

The FFN uses GELU activation and minimizes mean relative squared error in the reduced output space, optionally with a quadratic weight penalty. The LRSFN optimizer uses randomized Hessian subspaces and exact autograd Hessian-vector products. The best validation iterate is selected and its low-rank curvature is used for a stabilized Laplace approximation.

```bash
python train_bno_ls.py \
    --data_file "$DATA_FILE" \
    --output_path ./training_result/ \
    --n_train 900 --n_validation 50 --n_test 50 \
    --total_epochs 300 --width 125 --depth 1 \
    --lr 0.05 --lrsfn_rank 20 --hessian_rank 50 \
    --device cpu
```

With the default AS and POD ranks, the architecture is 25–125–25. Training, validation, and test fields are contiguous slices of the first 1,000 snapshots; the rest are unused in this training stage. `--batch_size` controls full-objective chunking rather than stochastic minibatch updates.

The principal outputs in `training_result/` are:

- `surrogate_lrsfn_laplace.pt`: weights, reduction maps, mean shifts, Hessian eigenpairs and low-rank weight covariance factors.
- `training_history.csv`, `training_config.json`: convergence data and settings.
- `training_convergence.png` / `.pdf`, `optimizer_convergence.png`: training/validation relative squared error and optimizer diagnostics.
- `test_predictions.npz`: reconstructed solution fields and test errors.
- `sample_*_true.pvd`, `sample_*_pred.pvd`: up to five reference and predicted fields (unless `--skip_paraview` is specified).

The default `--prior_precision 0.0` disables the quadratic prior penalty in this preliminary objective. Its covariance uses floored curvature and a configurable isotropic background precision; it should be interpreted as a stabilized Gaussian approximation, not necessarily an exact Laplace posterior at a converged MAP point.

### Step 3 — Validate residual-based a posteriori error estimation (optional)

**Script:** `estimate_surrogate_error.py`

Given the preliminary point prediction $\widetilde u=\mathcal F_{\mathbf w_*}(m)$, the code interpolates the predicted observations onto the FE mesh and computes a single Newton correction:

$$
\delta_u\mathcal R(m,\widetilde u)[e_{\rm est}]=-\mathcal R(m,\widetilde u).
$$

The corrected solution is $u_{\rm corr}=\widetilde u+e_{\rm est}$. The PDE is linearized at the surrogate prediction, not the FE reference. By default, reference nonlinear solves are performed for validation.

```bash
python estimate_surrogate_error.py \
    --data_file "$DATA_FILE" \
    --checkpoint ./training_result/surrogate_lrsfn_laplace.pt \
    --output_path ./error_estimation/ \
    --n_samples 25 --m_mean 0.0 --nx 26 --seed 1234
```

To omit per-sample nonlinear reference solves, add `--skip_reference`. Note that `nrd_model()` still performs a nonlinear solve during model initialization. Add `--skip_paraview` to save NumPy fields only.

Outputs include `metrics.csv`, `summary.json`, `config.json`, `coordinates.npz`, and a `sample_000/`, `sample_001/`, … directory for each field containing `fields.npz` and optional ParaView files. The metrics report physical FE $L^2$ errors, effectivity, residual norms, and computation times when the relevant reference data are available.

Inspect the relative error before and after correction and the relative estimator error before proceeding. One linearized correction need not improve every prediction.

### Step 4 — Generate the residual-informed GP training dataset

**Script:** `generate_gp_error_dataset.py`

The script independently samples parameter realizations from the BiLaplacian prior and reuses the trained preliminary network and residual correction routines. The resulting dataset is

$$
\mathcal E=\{(m^{(i)},e_{\rm est}^{(i)}(\mathbf x_j))\}_{i,j}.
$$

One linearized PDE solve is required per realization. The PDE and prior are constructed directly, without an initialization or reference nonlinear solve. The original AS basis and centering are preserved.

```bash
python generate_gp_error_dataset.py \
    --data_file "$DATA_FILE" \
    --checkpoint ./training_result/surrogate_lrsfn_laplace.pt \
    --output_path ./error_data/ \
    --n_samples 1000 --m_mean 0.0 --nx 26 --seed 5678 \
    --n_output_bases 0 --n_export 5
```

The example uses a seed different from the diagnostic run in Step 3. The script default is 1234. `--n_output_bases 0` disables optional error POD, since the GP learns pointwise error observations directly. The default error POD rank is 25, but it is not needed by the next step.

The primary output is `error_data/error_data.pkl`, containing:

| Key | Shape for default mesh, 1,000 fields | Description |
| --- | --- | --- |
| `parameter` | (1000, 729) | Full FE parameter vectors |
| `reduced_parameter` | (1000, 25) | AS coordinates using preliminary training mean |
| `error_estimated` | (1000, 729) | FE error coefficient vectors |
| `observable` | (1000, 676) | Pointwise error observations for GP training |
| `targets` | (676, 2) | Spatial observation coordinates |
| `parameter_dof_coordinates` | (729, 2) | Parameter DOF coordinates |
| `input_encoder`, `input_decoder` | (25, 729), (729, 25) | Fixed AS basis maps |
| `parameter_mean` | (729,) | Original parameter centering vector |

Additional keys store the sampled parameter mean, mean errors, boundary indices, timing and metadata. `config.json`, `mean_error.npy`, and optional `mean_error.pvd` and sample field exports are also saved. This version does not export a Gram matrix file; the next script can assemble the matrices from the mesh configuration.

### Step 5 — Train the GP inadequacy operator

**Script:** `train_gp_inadequacy.py`

A sparse variational GP is fitted to the residual-informed observations using a separable product kernel:

$$
k((m,\mathbf x),(m',\mathbf x'))=
\sigma_f^2 k_{\mathcal M}^{H^1}(m,m')k_\Omega^{\text{Matérn-}5/2}(\mathbf x,\mathbf x').
$$

The functional RBF kernel measures similarity using normalized $L^2$ and gradient distances. By default, the FE mass and stiffness matrices are projected onto the fixed AS basis; their metric is embedded into Euclidean features through Cholesky factorization. The GP uses trainable inducing inputs, a whitened full-covariance Gaussian variational posterior, and a Gaussian residual-observation likelihood optimized by Adam through the ELBO.

```bash
python train_gp_inadequacy.py \
    --data_file ./error_data/error_data.pkl \
    --output_path ./gp_result/ \
    --basis active_subspace \
    --n_inducing 256 --epochs 100 --batch_size 2048 \
    --lr 0.005 --validation_fraction 0.1 --test_fraction 0.1 \
    --enforce_bottom_bc --seed 42 --device cpu
```

The GP splits complete parameter realizations into training, validation, and test sets (80/10/10 by default) rather than splitting individual spatial observations. With 1,000 fields and 676 observations per field, there are 676,000 scalar observations in total. The best checkpoint is selected using validation noisy predictive negative log-likelihood.

`--enforce_bottom_bc` multiplies the product kernel by $x_2x'_2$, ensuring zero latent mean and covariance at the bottom boundary. This is an optional modification of the stationary kernel, recommended here to match the constrained PDE. In the supplied GP version, boundary points remain part of the training likelihood and evaluation; the observation-noise model is separate from the latent boundary constraint.

Optional settings:

- `--basis finite_element`: use the full parameter FE basis instead of AS coordinates.
- `--gram_file path/to/gram_matrices.npz`: load preassembled `W_L2`, `W_grad`, scalar `area`, and `parameter_dof_coordinates` in dataset order. Otherwise the script reconstructs the CG1 mesh with legacy FEniCS using the saved `nx` and verifies DOF ordering.
- `--device cuda`: use CUDA for the GP training computations.

The principal outputs in `gp_result/` are:

- `gp_inadequacy.pt`: learned GP, variational parameters, fixed functional metric, and split indices.
- `variational_posterior.npz`: inducing coefficients and coordinates, unwhitened variational mean/covariance, kernel and noise parameters.
- `training_history.csv`, `training_config.json`, `test_metrics.json`.
- `elbo_convergence.png` / `.pdf`, `validation_convergence.png` / `.pdf`.
- `test_field_*.npz`: error estimates, GP posterior mean, latent covariance, and uncertainty for up to five test fields.

Check the test RMSE against both the zero-correction and mean-field baselines, along with relative error and predictive coverage. These metrics measure performance against residual-informed observations, not necessarily the true FE surrogate error.

### Step 6 — Train the final RI-BNO

**Script:** `train_ri_bno_ls.py`

The final training uses the learned GP as a fixed inadequacy model. The neural network is initialized randomly, and the likelihood incorporates both GP mean and full spatial covariance:

$$
u^{(i)}\mid m^{(i)},\mathbf w\sim
\mathcal N\left(\mathcal F_{\mathbf w}(m^{(i)})+\boldsymbol\mu_{\mathcal G}(m^{(i)}),
\mathbf C_i\right),
$$

where $\mathbf C_i=\mathbf K_{\mathcal G}(m^{(i)})+\varepsilon_i\mathbf I$ by default. Additional fixed solution-data noise or GP observation noise can be enabled explicitly, but neither is used in the command below.

The full Gaussian likelihood is compressed exactly with respect to network weights into the fixed POD output space by Cholesky whitening and QR factorization. This retains the effect of the spatial covariance without requiring full observation-space solves during every optimization step.

For a simple demonstration, reuse the solution dataset from Step 1:

```bash
FIT_DATA_FILE="$DATA_FILE"

python train_ri_bno_ls.py \
    --data_file "$FIT_DATA_FILE" \
    --gp_checkpoint ./gp_result/gp_inadequacy.pt \
    --output_path ./ri_bno_result/ \
    --n_train 900 --n_validation 50 --n_test 50 \
    --total_epochs 300 --width 125 --depth 1 \
    --lr 0.05 --lrsfn_rank 20 --hessian_rank 50 \
    --prior_precision 1.0 --data_noise_std 0.0 \
    --enforce_bottom_bc --device cpu
```

The network is optimized **only with LRSFN**, including backtracking line search and a gradient-based stopping criterion. The final iterate (not the best validation iterate) is used for the Laplace approximation. Signed likelihood Hessian eigenvalues are combined with the Gaussian weight prior precision; nonpositive or small retained posterior precision eigenvalues are stabilized.

The principal outputs in `ri_bno_result/` are:

- `surrogate_ri_bno_lrsfn_laplace.pt`: final network, reduction operators and Laplace covariance factors.
- `gp_likelihood_factors.npz`: compressed Gaussian likelihood factors, GP means and numerical jitter values.
- `training_history.csv`, `training_config.json`, `test_metrics.json`, `test_predictions.npz`.
- `training_convergence`, `likelihood_convergence`, `map_objective_convergence`, and `optimizer_convergence` figures in PNG and PDF formats.
- `test_field_001.npz` through `test_field_005.npz` (up to five by default): reference solution, base and corrected means, weight covariance, GP covariance, total covariance and standard deviation.
- Optional ParaView files for reference, corrected mean, GP mean, and predictive standard deviation (`--skip_paraview` disables these).

Inspect the final gradient norm, objective convergence, and test errors. A checkpoint is still saved if the iteration limit is reached before the gradient tolerance; check the saved `converged` flag.

## 6. Predicting with the trained RI-BNO

The final predictive mean and covariance are approximated by

$$
\boldsymbol\mu_{\rm RI}(m)=\mathcal F_{\mathbf w_*}(m)+\boldsymbol\mu_{\mathcal G}(m),
$$

$$
\mathbf K_{\rm RI}(m)=\mathbf J_w\boldsymbol\Gamma_{\rm post}\mathbf J_w^T+\mathbf K_{\mathcal G}(m),
$$

where $\mathbf J_w$ is the network weight Jacobian in observation space and $\boldsymbol\Gamma_{\rm post}$ is the low-rank Laplace weight covariance. This expression assumes independence of the fixed inadequacy GP and approximate weight posterior. The predictive covariance excludes solution-data noise, GP observation noise, and numerical likelihood jitter.

Use the following example from the repository root. It loads the first final test field saved by Step 6, so no dataset filename needs to be hardcoded:

```python
import numpy as np
from train_gp_inadequacy import load_gp
from train_ri_bno_ls import load_ri_bno, predict_ri_field

net, checkpoint = load_ri_bno(
    "./ri_bno_result/surrogate_ri_bno_lrsfn_laplace.pt", device="cpu"
)
gp, gp_checkpoint = load_gp(
    "./gp_result/gp_inadequacy.pt", device="cpu"
)
with np.load("./ri_bno_result/test_predictions.npz") as data:
    parameter = data["parameter"][0]

prediction = predict_ri_field(
    net, checkpoint, gp, gp_checkpoint, parameter, full_covariance=True
)
mean = prediction["mean"].cpu().numpy()
covariance = prediction["covariance"].cpu().numpy()
std = np.sqrt(np.maximum(np.diag(covariance), 0.0))
print("Mean:", mean.shape)
print("Covariance:", covariance.shape)
np.savez("ri_prediction.npz", targets=checkpoint["targets"],
         mean=mean, covariance=covariance, std=std)
```

For the default observation grid, the mean is a 676-vector and the covariance is a 676-by-676 matrix. The RI-BNO prediction is defined on the trained POD observation grid. The GP itself accepts arbitrary spatial query coordinates in the unit square, provided the parameter is represented in the same fixed basis. The RI-BNO helper returns detached predictions; differentiable inversion/design requires a separate differentiable interface.

## 7. Expected output structure

```text
.
├── data/                  # FE snapshots and AS/POD bases
├── training_result/       # Preliminary network, Laplace factors, plots
├── error_estimation/      # Optional FE validation of Newton corrections
├── error_data/            # Residual-informed parameter/error dataset
├── gp_result/             # Trained GP, posterior statistics, plots
└── ri_bno_result/         # Final RI-BNO, predictive statistics, plots
```

Open `.pvd` files with ParaView to visualize the fields. Use the CSV histories and PNG/PDF convergence plots to analyze optimizer performance.

## 8. Reproducibility and numerical considerations

- The commands reuse the same solution dataset for simplicity. For research comparisons, use independent preliminary and final fitting datasets and a common independent test dataset. The current training scripts use contiguous slices, and Step 1 builds AS/POD bases from all its snapshots; strict held-out evaluation requires bases built only from training or separate offline data. If using a separate fitting dataset, preserve compatible fixed reduction maps and DOF ordering, and set `FIT_DATA_FILE` to the prepared dataset. The supplied scripts do not automate independent data allocation or basis transfer.
- The GP uses a field-wise likelihood during final training: full spatial correlations within each field are included, but cross-covariance between distinct parameter realizations is neglected. The GP remains frozen during final weight inference.
- Keep `nx`, `m_mean`, `corr_len`, `std`, domain, and observation conventions consistent across FE data generation and residual sampling. `corr_len` and `std` are read from `nrd_settings()` by the residual dataset generator. The training-time `parameter_mean` is an empirical centering vector, distinct from the prescribed scalar prior mean.
- The final trainer maps parameter DOFs into the GP order if both datasets provide coordinates; otherwise it warns and assumes matching ordering. Verify the mesh and ordering explicitly before production use. Do not substitute data from a different mesh without mapping the fields into the required fixed basis.
- Use `--help` for the training and error scripts to view their full configuration. The data generator is configured in its main block.
- Only load trusted `.pkl` datasets and `.pt` checkpoints; the serializers may execute code when loading untrusted files.

