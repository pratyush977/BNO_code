# Residual-Informed Variational Bayesian DeepONet (RI-VB-DeepONet)

## Nonlinear reaction–diffusion: branch–trunk architecture

This example implements a residual-informed Bayesian neural operator for a nonlinear reaction–diffusion equation using a **variational Bayesian Deep Operator Network (VB-DeepONet)**. The branch network receives the uncertain parameter field at fixed sensors, while the trunk network receives spatial evaluation coordinates. Both networks have probabilistic weights and biases, learned through variational inference.

A preliminary VB-DeepONet is first trained on finite element (FE) solution snapshots. Its inadequacy is estimated through linearized PDE residual solves and learned using a Sobolev-informed sparse variational Gaussian process (SVGP). A new Bayesian DeepONet is then trained using the GP mean and full spatial covariance in an inadequacy-aware likelihood.

In contrast to the latent-subspace example, neither Active Subspace (AS) input reduction nor Proper Orthogonal Decomposition (POD) output reduction is required. Both the preliminary and final operators use Adam to optimize variational parameters; no LRSFN or Laplace approximation is used.

## 1. Problem description

The nonlinear reaction–diffusion equation shared with the latent-subspace example is

$$
-\nabla\cdot\left(\exp(m)\nabla u\right)+u^3=f
\quad\text{in }\Omega=(0,1)^2,
$$

with homogeneous Dirichlet conditions at the bottom boundary $\Gamma_b$ and homogeneous Neumann conditions on the remaining boundary $\Gamma_c$:

$$
u=0\quad\text{on }\Gamma_b,\qquad
\exp(m)\nabla u\cdot\mathbf n=0\quad\text{on }\Gamma_c.
$$

The shared `nrd_model.py` defines the weak residual, boundary, source and prior parameter conversion. For the reaction–diffusion model used in the companion latent-subspace example,

$$
f(x_1,x_2)=\exp[-4(0.75-x_1)^2]\cos^2(8\pi x_1).
$$

The source is interpolated into the scalar CG1 finite element space. The uncertain log-diffusion field $m$ follows a Matérn-type Gaussian random field represented by a BiLaplacian prior with Robin boundary conditions. A single fixed spatially uniform prior mean is used for all draws; the individual fields remain random.

| Setting | Reference configuration |
| --- | ---: |
| Domain | Unit square |
| Parameter and state spaces | Scalar CG1 |
| FE subdivisions per direction (`nx`) | 26 |
| FE parameter/state DOFs | 729 each |
| Branch sensors per direction (`nsensors`) | 26 |
| Branch input dimension | 676 |
| Trunk points per direction (`ntargets`) | 26 |
| Trunk input dimension | 2 |
| Solution observations per field | 676 |
| Fixed prior mean (`m_mean`) | 0.0 |
| Prior correlation length (`corr_len`) | 0.3 |
| Prior standard deviation (`std`) | 0.2 |

The commands below explicitly set these model parameters. If `--nx`, `--ntargets`, `--corr_len` or `--std` are omitted during solution data generation, their defaults are taken from the shared `nrd_settings()` (with fallback 26 for the mesh and target resolution). The residual stages inherit the mesh and prior configuration from the preliminary checkpoint unless overridden.

## 2. Repository organization

Place the six scripts together in one directory, for example:

```text
deeponet/
├── README.md
├── generate_deeponet_data.py
├── train_vb_deeponet.py
├── estimate_deeponet_error.py
├── generate_deeponet_error_dataset.py
├── train_gp_inadequacy.py
├── train_ri_vb_deeponet.py
└── learning_utilities/
    └── nrd_model.py
```

`nrd_model.py` is a shared dependency from the reaction–diffusion example, not one of the six DeepONet scripts. It can alternatively be placed alongside them or made available on `PYTHONPATH`. It must expose `nrd_settings`, `BottomBoundary`, `make_source_term`, `pde_varf` and `computeGammaDelta`. Any dependencies imported by that module must also be installed (including `geometric_mcmc` if using the companion latent-subspace `nrd_model.py`). The DeepONet scripts construct the PDE and prior directly from these utilities; they do not require the latent-subspace data-generation or training scripts.

Use the canonical filenames above. Remove upload suffixes such as `(1)`, `(2)` and `(5)` when copying the supplied scripts into the repository, because the modules import each other by their canonical Python names. Keep this version of `train_gp_inadequacy.py` with the DeepONet implementation, rather than accidentally importing the earlier latent-subspace version.

| File | Purpose |
| --- | --- |
| `generate_deeponet_data.py` | Samples parameter fields, solves the nonlinear PDE and constructs branch/trunk solution datasets for preliminary, final and test stages. |
| `train_vb_deeponet.py` | Defines Bayesian layers and branch/trunk architecture, trains the preliminary operator using the ELBO, and exports predictive moments. |
| `estimate_deeponet_error.py` | Computes a single linearized residual correction at the preliminary posterior mean; optionally validates against nonlinear FE solutions. Also provides reusable residual-estimation utilities. |
| `generate_deeponet_error_dataset.py` | Generates fresh parameter–error pairs for GP training without reference nonlinear solves. |
| `train_gp_inadequacy.py` | Learns the error operator with a normalized Sobolev functional kernel and spatial Matérn kernel using SVGP inference. |
| `train_ri_vb_deeponet.py` | Trains a randomly initialized final variational DeepONet using the fixed GP mean and full covariance; computes corrected predictive uncertainty. |

## 3. Dependencies and environment

Use a Python environment compatible with legacy FEniCS (`dolfin`) and hIPPYlib.

- Python 3, NumPy, SciPy, PyTorch and Matplotlib.
- Legacy FEniCS/DOLFIN (not DOLFINx), its MPI/PETSc dependencies, and hIPPYlib.
- The shared `nrd_model.py` and its dependencies.
- Optional CUDA-enabled PyTorch for GPU acceleration.
- Optional ParaView to visualize `.pvd`/VTK outputs.

Install the numerical Python packages into the existing compatible FE environment:

```bash
python -m pip install numpy scipy torch matplotlib
```

Install legacy FEniCS and hIPPYlib separately according to their environment-specific installation instructions. A plain pip installation of the packages above does not install the required DOLFIN solver stack. If hIPPYlib is not importable, set the path to its source root:

```bash
export HIPPYLIB_PATH=/path/to/hippylib
export PYTHONPATH="$HIPPYLIB_PATH:${PYTHONPATH:-}"
```

Check imports from the directory containing the six scripts:

```bash
python -c "from generate_deeponet_data import load_dependencies; load_dependencies(); print('FE dependencies OK')"
python -c "import numpy, scipy, torch, matplotlib; print('CUDA:', torch.cuda.is_available())"
```

FE solution generation, residual estimation and error-data generation must run with **one MPI rank** to preserve the native FE coefficient ordering. Use `python` directly rather than a multi-rank MPI launch.

Neural-network and GP training can run without FEniCS, provided the datasets contain the necessary mesh information or preassembled Gram matrices. The GP is implemented in native PyTorch; GPyTorch is not required. FE-dependent visualization is optional during training.

The scripts expose command-line arguments via `--help`. The commands below use Bash and assume execution from the DeepONet directory. Use `--device cuda` in the training and residual stages if a compatible GPU is available; the FE solves themselves remain on the CPU.

## 4. Workflow and data allocation

```mermaid
flowchart TD
    A["FE data generation: D_pre"] --> B["Preliminary VB-DeepONet"]
    B --> C["Residual estimator (optional FE validation)"]
    B --> D["Independent prior fields + linear residual solves"]
    D --> E["Residual-informed observations E"]
    E --> F["Sobolev-informed SVGP"]
    G["Independent FE data: D_fit"] --> H["Final RI-VB-DeepONet training"]
    F --> H
    H --> I["Corrected mean + weight and GP covariance"]
    F --> I
    J["Independent FE data: D_test"] --> K["Prediction and calibration assessment"]
    B --> K
    I --> K
```

| Dataset | Role | Example number of fields |
| --- | --- | ---: |
| $\mathcal D_{\rm pre}$ | Preliminary operator training and validation | 5,000 |
| $\mathcal E$ | Residual-informed observations for GP fitting | 1,000 |
| $\mathcal D_{\rm fit}$ | Final operator training and validation | 5,000 |
| $\mathcal D_{\rm test}$ | Independent test solutions | 500 |

These are illustrative run sizes, not a prescribed allocation for a fixed total computational budget. Each solution dataset has its own `pre`, `fit` or `test` directory. The generator derives distinct random streams from a common root seed for the three solution stages and the residual-error stage. The optional residual validation also has a separate stream when no saved test dataset is supplied.

Splits are made by complete parameter fields, not spatial points. The solution generator reserves 10% for validation by default for `pre` and `fit`; the entire `test` dataset is marked as test data. The GP uses an independent 80/10/10 field-level split by default. Keep test data out of training and hyperparameter tuning.

## 5. Step-by-step execution

### Step 1 — Generate finite element solution datasets

**Script:** `generate_deeponet_data.py`

The parameter field is sampled at fixed branch sensors $\{\mathbf s_k\}$ and the solution is evaluated at trunk coordinates $\{\mathbf x_j\}$:

$$
\mathbf b^{(i)}=[m^{(i)}(\mathbf s_1),\ldots,m^{(i)}(\mathbf s_{N_s})],
\qquad
Y_{ij}=u^{(i)}(\mathbf x_j).
$$

The code performs one nonlinear PDE solve per field and saves the full FE coefficients in addition to the pointwise data. It verifies residual convergence, boundary values, and point-evaluation ordering.

Generate the three independent solution datasets:

```bash
python generate_deeponet_data.py \
    --stage pre \
    --output_path ./data_deeponet \
    --n_samples 5000 \
    --nx 26 --nsensors 26 --ntargets 26 \
    --m_mean 0.0 --corr_len 0.3 --std 0.2 \
    --validation_fraction 0.1 --seed 1234 \
    --n_export 5

python generate_deeponet_data.py \
    --stage fit \
    --output_path ./data_deeponet \
    --n_samples 5000 \
    --nx 26 --nsensors 26 --ntargets 26 \
    --m_mean 0.0 --corr_len 0.3 --std 0.2 \
    --validation_fraction 0.1 --seed 1234 \
    --n_export 5

python generate_deeponet_data.py \
    --stage test \
    --output_path ./data_deeponet \
    --n_samples 500 \
    --nx 26 --nsensors 26 --ntargets 26 \
    --m_mean 0.0 --corr_len 0.3 --std 0.2 \
    --seed 1234 --n_export 5
```

The `fit` dataset can also be generated later, immediately before Step 6. `--n_export 0` disables ParaView exports. Use `--overwrite` only when intentionally replacing an existing dataset.

**Outputs (for each stage):** `data.pkl`, `metadata.json`, `coordinates.npz`, and optional `paraview/sample_00000/{m,u}.pvd` field pairs.

The main dataset arrays use a memory-efficient Cartesian-product layout:

| Key | Shape for $N$ fields (reference grid) | Description |
| --- | --- | --- |
| `parameter` | `(N, 729)` | Native FE parameter coefficients |
| `state` | `(N, 729)` | Native FE solution coefficients |
| `branch_inputs` | `(N, 676)` | Sensor values |
| `trunk_inputs`, `targets` | `(676, 2)` | Shared spatial query coordinates |
| `observable` | `(N, 676)` | Pointwise solution values |
| `sensor_coordinates` | `(676, 2)` | Fixed branch sensor positions |
| `parameter_dof_coordinates`, `state_dof_coordinates` | `(729, 2)` each | FE coefficient ordering |
| `mesh_coordinates`, `mesh_cells` | Mesh-dependent | FE vertices and triangle connectivity |
| `split_indices`, `metadata` | Dictionaries | Field partitions and reproducibility metadata |

The dataset additionally stores boundary indices, solve times and residual norms. Cartesian grids are stored with x outermost and y innermost. There is no need to explicitly repeat each branch input for every spatial observation.

### Step 2 — Train the preliminary VB-DeepONet

**Script:** `train_vb_deeponet.py`

The Bayesian branch and trunk networks produce latent features, whose dot product is passed through a Bayesian output head:

$$
h_{\mathbf w}(m,\mathbf x)=
\sum_{k=1}^{p}b_k(m;\mathbf w_b)t_k(\mathbf x;\mathbf w_t).
$$

The default heteroscedastic likelihood models a conditional mean and positive standard deviation. The network parameters have a mean-field Gaussian variational posterior,

$$
q_{\boldsymbol\vartheta}(\mathbf w)=
\mathcal N(\boldsymbol\mu_w,\operatorname{diag}(\boldsymbol\sigma_w^2)),
\qquad
\boldsymbol\sigma_w=\operatorname{softplus}(\boldsymbol\rho_w),
$$

up to a small positive numerical floor. The prior is a zero-mean isotropic Gaussian. Adam minimizes the negative ELBO,

$$
\mathcal J(\boldsymbol\vartheta)=
-\mathbb E_q[\log p(\mathcal D_{\rm pre}\mid\mathbf w)]
+D_{\rm KL}(q\|p).
$$

The KL is analytic; the expected likelihood is approximated by reparameterized Monte Carlo weight draws. The same weight draw is used across all points of a field. The default hard boundary envelope $x_2$ makes the conditional mean and standard deviation vanish at the bottom, and those deterministic observations are excluded from the likelihood. Normalization is fitted only on training fields.

```bash
python train_vb_deeponet.py \
    --data_file ./data_deeponet/pre/data.pkl \
    --test_data_file ./data_deeponet/test/data.pkl \
    --output_path ./vb_deeponet_result \
    --epochs 300 --batch_size 64 --lr 0.001 \
    --branch_width 128 --trunk_width 128 \
    --branch_depth 3 --trunk_depth 3 --latent_dim 64 \
    --activation tanh --prior_std 1.0 --init_std 0.02 \
    --likelihood heteroscedastic --kl_weight 1.0 \
    --mc_train 5 --mc_validation 20 --mc_test 100 \
    --seed 42 --device cpu
```

The default branch dimensions are `676–128–128–128–64` and the trunk dimensions are `2–128–128–128–64` for the reference sensor grid. Use `--mc_train 25` for more Monte Carlo samples per training batch. `--likelihood fixed --fixed_sigma 0.05` switches to a prescribed conditional scale (in normalized units before the boundary envelope). Without `--test_data_file`, the code reserves an internal test subset if required. `--selection_metric relative_l2` is an alternative to the default predictive NLL checkpoint criterion.

**Outputs:** `vb_deeponet_result/vb_deeponet.pt`, training configuration and history, convergence plots, `test_metrics.json`, `test_predictions.npz`, and full covariance arrays in the first five `test_field_XXX/field.npz` folders by default.

The preliminary predictive uncertainty contains weight-induced (epistemic) covariance and diagonal conditional-likelihood covariance. The latter is not automatically physical aleatoric uncertainty for deterministic FE data. For residual estimation, only the posterior mean of the conditional mean predictions is used.

### Step 3 — Validate residual-based a posteriori error estimation (optional)

**Script:** `estimate_deeponet_error.py`

The preliminary posterior mean

$$
\widetilde u(m,\mathbf x)=
\mathbb E_{q_{\rm pre}}[\mathcal F_{\mathbf w}(m,\mathbf x)]
$$

is approximated by Monte Carlo draws and evaluated directly at the FE state DOF coordinates to construct a CG1 interpolant. The error estimate is obtained from one incremental forward solve:

$$
\delta_u\mathcal R(m,\widetilde u)[e_{\rm est}]
=-\mathcal R(m,\widetilde u).
$$

The corrected field is $\widetilde u+e_{\rm est}$. No nonlinear reference solution is required to estimate the correction; references are used only for validation.

Reuse stored independent test solutions:

```bash
python estimate_deeponet_error.py \
    --checkpoint ./vb_deeponet_result/vb_deeponet.pt \
    --data_file ./data_deeponet/test/data.pkl \
    --output_path ./deeponet_error_estimation \
    --n_samples 25 --mc_samples 100 \
    --seed 1234 --mc_seed 1234 \
    --device cpu
```

Omit `--data_file` to draw independent validation fields and compute new reference solutions. Add `--skip_reference` to disable reference validation, and `--skip_paraview` to omit VTK files. With a saved dataset, its geometry and sensor ordering must match the reconstructed mesh, and the requested sample count cannot exceed the available test fields.

**Outputs:** `metrics.csv`, `summary.json`, `config.json`, `coordinates.npz`, `error_diagnostics.png/.pdf`, optional `effectivity.png/.pdf`, and sample directories with `fields.npz` and optional `.pvd` files.

Diagnostics include physical FE $L^2$ errors before and after correction, effectivity (estimated error norm divided by true error norm), residual norms, Monte Carlo standard error and computational timings. A single Newton correction is not guaranteed to improve every realization.

This step is optional as a command, but the Python module is required by Step 4.

### Step 4 — Generate the residual-informed GP dataset

**Script:** `generate_deeponet_error_dataset.py`

Generate the inadequacy observations

$$
\mathcal E=
\{((m^{(i)},\mathbf x_j),e_{\rm est}^{(i)}(\mathbf x_j))\}_{i,j}.
$$

For each fresh parameter draw, the code evaluates the preliminary VB-DeepONet posterior mean at FE DOFs and performs one linearized PDE correction. The same Monte Carlo weight seed is reused across all fields to define a reproducible approximate mean operator. Conditional likelihood noise is not sampled. No nonlinear reference solves are performed.

```bash
python generate_deeponet_error_dataset.py \
    --checkpoint ./vb_deeponet_result/vb_deeponet.pt \
    --output_path ./deeponet_error_data \
    --n_samples 1000 --mc_samples 100 \
    --seed 1234 --mc_seed 1234 \
    --save_gram_matrices \
    --n_export 5 --device cpu
```

Mesh resolution, prior parameters and error observation grid are inherited from the preliminary checkpoint by default. The error grid may be changed with `--ntargets`; keep the same FE parameter basis across solution and error datasets for the final training stage. Use the same `--mc_samples` and `--mc_seed` as in Step 3 for consistent residual estimates. Add `--skip_paraview` for headless runs.

**Outputs:**

- `error_data.pkl`: full FE parameters, FE error coefficients, pointwise error observations, preliminary posterior means, sensor values, coordinates, mesh connectivity and metadata.
- `gram_matrices.npz`: optional exact CG1 mass and stiffness matrices (`W_L2`, `W_grad`, `area`, `parameter_dof_coordinates`).
- `mean_error.npy`, `mean_error_vector.png`, `mean_error_field.png`, and optional `mean_error.pvd`.
- `metrics.csv`, `config.json`, `summary.json`, `coordinates.npz`, and optional individual sample exports.

For 1,000 fields on the reference mesh, `parameter` and `error_estimated` have shape `(1000, 729)`, `observable` has shape `(1000, 676)` and `targets` has shape `(676, 2)`. The GP uses `observable` as the error targets (not the solution targets from Step 1). The full expanded array of 676,000 field–coordinate pairs is not explicitly stored.

### Step 5 — Train the Sobolev-informed sparse variational GP

**Script:** `train_gp_inadequacy.py`

The GP uses the full scalar CG1 representation of the parameter field by default. Let $\mathbf M_m$ and $\mathbf K_m$ be its mass and stiffness matrices. The normalized functional distance is

$$
d_{\mathcal M}^2(m,m')=
\frac{(\mathbf m-\mathbf m')^T\mathbf M_m(\mathbf m-\mathbf m')}
{|\Omega|s_m^2}
+
\frac{(\mathbf m-\mathbf m')^T\mathbf K_m(\mathbf m-\mathbf m')}
{|\Omega|s_{\nabla m}^2}.
$$

The normalization scales are estimated from training parameter fluctuations. A Cholesky transformation of the normalized metric enables Euclidean distance evaluation without discarding any functional dimensions.

The covariance combines a functional squared exponential kernel with a spatial Matérn-5/2 kernel:

$$
k((m,\mathbf x),(m',\mathbf x'))=
\sigma_f^2
\exp\left[-\frac{d_{\mathcal M}^2(m,m')}{2\ell_m^2}\right]
\left(1+\sqrt{5}r+\frac53r^2\right)e^{-\sqrt5r},
\qquad r=\frac{\|\mathbf x-\mathbf x'\|}{\ell_x}.
$$

The implementation uses a whitened, full-covariance Gaussian variational distribution over inducing variables. It optimizes inducing inputs, kernel hyperparameters, variational parameters and scalar residual-observation noise via minibatch ELBO training with Adam.

```bash
python train_gp_inadequacy.py \
    --data_file ./deeponet_error_data/error_data.pkl \
    --gram_file ./deeponet_error_data/gram_matrices.npz \
    --output_path ./deeponet_gp_result \
    --basis finite_element \
    --n_inducing 256 --epochs 100 --batch_size 2048 \
    --lr 0.005 --dtype float64 \
    --validation_fraction 0.1 --test_fraction 0.1 \
    --enforce_bottom_bc --seed 42 --device cpu
```

`--enforce_bottom_bc` is recommended for this problem: it multiplies the kernel by $x_2x_2'$ to guarantee zero latent GP mean and variance at the bottom boundary. This is an optional modification of the stationary product kernel; it is disabled by default. Deterministic bottom-boundary observations are omitted from GP fitting when enabled.

The GP can automatically load a sibling `gram_matrices.npz`, assemble exact CG1 matrices from saved mesh connectivity, or reconstruct a legacy mesh with FEniCS. Thus `--gram_file` can be omitted if the data generator did not export the Gram file.

**Outputs:** `deeponet_gp_result/gp_inadequacy.pt`, `variational_posterior.npz`, `training_history.csv`, `training_config.json`, `test_metrics.json`, `elbo_convergence.png/.pdf`, `validation_convergence.png/.pdf`, and selected full posterior field covariance exports `test_field_XXXX.npz` (the number refers to the original dataset index).

The best GP checkpoint is selected by noisy validation predictive NLL. Examine held-out error RMSE, relative field error, coverage and zero/mean-field baselines before using the GP in final training.

### Step 6 — Train the final RI-VB-DeepONet

**Script:** `train_ri_vb_deeponet.py`

The final operator is trained from a new random initialization, not the preliminary checkpoint weights. Its Bayesian mean head is retained but its learned conditional variance head is removed. The fixed GP supplies the mean correction and full spatial covariance:

$$
u^{(i)}\mid m^{(i)},\mathbf w,\mathcal E
\sim\mathcal N(
\mathcal F_{\mathbf w}(m^{(i)})+\boldsymbol\mu_{\mathcal G}^{(i)},
\mathbf C_i),
\qquad
\mathbf C_i=\mathbf K_{\mathcal G}^{(i)}+\varepsilon_i\mathbf I.
$$

On the unconstrained spatial observations, let

$$
\mathbf r_i(\mathbf w)=u^{(i)}-\mathcal F_{\mathbf w}(m^{(i)})
-\boldsymbol\mu_{\mathcal G}^{(i)}.
$$

Under the implemented independent-field likelihood approximation, the negative ELBO is

$$
\mathcal J(\boldsymbol\vartheta)=
\frac12\sum_i\mathbb E_q[
\mathbf r_i^T\mathbf C_i^{-1}\mathbf r_i+
\log\det\mathbf C_i+P\log(2\pi)]
+D_{\rm KL}(q\|p),
$$

where $P$ is the number of unconstrained spatial observations. Adam optimizes a minibatch Monte Carlo approximation normalized by the total number of scalar training observations. There is no evidence maximization or additional learned solution-data noise. The GP observation-noise variance is not added to this likelihood.

```bash
python train_ri_vb_deeponet.py \
    --data_file ./data_deeponet/fit/data.pkl \
    --test_data_file ./data_deeponet/test/data.pkl \
    --gp_checkpoint ./deeponet_gp_result/gp_inadequacy.pt \
    --output_path ./ri_vb_deeponet_result \
    --epochs 300 --batch_size 16 --lr 0.001 \
    --branch_width 128 --trunk_width 128 \
    --branch_depth 3 --trunk_depth 3 --latent_dim 64 \
    --activation tanh --prior_std 1.0 --init_std 0.02 \
    --mc_train 5 --mc_validation 20 --mc_test 100 \
    --jitter 1e-6 --absolute_jitter 1e-14 \
    --covariance_cache disk --dtype float32 \
    --seed 42 --device cpu
```

The default hard boundary constraint excludes bottom points from likelihood calculations. If the GP was trained without the boundary kernel, the final script masks its bottom-boundary mean and covariance entries, leaving interior predictions unchanged. This masking is not an additional GP conditioning operation.

The GP posterior statistics and Cholesky factors are computed once per split, and the likelihood uses triangular solves, not explicit matrix inversion. The network defaults to Float32; covariance factors and likelihood solves use Float64. Adaptive numerical jitter is recorded in the GP statistics files and excluded from latent predictions.

Use `--gp_device cpu --device cuda` to compute GP statistics on CPU while training the network on GPU. `--n_train`, `--n_validation` and `--n_test` optionally cap the available field-level splits. Counts cannot exceed the available split sizes. For debugging, the preliminary solution file may be reused with `--data_file ./data_deeponet/pre/data.pkl`; independent `fit` data are recommended for research comparisons.

**Storage consideration:** With 26-by-26 observations, the hard boundary constraint leaves 650 free points. Dense Float64 Cholesky factors require approximately 3.38 MB per field. For 5,000 fit fields (including validation) and 500 test fields, total factor storage is approximately **18.59 GB**, excluding other files. Use a smaller field count/grid for debugging, sufficient disk space, and a manageable batch size. The default disk cache is created afresh by each run; it is not a persistent reuse mechanism. `--covariance_cache memory` stores the factors in RAM instead.

**Outputs:** `ri_vb_deeponet_result/ri_vb_deeponet.pt`, GP statistics per split, Cholesky cache, convergence plots, training history and configuration, test metrics, marginal predictions for all test fields, and full predictive covariance for the selected exported test fields.

Both training scripts support `--export_paraview` for optional VTK visualization and `--n_export 0` to omit individual full-covariance test exports. The default checkpoint criterion is validation predictive NLL, which may be changed to `relative_l2`.

## 6. Prediction with trained models

All predictions below use an independent test realization and return statistics in physical solution/error units. Only load trusted pickle files and PyTorch checkpoints.

### Preliminary VB-DeepONet

```python
import pickle
from train_vb_deeponet import load_vb_deeponet, predict_field

with open("./data_deeponet/test/data.pkl", "rb") as stream:
    data = pickle.load(stream)

model, checkpoint = load_vb_deeponet(
    "./vb_deeponet_result/vb_deeponet.pt", device="cpu"
)
prediction = predict_field(
    model,
    branch_input=data["branch_inputs"][0],
    coordinates=data["targets"],
    n_samples=100,
    seed=1234,
    full_covariance=True,
)
mean = prediction["mean"]
covariance = prediction["covariance"]
weight_covariance = prediction["epistemic_covariance"]
conditional_covariance = prediction["conditional_covariance"]
```

### GP inadequacy operator

```python
import torch
from train_gp_inadequacy import load_gp, predict_field as predict_gp_field

gp, gp_checkpoint = load_gp(
    "./deeponet_gp_result/gp_inadequacy.pt", device="cpu"
)
with torch.no_grad():
    gp_mean, gp_covariance = predict_gp_field(
        gp, gp_checkpoint,
        parameter=data["parameter"][0],
        coordinates=data["targets"],
        full_covariance=True,
        include_noise=False,
    )
```

The standalone GP call assumes the parameter vector is in the GP's saved FE coefficient order. Check `data["parameter_dof_coordinates"]` against `gp_checkpoint["parameter_dof_coordinates"]` or map the vector into that order first. The final RI helper below handles permutations explicitly.

### Final RI-VB-DeepONet

```python
import numpy as np
from train_ri_vb_deeponet import load_ri_vb_deeponet, predict_ri_field

model, checkpoint = load_ri_vb_deeponet(
    "./ri_vb_deeponet_result/ri_vb_deeponet.pt", device="cpu"
)
prediction = predict_ri_field(
    model, checkpoint, gp, gp_checkpoint,
    parameter=data["parameter"][0],
    branch_input=data["branch_inputs"][0],
    coordinates=data["targets"],
    parameter_dof_coordinates=data["parameter_dof_coordinates"],
    n_samples=100,
    seed=1234,
    full_covariance=True,
)
mean = prediction["mean"].cpu().numpy()
covariance = prediction["covariance"].cpu().numpy()
weight_covariance = prediction["epistemic_covariance"].cpu().numpy()
gp_covariance = prediction["gp_covariance"].cpu().numpy()

np.savez_compressed(
    "ri_prediction.npz",
    targets=data["targets"],
    truth=data["observable"][0],
    **{key: value.cpu().numpy() for key, value in prediction.items()},
)
print(mean.shape, covariance.shape)
```

For the reference grid, the mean has shape `(676,)` and the covariance has shape `(676, 676)`. Use `full_covariance=False` for marginal variances and standard deviations only; this avoids storing dense predictive covariance matrices. `return_samples=True` returns weight-conditioned mean draws, not samples of the full GP inadequacy distribution.

The final predictive mean and covariance are

$$
\boldsymbol\mu_{\rm RI}(m)=
\mathbb E_{q_{\rm fit}}[\mathcal F_{\mathbf w}(m)]
+\boldsymbol\mu_{\mathcal G}(m),
$$

$$
\mathbf K_{\rm RI}(m)=
\operatorname{Cov}_{q_{\rm fit}}[\mathcal F_{\mathbf w}(m)]
+\mathbf K_{\mathcal G}(m).
$$

The sum assumes independence of the frozen GP inadequacy and variational weight distribution. Neither residual-observation noise nor Cholesky jitter is included in the latent predictive covariance.

The trunk and GP spatial query locations can change within the unit square. However, branch sensors must remain fixed in the original order, and GP parameter coefficients must represent the field in the fixed FE basis. Matching DOF coordinates handles permutations, not changes in mesh triangulation. The two input vectors must describe the same parameter field. The supplied `predict_ri_field` returns detached tensors; differentiable inversion/design requires a separate autograd-compatible interface.

## 7. Generated results

```text
deeponet/
├── data_deeponet/
│   ├── pre/data.pkl
│   ├── fit/data.pkl
│   └── test/data.pkl
├── vb_deeponet_result/
│   ├── vb_deeponet.pt
│   ├── training_history.csv
│   ├── test_metrics.json
│   └── test_predictions.npz
├── deeponet_error_estimation/       # optional diagnostic run
│   ├── metrics.csv
│   ├── summary.json
│   └── sample_0000/fields.npz
├── deeponet_error_data/
│   ├── error_data.pkl
│   ├── gram_matrices.npz            # if requested
│   └── mean_error.npy
├── deeponet_gp_result/
│   ├── gp_inadequacy.pt
│   ├── variational_posterior.npz
│   └── test_metrics.json
└── ri_vb_deeponet_result/
    ├── ri_vb_deeponet.pt
    ├── training_config.json
    ├── training_history.csv
    ├── train_gp_statistics.npz
    ├── validation_gp_statistics.npz
    ├── test_gp_statistics.npz
    ├── gp_likelihood_cache/
    │   ├── train_cholesky.npy
    │   ├── validation_cholesky.npy
    │   └── test_cholesky.npy
    ├── test_metrics.json
    ├── test_predictions.npz
    └── test_field_001/field.npz
```

The tree lists principal outputs rather than every diagnostic file. Both operator trainers save `elbo_convergence`, `training_convergence`, `likelihood_convergence` and `kl_convergence` plots in PNG/PDF formats. The GP saves ELBO and validation RMSE convergence plots.

In final test-field exports, `mean`, `base_mean`, `gp_mean`, `epistemic_covariance`, `gp_covariance`, `covariance`, `std`, `truth` and `targets` permit separate assessment of the final network and inadequacy correction. Full covariance is saved for a small number of selected fields; `test_predictions.npz` contains marginal statistics for all test fields.

For comparison, examine mean relative Euclidean field error, RMSE and pointwise moment-matched 95% coverage in the two operator `test_metrics.json` files. The preliminary and final scripts use different likelihood structures (pointwise versus joint within-field predictive NLL); their NLL values should not be treated as directly equivalent joint scoring rules. Coverage is pointwise, not a simultaneous credible region for an entire field. The residual-estimation script separately reports physical FE $L^2$ errors.

## 8. Quick smoke test

For a small end-to-end check, keep the geometry and prior consistent and change the sample sizes in Steps 1 and 4 to:

| Dataset | Smoke-test count |
| --- | ---: |
| `pre` | 30 |
| `fit` | 30 |
| `test` | 10 |
| Residual error dataset | 20 |

Use `--nx 8 --nsensors 8 --ntargets 8` in all three solution generation commands. Leave residual-stage geometry inherited from the checkpoint. Set `--n_samples 3` in the optional validation command. Use new output directories or a separate working directory to avoid overwriting production results.

For the two operator trainers, reduce `--epochs` to `2`, `--batch_size` to `4`, both network widths to `16`, both depths to `1`, `--latent_dim` to `8`, `--mc_train` to `2`, `--mc_validation` to `3`, and `--mc_test` to `4`. For error generation use `--mc_samples 4` (also use 4 for optional error validation). For GP training use `--n_inducing 8 --epochs 2 --batch_size 128`. Set `--n_export 0` where supported and `--skip_paraview` for the residual scripts.

This is an interface and numerical sanity check, not a meaningful accuracy or calibration experiment. The commands have been checked against the supplied argument parsers; the full FE-to-surrogate workflow has not been executed as part of preparing this README.

## 9. Reproducibility and modeling considerations

- Preserve sensor order, observation coordinates, mesh connectivity, parameter DOF order, PDE settings and seed metadata. A matching mesh resolution alone does not guarantee identical FE ordering.
- Use independent preliminary, residual, final-fit and test allocations for scientific evaluation. Training-only normalization and held-out validation are implemented.
- Error generation learns corrections for the preliminary posterior mean, not for individual sampled weight realizations. One linearized solve is performed per residual field.
- The SVGP retains spatial covariance. Final training uses independent field likelihood blocks, neglecting GP cross-covariance between distinct training parameter realizations.
- The final network is retrained to complement a fixed preliminary inadequacy posterior; GP hyperparameters and variational inducing parameters are not jointly updated.
- The GP noise models residual-observation discrepancies. The final latent prediction excludes this noise and numerical stabilization.
- Monitor FE residuals, the quality of the residual estimate, held-out GP accuracy, jitter, and final predictive calibration. Small test runs do not establish convergence or research-level performance.
- Save both `ri_vb_deeponet.pt` and the corresponding `gp_inadequacy.pt` checkpoint. The final network checkpoint does not embed the full GP, so both are needed for final inference. Use the exact GP checkpoint used during fitting.
- Record the Python, FEniCS, hIPPYlib and PyTorch versions used for numerical experiments. Reproducibility across different platforms and GPU backends is not guaranteed.

## 10. Reference

Garg and Chakraborty, *Variational Bayes Deep Operator Network: A data-driven Bayesian solver for parametric differential equations*, arXiv:2206.05655. [Paper](https://arxiv.org/abs/2206.05655).

The preliminary VB-DeepONet follows the variational Bayesian branch–trunk approach. Residual-informed error estimation, Sobolev-informed GP inadequacy modeling, and the final GP-aware variational likelihood are the extensions implemented in this example.
