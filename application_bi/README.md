# Residual-Informed Bayesian Neural Operators for Tumor Growth Inversion

This repository implements a residual-informed Bayesian neural operator (RI-BNO) framework for inferring spatially varying tumor mobility and proliferation fields from terminal-time MRI-derived tumor observations. A time-dependent finite element (FE) model provides reference solutions, while reduced neural operators and a sparse variational Gaussian process (GP) provide a computationally efficient, inadequacy-aware surrogate for Bayesian inversion.

The implementation supports comparison of FE, vanilla Bayesian neural operator (vBNO), and RI-BNO maximum a posteriori (MAP) estimates under a common prior and observation likelihood.

## 1. Problem formulation

Let $m=(D,G)$ denote the spatially varying mobility and proliferation fields on a two-dimensional brain domain $\Omega$. The phase-field tumor model is

$$
\begin{aligned}
\partial_t u &= \nabla\cdot\left(Du^2(1-u)^2\nabla\mu_T\right)+Gu(1-u)n,\\
\mu_T &= 2Ku(2u^2-3u+1)-H^2\Delta u,\\
\partial_t n &= \nabla\cdot(M\nabla n)-Run,
\end{aligned}
$$

where $u$ is the tumor volume fraction, $n$ is the nutrient concentration, $\mu_T$ is the chemical potential, and $K,H,M,R$ are prescribed model coefficients. The FE implementation uses scalar CG1 elements, a mixed tumor–chemical-potential formulation, and backward Euler time stepping with lagged tumor-dependent nutrient consumption. Natural zero-flux conditions are used for tumor and chemical potential; nutrient boundary conditions are configurable.

The forward operator returns three fields:

$$
\mathcal F(m)=(u_T,u_{T-1},n_T),
$$

where $u_{T-1}$ denotes the penultimate time step. Three independent preliminary neural operators are trained for these outputs. Only the terminal tumor field is used for final RI-BNO training and inversion.

## 2. Repository structure

```text
tumor_growth/
├── README.md
├── tumor_model.py               # Time-dependent FE forward model
├── train_tumor_bno.py           # Independent preliminary neural operators
├── pde_error.py                 # Linearized residual error estimation
├── generate_error_dataset.py    # Residual-informed observation generation
├── train_tumor_gp.py            # Sparse variational inadequacy GP
├── train_ri_bno.py               # Final inadequacy-aware Bayesian training
├── invert_tumor_fe.py           # Reference FE MAP inversion
├── invert_tumor_surrogate.py    # vBNO and RI-BNO MAP inversion
└── data/                       # User-provided masks and parameter datasets
```

Use the canonical filenames above (remove any upload suffixes such as `(2)` or `(4)`) because the Python modules import one another by these names. The data directories and trained checkpoints are generated or supplied separately; no patient images or parameter realization generator are included in the eight scripts.

## 3. Installation

The FE components require **legacy FEniCS/DOLFIN (2019.1)** with PETSc support and `mshr` for image-based mesh generation. They run in serial. The neural network, GP, and surrogate inversion components require PyTorch (with `torch.func.functional_call`, i.e., PyTorch 2.x), NumPy, SciPy and Matplotlib. OpenCV is required for mask preprocessing. Use a Python 3.10+ environment compatible with the legacy FE installation.

In an existing compatible FEniCS environment, install the remaining Python dependencies as needed:

```bash
python -m pip install numpy scipy torch matplotlib opencv-python-headless
```

For GPU training, install a PyTorch build appropriate for the available CUDA environment. Use `--device cpu` or `--device cuda` in the learning and surrogate inversion scripts. A separate learning environment without FEniCS is also possible; transfer the NPZ datasets, checkpoints and metadata between environments. Neither GPyTorch nor hIPPYlib is required by these scripts. ParaView is optional for inspecting PVD, XDMF and VTU outputs.

The repository does not include a pinned environment file. Check the compatibility of NumPy, SciPy and PyTorch with your particular DOLFIN installation before updating dependencies.

## 4. Data preparation

Provide registered grayscale images on the same pixel grid:

```text
data/image_brain.png       # Brain domain mask/image
data/ic_brain_mask.png     # Initial tumor mask
data/final_brain_mask.png  # Observed terminal tumor mask
```

The brain mesh is constructed from the largest external contour. Image coordinates are converted to Cartesian coordinates by reversing the vertical axis. Correlation lengths and model coefficients must be consistent with the resulting pixel-based mesh units.

The training archives must contain the following arrays in a common scalar CG1 DOF ordering (`N`: number of realizations, `d`: number of scalar DOFs):

| Key | Shape | Description |
| --- | --- | --- |
| `inputs` | `(N, 2, d)` | Physical fields, channel order `D`, `G` |
| `outputs` | `(N, 3, d)` | `u_T`, `u_T_minus_1`, `n_T` |
| `dof_coordinates` | `(d, 2)` | Coordinates in scalar DOF order |
| `mesh_coordinates` | `(d, 2)` | Mesh vertices in vertex order |
| `mesh_cells` | `(n_cells, 3)` | Triangle connectivity (vertex indices) |
| `vertex_to_dof` | `(d,)` | Vertex-to-DOF permutation |
| `input_names` | `(2,)` | `['D', 'G']` |
| `output_names` | `(3,)` | `['u_T', 'u_T_minus_1', 'n_T']` |
| `dt`, `num_steps`, `formulation` | Scalar | Time-stepping and PDE metadata |

Use separate parameter pools for preliminary FE training, residual-informed observations, and final FE training. Reserve independent validation/test realizations. The input-only error pool does not require `outputs`. All pools must use the same mesh and DOF ordering for a given fixed-geometry experiment.

### Generate FE solution data

`TumorModel.solve_array(m)` evaluates one physical parameter realization and returns `(3, d)`. Supply your own parameter realizations (e.g., samples from a prescribed Gaussian random field, transformed to positive physical coefficients if needed). The following example builds the mesh once, saves it, and generates compatible training archives. It uses the FE inversion's `mask_values` helper deliberately so the initial tumor profile agrees with the reference inversion.

Run from the repository root after preparing three independent `.npy` arrays (`preliminary_parameters.npy`, `final_parameters.npy`, `error_parameters.npy`), each with shape `(N, 2, d)` in the generated mesh's DOF order. In practice, generate these arrays **after** constructing the mesh below, or load a previously saved mesh and verify their coordinates/order before solving.

```python
from pathlib import Path
import dolfin as df
import numpy as np
from tumor_model import TumorConfig, TumorModel, mesh_from_brain_mask
from invert_tumor_fe import mask_values

Path("data").mkdir(exist_ok=True)
mesh = mesh_from_brain_mask("data/image_brain.png", resolution=64)
V = df.FunctionSpace(mesh, "CG", 1)
u0, n0 = mask_values(V, "data/ic_brain_mask.png", smoothing=2.5)

# H is an illustrative value: replace it throughout with your actual coefficient.
cfg = TumorConfig(formulation="phase_field", dt=0.01, num_steps=400,
                  interface_length=0.02, nutrient_diffusivity=0.1,
                  nutrient_consumption=1.0, potential_coefficient=0.025,
                  nutrient_boundary=None)
model = TumorModel(V, u0, n0, config=cfg)
with df.XDMFFile("data/mesh.xdmf") as f:
    f.write(mesh)

meta = dict(dof_coordinates=V.tabulate_dof_coordinates(),
            mesh_coordinates=mesh.coordinates(), mesh_cells=mesh.cells(),
            vertex_to_dof=df.vertex_to_dof_map(V),
            input_names=np.array(["D", "G"]),
            output_names=np.array(["u_T", "u_T_minus_1", "n_T"]),
            dt=cfg.dt, num_steps=cfg.num_steps, formulation=cfg.formulation,
            K=cfg.potential_coefficient, H=cfg.interface_length,
            M=cfg.nutrient_diffusivity, R=cfg.nutrient_consumption,
            u_0=u0, n_0=n0)

for source, destination, solve in [
    ("preliminary_parameters", "tumor_dataset", True),
    ("final_parameters", "tumor_dataset_final", True),
    ("error_parameters", "error_parameters", False),
]:
    m = np.load(f"data/{source}.npy", allow_pickle=False)
    assert m.ndim == 3 and m.shape[1:] == (2, V.dim())
    assert np.isfinite(m).all() and (m > 0).all()
    payload = dict(meta, inputs=m)
    if solve:
        payload["outputs"] = np.stack([model.solve_array(p) for p in m])
    np.savez_compressed(f"data/{destination}.npz", **payload)
```

For a single FE solve, `tumor_model.py --help` describes its standalone CLI; its `solution.npz` contains a single `m` and `outputs` array, not the batched training archive. For large datasets, replace the in-memory stacking example with chunked storage if necessary.

> **Consistency requirement:** Both the forward and FE inversion CLIs default to `legacy`, but residual-informed estimation requires `phase_field`. Use the latter throughout the RI-BNO workflow. In addition, `TumorModel.from_masks` and FE inversion initialize the tumor with different sigmoid amplitudes and default smoothing lengths. The explicit initialization above avoids this mismatch. Keep the initial condition, geometry, coefficients, boundary conditions and observation time identical in all comparisons. The example uses no-flux nutrient boundaries and 400 steps; these are explicit choices, not the defaults of the FE inversion CLI.

## 5. Training the preliminary neural operators

The preliminary operator uses a fixed affine input encoder, a GELU feedforward network in latent space, and a POD output decoder. By default, the input and output bases are centered Euclidean POD bases fitted using only training realizations; an externally computed active-subspace input encoder is supported.

The neural network weights are optimized from random initialization using low-rank saddle-free Newton (LRSFN), with randomized Hessian eigenspaces and matrix-free Hessian-vector products. An optional low-rank, stabilized Laplace representation is saved after optimization (the default relative-error objective is not a calibrated Gaussian likelihood).

Train the three independent outputs:

```bash
for target in u_T u_T_minus_1 n_T; do
    python train_tumor_bno.py \
        --data-file data/tumor_dataset.npz \
        --output-dir training_result --target "$target" \
        --n-train 900 --n-validation 50 --n-test 50 \
        --input-rank 100 --output-rank 100 --width 125 --depth 1 \
        --epochs 300 --lrsfn-rank 20 --hessian-rank 50 --device cpu
done
```

Each target produces `training_result/<target>/surrogate_lrsfn_laplace.pt`, `test_predictions.npz`, training history, metrics and optional mesh-based visualization. Keep the sidecar NPZ files: the error generation and inversion stages use them to check DOF ordering and metadata. Adjust the sample counts to your actual dataset size; the example requires at least 1,000 preliminary realizations.

## 6. Residual-informed inadequacy observations

For each new input, evaluate the three preliminary operators to obtain $\widehat u_T$, $\widehat u_{T-1}$ and $\widehat n_T$. The terminal-time tumor residual is

$$
\langle\mathcal R(m,u),v\rangle =
\left(\frac{u-u^-}{\Delta t}-Gu(1-u)n,v\right)_\Omega
+\left(Du^2(1-u)^2\nabla\mu_T(u),\nabla v\right)_\Omega.
$$

The estimated operator inadequacy solves the linearized equation

$$
\delta_u\mathcal R(m,\widehat u_T)[e_{\mathrm{est}}]
=-\mathcal R(m,\widehat u_T).
$$

`pde_error.py` recovers the weak chemical potential and solves a mixed linearized FE system for the tumor and chemical-potential corrections. The previous tumor and nutrient predictions are held fixed. No new full time-dependent FE solve or FE truth field is required for each observation.

```bash
python generate_error_dataset.py \
    --data-file data/error_parameters.npz \
    --training-dir training_result --output-dir error_data \
    --count 500 --dt 0.01 --K 0.025 --H 0.02 --device cpu
```

The output `error_data/error_dataset.npz` contains `inputs`, `e_est`, mesh metadata, preliminary predictions, corrected terminal fields, and residual diagnostics. The script also saves the mean error field as PVD and a vector plot. A separate input pool is recommended. `--same-training-pool` excludes preliminary train/validation/test indices only when the source archive has exactly the same sample ordering and enough unused samples. `--evaluate-reference` enables optional diagnostics if FE outputs are provided. A decreasing residual is not proof of a decreasing true solution error.

## 7. Sparse variational GP training

The inadequacy GP learns the mapping $(D,G,\mathbf x)\mapsto e_{\mathrm{est}}(\mathbf x)$ using a product of a functional RBF and a spatial Matérn-5/2 kernel:

$$
k((m,\mathbf x),(m',\mathbf x'))=\sigma_f^2 k_{\mathcal M}(m,m')k_\Omega(\mathbf x,\mathbf x').
$$

The functional distance uses separately normalized $L^2$ and gradient energies for $D$ and $G$ in a fixed basis. The default is an $H^1$-weighted POD representation. A whitened full-covariance variational distribution over inducing variables is fitted by minibatch ELBO maximization with Adam. The data split is performed by complete parameter realizations, not by individual spatial observations.

```bash
python train_tumor_gp.py \
    --data-file error_data/error_dataset.npz --output-dir gp_result \
    --rank 100 --energy 0.99 --n-inducing 256 \
    --epochs 100 --batch-size 2048 --lr 0.005 \
    --steps-per-epoch 200 --device cpu
```

The optional `--steps-per-epoch 200` caps the number of minibatches for large meshes; omit it for full passes through all training pairs. The GP checkpoint is saved at `gp_result/gp_inadequacy.pt`. The script exports validation curves, test metrics, zero and mean-field baselines, and posterior predictions. `--export-full-covariance` enables dense test covariance exports (quadratic memory in spatial DOFs).

## 8. Final RI-BNO training

With the GP fixed, the final observation model is

$$
u_T^{(i)}\mid m^{(i)},w,\mathcal E\sim
\mathcal N\left(\mathcal F_w(m^{(i)})+\mu_\eta(m^{(i)}),
C_\eta(m^{(i)})+\sigma_{\mathrm{data}}^2 I\right).
$$

The final output basis is constructed from mean-corrected training solutions. The latent GP covariance is projected into the output POD space, retaining its correlations without storing a full nodal covariance matrix for each sample. GP observation noise is not added to the latent inadequacy covariance. Training uses a new randomly initialized network, a fixed Gaussian weight prior, a prescribed data standard deviation and LRSFN-only optimization. A low-rank Laplace approximation is computed using the signed, unscaled likelihood curvature and prior precision.

```bash
python train_ri_bno.py \
    --data-file data/tumor_dataset_final.npz \
    --gp-checkpoint gp_result/gp_inadequacy.pt \
    --output-dir ri_bno_result/u_T \
    --n-train 900 --n-validation 50 --n-test 50 \
    --input-rank 100 --output-rank 100 --width 125 --depth 1 \
    --epochs 300 --lrsfn-rank 20 --hessian-rank 50 \
    --prior-precision 1.0 --data-std 0.001 --device cpu
```

The final checkpoint is `ri_bno_result/u_T/ri_bno_lrsfn_laplace.pt`. Keep the GP checkpoint with it. The data noise value is illustrative and fixed, not estimated via evidence maximization. The likelihood uses independent per-realization covariance blocks, neglecting GP cross-realization covariance. Inspect the final gradient norm and curvature stabilization diagnostics before interpreting the Laplace approximation.

## 9. Bayesian inversion

Let $y=u_{\mathrm{MRI}}$ be the tumor field derived from the final MRI mask. The inversion minimizes

$$
\mathcal J(m)=\tfrac12\|\mathcal F(m)-y\|_{\Sigma_{\mathrm{MRI}}^{-1}}^2
+\tfrac12\|m-\bar m\|_{R_{\mathrm{pr}}}^2,
$$

where $\Sigma_{\mathrm{MRI}}=\sigma_{\mathrm{MRI}}^2 I$ and $R_{\mathrm{pr}}$ is the block-diagonal BiLaplacian prior precision. Independent priors with constant spatial means are assigned to mobility and proliferation. All three forward models use the same prior-preconditioned Gauss–Newton CG optimization and Armijo line search.

| Inversion setting | Example value |
| --- | --- |
| Physical reference values for D and G | 1.0, 1.0 |
| Prior standard deviations | 0.1, 0.1 |
| Correlation lengths | 40, 40 (mesh units) |
| Prior boundary condition | Robin |
| MRI observation noise standard deviation | 0.25 |
| Maximum MAP / inner CG iterations | 10 / 20 |

The following example infers $m=(\log D,\log G)$ to ensure positivity. In this parameterization the prior is Gaussian in log space, with means given by the logarithms of the supplied physical reference values (lognormal medians), and standard deviations in log space. Remove `--log-parameters` for direct positive-field MAP inversion. The training `--log-inputs` option is independent: surrogate checkpoints transform physical inputs internally if that flag was used during training.

### 9.1 FE reference inversion

```bash
python invert_tumor_fe.py \
    --brain-mask data/image_brain.png \
    --initial-mask data/ic_brain_mask.png \
    --observation-mask data/final_brain_mask.png --mesh data/mesh.xdmf \
    --output-dir inversion_fe --formulation phase_field \
    --H 0.02 --K 0.025 --M 0.1 --R 1.0 --nutrient-no-flux \
    --dt 0.01 --num-steps 400 --smoothing 2.5 \
    --D-mean 1.0 --G-mean 1.0 --D-std 0.1 --G-std 0.1 \
    --D-length 40 --G-length 40 --noise-std 0.25 \
    --log-parameters --max-iter 10 --cg-maxiter 20 --check-gradient
```

The FE solver computes gradients using a discrete time-dependent adjoint and Gauss–Newton Hessian actions using tangent-linear and adjoint sweeps. It exports the mesh, MRI observation, MAP fields, configuration and diagnostics.

### 9.2 vBNO inversion

```bash
python invert_tumor_surrogate.py --model vbno \
    --checkpoint training_result/u_T/surrogate_lrsfn_laplace.pt \
    --model-data data/tumor_dataset.npz \
    --fe-result inversion_fe/map_estimate.npz \
    --output-dir inversion_vbno --device cpu --check-gradient
```

### 9.3 RI-BNO inversion

```bash
python invert_tumor_surrogate.py --model ribno \
    --checkpoint ri_bno_result/u_T/ri_bno_lrsfn_laplace.pt \
    --gp-checkpoint gp_result/gp_inadequacy.pt \
    --model-data data/tumor_dataset_final.npz \
    --fe-result inversion_fe/map_estimate.npz \
    --output-dir inversion_ribno --device cpu --check-gradient
```

Both surrogate inversions load the observation and mesh from `--fe-result` and automatically read the adjacent FE `config.json` (or use `--fe-config`). They start at the prior mean, not the FE MAP. PyTorch autograd replaces FE derivatives; the RI-BNO prediction includes the parameter-dependent GP mean and its derivative. No time-dependent FE solve is required. Supply `--mesh-data data/tumor_dataset_final.npz --observation-mask data/final_brain_mask.png` instead of `--fe-result` to invert without first running FE inversion, together with the appropriate prior and optimization settings. Provide the original training archive via `--model-data` to enable mesh/time verification.

**Scope:** The implemented inverse likelihood uses the fixed MRI noise covariance for all three approaches. It uses weight-MAP surrogate predictions (plus the GP mean for RI-BNO), not marginalization over neural-network weights or GP predictive uncertainty. The weight posterior from RI-BNO training is distinct from the posterior on the physical parameters. These inversion scripts compute parameter MAP estimates, not parameter posterior samples or credible intervals.

## 10. Results and verification

| Directory | Main results |
| --- | --- |
| `training_result/<target>/` | Preliminary checkpoint, test predictions, metrics and loss history |
| `error_data/` | Residual-informed dataset, residual diagnostics, mean error field |
| `gp_result/` | Trained GP, variational posterior, test metrics and prediction fields |
| `ri_bno_result/u_T/` | Final RI-BNO checkpoint, Laplace factors, test predictions and metrics |
| `inversion_fe/` | MAP archive, PVD/XDMF fields, mesh and optimization history |
| `inversion_vbno/`, `inversion_ribno/` | MAP archive, `map_fields.vtu`, metrics and optimization history |

Load a MAP estimate in physical parameter space:

```python
import numpy as np
with np.load("inversion_ribno/map_estimate.npz", allow_pickle=False) as result:
    D_map, G_map = result["m"]       # physical fields, (2, d)
    u_map = result["u_T_MAP"]
    u_mri = result["u_MRI"]
    coordinates = result["dof_coordinates"]
    m_opt = result["optimization_parameter"]  # direct or logarithmic unknowns
```

Compare Dice scores (nodal threshold 0.5), relative nodal reconstruction errors, objective histories and convergence status. Use `--check-gradient` to compare directional derivatives with central finite differences. For a physically meaningful comparison, additionally propagate the surrogate-based MAP parameter fields through the same FE forward model, after checking their DOF ordering. Report computational timings with consistent settings and hardware; do not assume a converged MAP if the iteration limit was reached.

## 11. Reproducibility and limitations

- Preserve the exact mesh, parameter ordering, initial fields, time grid, boundary conditions and physical coefficients for each experiment. A fixed-mesh neural operator cannot be transferred directly to a different patient geometry or initial condition.
- Use independent training, residual-observation, final-fitting and evaluation realizations; do not infer independence from filenames alone. Retain all configurations, seeds, split indices and checkpoint files.
- GP inducing locations may move within the spatial bounding box rather than the actual brain domain. Use `--fixed-spatial` to retain the initialized spatial positions.
- Monitor the residual correction, GP baseline errors and uncertainty coverage; auxiliary surrogate errors can affect the final-time residual estimate.
- Load only trusted checkpoints. Some scripts protect existing outputs with `--overwrite`; other scripts can replace files directly. Use distinct result directories for separate experiments.
- This is research software. It has not been validated for clinical diagnosis, prognosis or treatment decisions. The example coefficients, prior and noise values must be selected and verified for the intended experiment.

## Citation and license

Add the associated RI-BNO manuscript citation and the repository's chosen license before public release. No publication identifier or license is specified in the supplied code.
