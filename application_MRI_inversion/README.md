# Bayesian Inference of Tumor Growth using RI-BNO

This repository implements a residual-informed Bayesian neural operator (RI-BNO) framework for inferring spatially varying tumor mobility ($D$) and proliferation ($G$) from MRI-derived tumor observations. The workflow consists of generating finite element (FE) solutions, training preliminary neural operators, estimating their errors using PDE residuals, learning the inadequacy with a Gaussian process (GP), and training the final RI-BNO. Bayesian inversion is then performed using FE, vanilla BNO (vBNO), and RI-BNO, followed by gpCN posterior sampling to quantify uncertainty in $D$, $G$, and tumor infiltration. The MRI data for BraTS dataset is available at: https://www.med.upenn.edu/cbica/brats2019/data.html

## Requirements

Python 3.10+, legacy FEniCS/DOLFIN (2019.1) with `mshr` for FE simulations, and the following Python packages:

```bash
pip install numpy scipy torch matplotlib opencv-python-headless
```

Run the commands below from the repository root using the filenames shown. Use `--device cuda` for learning and surrogate inversion on a compatible GPU.

## Files and execution

### 1. `tumor_model.py`

Solves the time-dependent FE tumor growth model for given $D$ and $G$, returning the final and penultimate tumor volume fractions and final nutrient concentration.

```bash
python tumor_model.py --brain-mask data/image_brain.png \
    --tumor-mask data/ic_brain_mask.png --formulation phase_field \
    --interface-length 0.01 --nutrient-no-flux --dt 1 --num-steps 240
```

For batch data generation, use `TumorConfig(dt=1., num_steps=240, formulation="phase_field", interface_length=0.01, potential_coefficient=0.025, nutrient_diffusivity=1., nutrient_consumption=10., nutrient_boundary=None)` and call `TumorModel.solve_array(m)` for each physical parameter realization. The single-run CLI above is a smoke test; the batch API is needed to set the manuscript values of nutrient mobility and consumption. Prepare independent preliminary and final training archives (`data/tumor_dataset.npz`, `data/tumor_dataset_final.npz`) and an input-only pool (`data/error_parameters.npz`): save `inputs` of shape `(N, 2, d)` in `D, G` order, `outputs` of shape `(N, 3, d)` in `u_T, u_T_minus_1, n_T` order (not needed for the error pool), and `dof_coordinates`, `mesh_coordinates`, `mesh_cells`, `vertex_to_dof`, `dt`, `num_steps`, `formulation` and physical coefficients. Here, `d` is the number of scalar FE DOFs. Save the common mesh as `data/mesh.xdmf`.

### 2. `train_tumor_bno.py`

Trains three independent preliminary neural operators using LRSFN. Each model is saved under `training_result/<target>/`.

```bash
for target in u_T u_T_minus_1 n_T; do
    python train_tumor_bno.py --data-file data/tumor_dataset.npz \
        --target "$target" --output-dir training_result
done
```

### 3. `pde_error.py`

Computes a residual-informed a posteriori error estimate for the final tumor field using the three preliminary surrogates. Run a single-sample check as follows (optional before Step 4):

```bash
python pde_error.py --data-file data/error_parameters.npz \
    --training-dir training_result --dt 1 --K 0.025 --H 0.01 --count 1 \
    --output-dir error_check
```

### 4. `generate_error_dataset.py`

Generates the residual-informed observation dataset mapping $(D,G)$ to the estimated tumor error `e_est`. The dataset is saved as `error_data/error_dataset.npz`.

```bash
python generate_error_dataset.py --data-file data/error_parameters.npz \
    --training-dir training_result --output-dir error_data \
    --dt 1 --K 0.025 --H 0.01 --count 500
```

### 5. `train_tumor_gp.py`

Trains a sparse variational GP on the residual-informed error dataset to predict the mean and covariance of the inadequacy field.

```bash
python train_tumor_gp.py --data-file error_data/error_dataset.npz \
    --output-dir gp_result --n-inducing 256 --epochs 100
```

### 6. `train_ri_bno.py`

Trains the final inadequacy-aware BNO for the terminal tumor field using the learned GP mean and covariance. The final checkpoint is saved in `ri_bno_result/u_T/`.

```bash
python train_ri_bno.py --data-file data/tumor_dataset_final.npz \
    --gp-checkpoint gp_result/gp_inadequacy.pt \
    --output-dir ri_bno_result/u_T --epochs 300
```

### 7. `invert_tumor_fe.py`

Performs FE-based Bayesian inversion to obtain the MAP estimates of $D$ and $G$ from the observed tumor field, using independent BiLaplacian priors with constant means.

```bash
python invert_tumor_fe.py --brain-mask data/image_brain.png \
    --initial-mask data/ic_brain_mask.png \
    --observation-mask data/final_brain_mask.png --mesh data/mesh.xdmf \
    --formulation phase_field --H 0.01 --M 1 --R 10 --nutrient-no-flux \
    --dt 1 --num-steps 240 --log-parameters --binary-observation \
    --D-mean 0.03688316740124 --G-mean 0.006737946999085 \
    --D-std 0.387298334620742 --G-std 0.316227766016838 \
    --D-length 30 --G-length 20 --noise-std 0.1 --max-iter 50 \
    --output-dir inversion_fe
```

### 8. `invert_tumor_surrogate.py`

Performs Bayesian inversion using the trained vBNO or RI-BNO with PyTorch autograd, retaining the FE inversion's prior and MRI likelihood settings. MAP fields and diagnostics are saved in the specified output directories.

**vBNO:**

```bash
python invert_tumor_surrogate.py --model vbno \
    --checkpoint training_result/u_T/surrogate_lrsfn_laplace.pt \
    --model-data data/tumor_dataset.npz \
    --fe-result inversion_fe/map_estimate.npz --output-dir inversion_vbno
```

**RI-BNO:**

```bash
python invert_tumor_surrogate.py --model ribno \
    --checkpoint ri_bno_result/u_T/ri_bno_lrsfn_laplace.pt \
    --gp-checkpoint gp_result/gp_inadequacy.pt \
    --model-data data/tumor_dataset_final.npz \
    --fe-result inversion_fe/map_estimate.npz --output-dir inversion_ribno
```

### 9. `mcmc_tumor_fe.py`

Samples the FE-based posterior using a low-rank Laplace-informed gpCN proposal initialized at the FE MAP. It saves retained parameter samples, posterior fields, infiltration probabilities and sampling diagnostics.

```bash
python mcmc_tumor_fe.py --map-result inversion_fe/map_estimate.npz \
    --output-dir mcmc_fe
```

### 10. `mcmc_tumor_surrogate.py`

Samples the vBNO or RI-BNO posterior using the same gpCN method and a likelihood averaged over posterior neural-network weights (with analytic integration of the latent GP for RI-BNO). It recomputes the MAP for this marginalized likelihood, optionally starting from the deterministic surrogate MAP.

**vBNO:**

```bash
python mcmc_tumor_surrogate.py --model vbno \
    --checkpoint training_result/u_T/surrogate_lrsfn_laplace.pt \
    --model-data data/tumor_dataset.npz \
    --fe-result inversion_fe/map_estimate.npz \
    --map-result inversion_vbno/map_estimate.npz --output-dir mcmc_vbno
```

**RI-BNO:**

```bash
python mcmc_tumor_surrogate.py --model ribno \
    --checkpoint ri_bno_result/u_T/ri_bno_lrsfn_laplace.pt \
    --gp-checkpoint gp_result/gp_inadequacy.pt \
    --model-data data/tumor_dataset_final.npz \
    --fe-result inversion_fe/map_estimate.npz \
    --map-result inversion_ribno/map_estimate.npz --output-dir mcmc_ribno
```

Both samplers default to the manuscript's log-field priors (means -3.3 and -5.0, variances 0.15 and 0.1, lengths 30 and 20 mm), MRI noise standard deviation 0.1, gpCN step size 0.2, burn-in 1,000 and convergence checks beginning before a minimum of 5,000 total iterations. The maximum is 10,000; `--laplace-rank 30` and `--weight-samples 50` (surrogate only) are configurable implementation choices, not reported physical-parameter sampling settings. Use `--use-saved-prior` to retain a different prior/noise model from the FE configuration.

Results include `chain_*.npz` (retained optimization-space samples; exponentiate if `log_parameters` in `metrics.json` is true), `map_fields.npz`, `posterior_summary.npz`, `posterior_fields.vtu`, `laplace_reference.npz`, `trace.csv`, and `metrics.json`. Each output directory must be fresh. Optional numerical tests: `python -m pytest -q test_gpcn.py` (requires pytest).

## Notes

- Provide registered masks, mesh and training archives; keep units, physical coefficients, time grid and boundary conditions consistent. Correlation lengths are in mesh units: use mm or convert the stated lengths to your mesh coordinate units. The existing CG1 forward/adjoint code differs from the manuscript's quadratic state discretization and constant initial nutrient; the sampler retains the saved FE physics and initialization rather than silently changing them. The supplied surrogate loader requires compatible mesh/DOF geometry; the paper's distinct patient/common domains need additional interpolation.
- Steps 7–8 use deterministic MAP predictions, whereas steps 9–10 use the posterior targets described above. FE gpCN uses the available Gauss–Newton curvature; the surrogate uses exact autograd curvature of the marginalized likelihood. The manuscript does not give the exact convergence thresholds or parameter-Hessian rank; these are exposed via `--help`. The RI-BNO spatial covariance requires a one-time dense factorization; use adequate RAM. Research software, not clinical decision-making software.
