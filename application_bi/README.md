# Bayesian Inference of Tumor Growth using RI-BNO

This repository implements a residual-informed Bayesian neural operator (RI-BNO) framework for inferring spatially varying tumor mobility ($D$) and proliferation ($G$) from MRI-derived tumor observations. The workflow consists of generating finite element (FE) solutions, training preliminary neural operators, estimating their errors using PDE residuals, learning the inadequacy with a Gaussian process (GP), and training the final RI-BNO. Bayesian inversion is then performed using FE, vanilla BNO (vBNO), and RI-BNO. The MRI data for BraTS dataset is avaliable at : https://www.med.upenn.edu/cbica/brats2019/data.html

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
    --interface-length 0.02 --nutrient-no-flux --num-steps 400
```

For batch data generation, call `TumorModel.solve_array(m)` for each parameter realization. Prepare independent preliminary and final training archives (`data/tumor_dataset.npz`, `data/tumor_dataset_final.npz`) and an input-only pool (`data/error_parameters.npz`): save `inputs` of shape `(N, 2, d)` in `D, G` order, `outputs` of shape `(N, 3, d)` in `u_T, u_T_minus_1, n_T` order (not needed for the error pool), and `dof_coordinates`, `mesh_coordinates`, `mesh_cells`, `vertex_to_dof`, `dt`, `num_steps`, `formulation` and physical coefficients. Here, `d` is the number of scalar FE DOFs. Save the common mesh as `data/mesh.xdmf`.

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
    --training-dir training_result --H 0.02 --count 1 \
    --output-dir error_check
```

### 4. `generate_error_dataset.py`

Generates the residual-informed observation dataset mapping $(D,G)$ to the estimated tumor error `e_est`. The dataset is saved as `error_data/error_dataset.npz`.

```bash
python generate_error_dataset.py --data-file data/error_parameters.npz \
    --training-dir training_result --output-dir error_data \
    --H 0.02 --count 500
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
    --formulation phase_field --H 0.02 --M 0.1 --nutrient-no-flux \
    --num-steps 400 --log-parameters --output-dir inversion_fe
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

## Notes

- The commands assume user-supplied masks, parameter realizations and training archives; adjust sample counts and training settings to your data (`--help` lists available options).
- Use the same phase-field formulation, mesh, initial conditions, boundary conditions and time grid throughout. The example `H = 0.02` must be replaced with your actual model value. For matching initial profiles, use `invert_tumor_fe.mask_values(..., smoothing=2.5)` to initialize `TumorModel` during dataset generation instead of its different default profile.
- Inversion uses deterministic weight-MAP predictions (plus the GP mean for RI-BNO) and fixed MRI observation noise, not posterior sampling. This repository is intended for research use, not clinical decision-making.
