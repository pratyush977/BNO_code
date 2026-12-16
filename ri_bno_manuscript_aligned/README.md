# Bayesian inference of tumor growth using RI-BNO

This repository implements the MRI inference example of *Residual-informed Bayesian neural operators for reliable model-based decisions*. Generate synthetic finite-element (FE) trajectories, train preliminary neural operators, construct residual-informed error observations, learn inadequacy with a Gaussian process (GP), and train the final RI-BNO. Infer spatially varying mobility and proliferation using FE, vanilla BNO (vBNO), or RI-BNO, then sample their parameter posteriors using gpCN.

## Requirements

Python 3.10+, legacy FEniCS/DOLFIN (2019.1) and `mshr` for FE simulations, and:

```bash
pip install numpy scipy torch matplotlib opencv-python-headless pytest
```

Use one MPI rank for FE computations. Prepare registered BraTS-derived masks (see [BraTS 2019](https://www.med.upenn.edu/cbica/brats2019/data.html)) and the common synthetic training geometry. Coordinates must be in mm; supply the actual in-plane image spacing instead of assuming 1 mm/pixel. Use `--device cuda` for compatible learning/inversion stages if available. Run from this directory.

**Important:** This is a manuscript-aligned reference implementation, not a verified reproduction of all reported results. The FE solver uses P2 states and P1 parameters, but the current ML and observation interfaces use vertex-sampled outputs. See [IMPLEMENTATION_NOTES.md](IMPLEMENTATION_NOTES.md) for remaining differences and configuration choices. Regenerate training data and checkpoints; do not mix old archives with the revised workflow.

## Files and execution

### 1. `tumor_model.py`

Evaluates a time-dependent FE tumor-growth trajectory for prescribed physical mobility and proliferation fields. Saves the terminal and penultimate tumor fields and final nutrient field.

```bash
python tumor_model.py --brain-mask data/common_brain.png \
    --tumor-mask data/synthetic_initial_tumor.png --pixel-spacing 1 1
```

### 2. `generate_dataset.py`

Generates independent log-GRF draws, synthetic FE solutions and derivative-informed AS bases; creates separate vBNO, preliminary and final datasets, a common test set and an independent error-input pool. Defaults use 1,024 vBNO, 256 preliminary, 256 final, 512 residual inputs and 100 test realizations.

```bash
python generate_dataset.py --brain-mask data/common_brain.png \
    --initial-mask data/synthetic_initial_tumor.png --output-dir data \
    --pixel-spacing 1 1 --num-steps 240
```

Use `--mesh data/common_mesh.xdmf` to supply an existing common mesh in mm. For the 250-day forward study, generate a separate dataset with `--num-steps 250` and retrain all operators.

### 3. `train_tumor_bno.py`

Trains the vBNO baseline and three independent preliminary Bayesian neural operators using LRSFN. The baseline and preliminary models use separate output directories.

```bash
python train_tumor_bno.py --data-file data/tumor_dataset_vbno.npz \
    --input-basis data/basis_vbno_u_T.npz --target u_T \
    --output-dir training_vbno

for target in u_T u_T_minus_1 n_T; do
    python train_tumor_bno.py --data-file data/tumor_dataset_pre.npz \
        --input-basis "data/basis_pre_${target}.npz" \
        --target "$target" --n-train 256 --output-dir training_result
done
```

### 4. `pde_error.py`

Computes the terminal tumor error estimate from the three preliminary predictions and the linearized PDE residual. An optional single-realization check is:

```bash
python pde_error.py --data-file data/error_parameters.npz \
    --training-dir training_result --count 1 --output-dir error_check
```

### 5. `generate_error_dataset.py`

Generates 512 residual-informed observations on the independent parameter pool without additional transient FE simulations. Saves `error_data/error_dataset.npz`.

```bash
python generate_error_dataset.py --data-file data/error_parameters.npz \
    --training-dir training_result --output-dir error_data --count 512
```

### 6. `train_tumor_gp.py`

Fits the sparse variational inadequacy GP on the residual-informed observations. The checkpoint contains its latent predictive mean and covariance model.

```bash
python train_tumor_gp.py --data-file error_data/error_dataset.npz \
    --output-dir gp_result
```

### 7. `train_ri_bno.py`

Trains the final inadequacy-aware terminal-state BNO using the independent final FE dataset, fixed GP corrections and LRSFN. The Bayesian weight checkpoint is saved under `ri_bno_result/u_T/`.

```bash
python train_ri_bno.py --data-file data/tumor_dataset_final.npz \
    --input-basis data/basis_final_u_T.npz \
    --gp-checkpoint gp_result/gp_inadequacy.pt \
    --output-dir ri_bno_result/u_T
```

`bayesian_training.py` provides shared mass-weighted POD, Gaussian likelihood and approximate evidence-selection routines; imported automatically by both trainers. Use `--fixed-data-std --data-std VALUE` only if intentionally disabling evidence selection.

### 8. `invert_tumor_fe.py`

Computes the FE-based MAP estimate on a patient-specific brain mesh using a prescribed initial tumor within the observed core. The defaults use the MRI study's physical parameters and log-GRF priors.

```bash
python invert_tumor_fe.py --brain-mask data/patient_brain.png \
    --initial-mask data/patient_initial_tumor.png \
    --observation-mask data/patient_core.png --pixel-spacing 1 1 \
    --output-dir inversion_fe
```

### 9. `invert_tumor_surrogate.py`

Computes MAP estimates using a posterior-weight-averaged likelihood for vBNO and RI-BNO, including the latent GP covariance for RI-BNO. The patient MRI tumor mask must be rigidly registered to the common training geometry; no patient-specific retraining is performed.

```bash
python invert_tumor_surrogate.py --model vbno \
    --checkpoint training_vbno/u_T/surrogate_lrsfn_laplace.pt \
    --mesh-data data/tumor_dataset_vbno.npz \
    --observation-mask data/patient_core_registered.png \
    --output-dir inversion_vbno

python invert_tumor_surrogate.py --model ribno \
    --checkpoint ri_bno_result/u_T/ri_bno_lrsfn_laplace.pt \
    --gp-checkpoint gp_result/gp_inadequacy.pt \
    --mesh-data data/tumor_dataset_final.npz \
    --observation-mask data/patient_core_registered.png \
    --output-dir inversion_ribno
```

### 10. `verify_surrogate_map.py`

Interpolates the inferred log-parameter fields to the registered patient mesh and propagates them through the patient-initialized FE model without refitting.

```bash
python verify_surrogate_map.py --surrogate-map inversion_ribno/map_estimate.npz \
    --fe-result inversion_fe/map_estimate.npz --output-dir verification_ribno
```

Repeat with `inversion_vbno` for vBNO verification.

### 11. `mcmc_tumor_fe.py`

Samples the FE parameter posterior using gpCN with a low-rank Laplace reference. Saves posterior fields, traces, infiltration probabilities and sampling diagnostics.

```bash
python mcmc_tumor_fe.py --map-result inversion_fe/map_estimate.npz \
    --output-dir mcmc_fe
```

### 12. `mcmc_tumor_surrogate.py`

Samples the vBNO or RI-BNO parameter posterior using the same marginalized likelihood as the corresponding MAP inversion. Uses the respective common-domain MAP result and registered MRI observations.

```bash
python mcmc_tumor_surrogate.py --model vbno \
    --checkpoint training_vbno/u_T/surrogate_lrsfn_laplace.pt \
    --map-result inversion_vbno/map_estimate.npz --output-dir mcmc_vbno

python mcmc_tumor_surrogate.py --model ribno \
    --checkpoint ri_bno_result/u_T/ri_bno_lrsfn_laplace.pt \
    --gp-checkpoint gp_result/gp_inadequacy.pt \
    --map-result inversion_ribno/map_estimate.npz --output-dir mcmc_ribno
```

The default gpCN step size is 0.2, with 1,000 burn-in iterations, convergence checks beginning at 5,000 total iterations and a configurable cap. Keep `--weight-samples` and `--weight-seed` consistent between surrogate MAP and MCMC.

## Tests

`test_gpcn.py` and `test_manuscript_alignment.py` provide small numerical regression tests. The FE Hessian test requires legacy DOLFIN.

```bash
pytest -q test_gpcn.py test_manuscript_alignment.py
```
