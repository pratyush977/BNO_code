# Residual-Informed Bayesian Neural Operators (RI-BNO)

This repository provides the implementation of **Residual-Informed Bayesian Neural Operators (RI-BNO)**, a framework for learning neural operator inadequacy from governing partial differential equation (PDE) residuals to enable reliable prediction, Bayesian inference, and engineering design under uncertainty.

The framework integrates Bayesian neural operators, residual-informed a posteriori error estimation, and Gaussian process learning to improve predictive accuracy and uncertainty quantification. Its performance is investigated across different neural operator architectures and applications involving nonlinear PDEs, high-dimensional inverse problems, and risk-averse optimal design.

## Applications

### 1. Nonlinear Reaction–Diffusion: DeepONet

Implementation of the RI-BNO framework for a nonlinear reaction–diffusion equation using a DeepONet architecture. This application demonstrates the integration of residual-informed inadequacy learning with branch–trunk neural operator architectures and investigates improvements in predictive accuracy and uncertainty quantification.

### 2. Nonlinear Reaction–Diffusion: Latent-Subspace Neural Operator

Implementation of the RI-BNO framework for a nonlinear reaction–diffusion equation using a latent-subspace neural operator. Active subspace (AS) and proper orthogonal decomposition (POD) are employed for input and output dimensionality reduction, respectively, with a residual neural network learning the reduced parameter-to-state mapping.

### 3. MRI-Informed Glioma Inversion

Application of Bayesian neural operators to high-dimensional Bayesian inverse problems associated with glioma growth. The framework integrates MRI observations with a physics-based tumor growth model to infer spatially varying tumor proliferation and diffusion parameters, reconstruct tumor distributions, and quantify associated uncertainties.

### 4. Risk-Averse Design of Thermal Breaks

Application of Bayesian neural operators to the risk-averse optimal design of three-phase composite thermal breaks governed by coupled thermomechanical PDEs. The objective is to improve thermal insulation while satisfying mechanical safety constraints under material uncertainty, using differentiable neural operators to accelerate risk evaluation and design optimization.

## Repository Structure

- `application_NRD_DeepONet/` — Nonlinear reaction–diffusion benchmark using DeepONet.
- `application_NRD_Latent_Subspace/` — Nonlinear reaction–diffusion benchmark using a latent-subspace neural operator.
- `application_MRI_inversion/` — MRI-informed Bayesian inversion of glioma growth.
- `application_TB_design/` — Risk-averse design of thermal breaks.

Each application directory contains application-specific implementations and documentation for data generation, Bayesian neural operator training, residual-informed error estimation, Gaussian process learning, and the corresponding downstream prediction, inference, or optimization tasks.

## Installation

The current repository uses legacy FEniCS/DOLFIN (2019.1.0), hIPPYlib 3.x, and PyTorch 2.x. The proposed [environment.yml](environment.yml) pins FEniCS 2019.1.0, hIPPYlib 3.1.0, and PyTorch 2.5.1 for the current implementation, together with the main numerical dependencies. From the repository root, create the environment on Linux:

```bash
conda env create -f environment.yml
conda activate ri-bno
```

The environment includes the optional GPyTorch backend used by the latent-subspace example. Make the project-specific `geometric_mcmc` module and companion utilities available as described in the application READMEs. For GPU runs, use a PyTorch build compatible with the installed NVIDIA driver and CUDA environment. Follow each application README for required meshes, data and execution commands.

**Version provenance:** The manuscript currently reports PyTorch 1.13.1 for the original computations. The current repository includes scripts using `torch.func`, which require PyTorch 2.x. The environment above is a proposed environment for the updated code, not a verified export of the original experimental environment; it has not yet been tested end to end. Confirm the original software versions from the environment or run logs before changing the manuscript's reported version. In the original run environment, record the versions with:

```bash
python -c "import torch, dolfin; from importlib.metadata import version; print('PyTorch:', torch.__version__); print('FEniCS:', dolfin.__version__); print('hIPPYlib:', version('hippylib'))"
python -m torch.utils.collect_env
```

If hIPPYlib was installed from source without package metadata, record its release tag or Git commit instead.

## License

The original repository code is distributed under the [MIT License](LICENSE). Third-party software and any incorporated third-party code retain their respective licenses. MRI data are not covered by the MIT License and remain subject to the BraTS data-use terms.

## Citation

If you use this code, please cite:

```bibtex
@article{singh2026ribno,
  title   = {Residual-informed Bayesian neural operators for reliable model-based decisions},
  author  = {Singh, Pratyush Kumar and Cao, Lianghao and Pitman, E. Bruce and Faghihi, Danial},
  journal = {arXiv preprint arXiv:2611.19115},
  year    = {2026}
}
```

This code builds on [FEniCS](https://fenicsproject.org) and [hIPPYlib](https://hippylib.github.io):

- M. S. Alnæs et al., The FEniCS Project Version 1.5, *Archive of Numerical Software* 3 (2015).
- U. Villa, N. Petra, O. Ghattas, hIPPYlib: An extensible software framework for large-scale inverse problems governed by PDEs, *ACM Transactions on Mathematical Software* 47 (2021).

The MRI example uses data from the BraTS 2019 challenge
(https://www.med.upenn.edu/cbica/brats2019/data.html). Users of these data must cite:

- B. H. Menze et al., The Multimodal Brain Tumor Image Segmentation Benchmark (BRATS), *IEEE Transactions on Medical Imaging* 34 (2015).
- S. Bakas et al., Advancing The Cancer Genome Atlas glioma MRI collections with expert segmentation labels and radiomic features, *Scientific Data* 4 (2017).
- S. Bakas et al., Identifying the best machine learning algorithms for brain tumor segmentation, progression assessment, and overall survival prediction in the BRATS challenge, *arXiv:1811.02629* (2018).
