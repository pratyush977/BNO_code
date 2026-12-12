# Residual-Informed Bayesian Neural Operators (RI-BNO)

This repository provides the implementation of **Residual-Informed Bayesian Neural Operators (RI-BNO)**, a framework for learning neural operator inadequacy from governing partial differential equation (PDE) residuals to enable reliable prediction, Bayesian inference, and engineering design under uncertainty.

The framework integrates Bayesian neural operators, residual-informed a posteriori error estimation, and Gaussian process learning to improve predictive accuracy and uncertainty quantification. Its performance is investigated across different neural operator architectures and applications involving nonlinear PDEs, high-dimensional inverse problems, and risk-averse optimal design.

## Applications

### 1. [Nonlinear Reaction–Diffusion: DeepONet](./application_NRD_DeepOnet)

Implementation of the RI-BNO framework for a nonlinear reaction–diffusion equation using a DeepONet architecture. This application demonstrates the integration of residual-informed inadequacy learning with branch–trunk neural operator architectures and investigates improvements in predictive accuracy and uncertainty quantification.

### 2. [Nonlinear Reaction–Diffusion: Latent-Subspace Neural Operator](./application_NRD_Latent_Subspace)

Implementation of the RI-BNO framework for a nonlinear reaction–diffusion equation using a latent-subspace neural operator. Active subspace (AS) and proper orthogonal decomposition (POD) are employed for input and output dimensionality reduction, respectively, with a residual neural network learning the reduced parameter-to-state mapping.

### 3. [MRI-Informed Glioma Inversion](./application_MRI_inference)

Application of Bayesian neural operators to high-dimensional Bayesian inverse problems associated with glioma growth. The framework integrates MRI observations with a physics-based tumor growth model to infer spatially varying tumor proliferation and diffusion parameters, reconstruct tumor distributions, and quantify associated uncertainties.

### 4. [Risk-Averse Design of Thermal Breaks](./application_TB_design)

Application of Bayesian neural operators to the risk-averse optimal design of three-phase composite thermal breaks governed by coupled thermomechanical PDEs. The objective is to improve thermal insulation while satisfying mechanical safety constraints under material uncertainty, using differentiable neural operators to accelerate risk evaluation and design optimization.

## Repository Structure

- `application_NRD_DeepOnet/` — Nonlinear reaction–diffusion benchmark using DeepONet.
- `application_NRD_Latent_Subspace/` — Nonlinear reaction–diffusion benchmark using a latent-subspace neural operator.
- `application_MRI_inference/` — MRI-informed Bayesian inversion of glioma growth.
- `application_TB_design/` — Risk-averse topology optimization of thermal breaks.

Each application directory contains application-specific implementations and documentation for data generation, Bayesian neural operator training, residual-informed error estimation, Gaussian process learning, and the corresponding downstream prediction, inference, or optimization tasks.

Refer to the README within each application directory for software requirements and execution instructions.
