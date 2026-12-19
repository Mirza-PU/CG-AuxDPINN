# CG-AuxDPINN

**Strictly Second-Order Autograd and $\mathcal{O}(1)$-Scaled Residual-Gradient Regularization for Higher-Order Cosmological Differential Equations**

This repository accompanies the manuscript *"CG-AuxDPINN: Strictly Second-Order Autograd and $\mathcal{O}(1)$-Scaled Residual-Gradient Regularization for Higher-Order Cosmological Differential Equations"* by Mirza Mudassar Hussain (Institute of Mathematics, University of the Punjab, Lahore, Pakistan).

---

## Overview

Physics-Informed Neural Networks (PINNs) face two compounding bottlenecks on higher-order differential equations in General Relativity (GR) and cosmology:
1. **High-order autograd overhead:** Applying residual-gradient regularization (e.g., gPINNs / Double-PINN) directly to an $m$-th order DE forces nested automatic differentiation of order $m+1$ (e.g., 5th-order for 4th-order Starobinsky $f(R)$ gravity).
2. **Collocation overfitting:** Leaving residual derivatives unconstrained on sparse collocation grids leads to severe inter-node oscillations and large generalization gaps.

**CG-AuxDPINN** combines an $\mathcal{O}(1)$-scaled first-order auxiliary-variable reduction with residual-gradient (double-backpropagation) regularization, **strictly capping automatic differentiation nesting depth at order $2$ for any $m \ge 2$** while controlling the $H^1$-Sobolev energy of the residual.

---

## Key Features

- **Constant 2nd-Order Autograd Cap:** Reduces any $m$-th order normal-form ODE/PDE to a coupled first-order auxiliary system before applying residual-gradient regularization.
- **Spectral Conditioning ($\mathcal{O}(1)$ Scaling):** Normalizes auxiliary heads and compatibility residuals by characteristic frequency scales $\alpha_k$ to balance gradient norms in oscillatory regimes.
- **Hard Initial Conditions:** Enforces exact initial conditions identically via a smooth trial ansatz.
- **Reproducible 3-Stage Cosmology Suite:** Benchmarks against five baselines (`vanilla`, `gpinns`, `causal`, `double_pinn`, and the `aux_pinn` ablation):
  - **Stage 1:** Flat $\Lambda$CDM Cosmology (2nd-order ODE)
  - **Stage 2:** Pöschl–Teller Black-Hole Perturbation Wave Equation (1+1D, 2nd-order PDE, 48 sparse collocation points)
  - **Stage 3:** Scaled 4th-Order Starobinsky $f(R)$ Cosmology (4th-order ODE, 16 sparse collocation points)

---

## Stage 3 Headline Results (5-Seed CUDA Validation, $N=16$ Sparse Points)

| Method | Rel $L_2$ Error | Test Residual | Generalization Gap | Runtime (s) |
| :--- | :---: | :---: | :---: | :---: |
| Vanilla PINN | $4.62\times 10^{-4} \pm 4.3\times 10^{-4}$ | $9.38\times 10^{-1} \pm 6.5\times 10^{-1}$ | $1.62\times 10^{9} \pm 3.63\times 10^{9}$ | $74.0 \pm 2.2$ |
| gPINNs | $3.01\times 10^{-3} \pm 3.1\times 10^{-4}$ | $8.20 \pm 1.9$ | $28.87 \pm 16.41$ | $179.2 \pm 1.0$ |
| Causal PINN | $3.34\times 10^{-2} \pm 2.8\times 10^{-2}$ | $2.09\times 10^{5} \pm 1.4\times 10^{5}$ | $0.85 \pm 0.18$ | $64.5 \pm 0.9$ |
| Double-PINN | $3.01\times 10^{-3} \pm 3.1\times 10^{-4}$ | $8.20 \pm 1.9$ | $28.87 \pm 16.41$ | $178.3 \pm 0.5$ |
| Aux-PINN ($\lambda_{\mathrm{grad}}=0$) | $1.26\times 10^{-3} \pm 1.0\times 10^{-3}$ | $5.59\times 10^{-7} \pm 1.6\times 10^{-7}$ | $1.16 \pm 0.05$ | $23.9 \pm 0.9$ |
| **CG-AuxDPINN ($\lambda_{\mathrm{grad}}=10^{-5}$)** | **$7.87\times 10^{-4} \pm 5.7\times 10^{-4}$** | **$7.11\times 10^{-7} \pm 1.2\times 10^{-7}$** | **$1.10 \pm 0.04$** | **$50.0 \pm 2.0$** |

Compared to 5th-order `gpinns`/`double_pinn`, **CG-AuxDPINN** delivers:
- **$3.6\times$ speedup** ($p = 2.80\times 10^{-8}$)
- **$3.8\times$ lower relative $L_2$ error** ($p = 1.23\times 10^{-3}$)
- **$>10^7\times$ lower test residual** ($p = 6.59\times 10^{-4}$)
- **$26\times$ tighter generalization gap** ($p = 1.94\times 10^{-2}$)

---

## Implementation Details

- **Precision:** `torch.float64` (double precision) in PyTorch
- **Architecture:** 3 hidden layers, width 64, `tanh` activation, Xavier normal initialization
- **Optimization:** 2,000 steps of `AdamW` ($\text{lr}=2\times 10^{-3}$, cosine annealing) followed by up to 300 iterations of `L-BFGS` (strong Wolfe line search, history size 50)

---

## Citation

If you use this code or method in your research, please cite:

```bibtex
@article{hussain2026cgauxdpinn,
  title={CG-AuxDPINN: Strictly Second-Order Autograd and $\mathcal{O}(1)$-Scaled Residual-Gradient Regularization for Higher-Order Cosmological Differential Equations},
  author={Hussain, Mirza Mudassar},
  year={2026},
  url={[https://github.com/Mirza-PU](https://github.com/Mirza-PU)}
}
