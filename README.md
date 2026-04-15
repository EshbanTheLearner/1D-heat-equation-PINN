# PINN — 1D Heat Equation

A Physics-Informed Neural Network (PINN) that solves the 1D heat (diffusion) equation without any labelled training data — the network learns purely from the physics.

---

## Problem Statement

**PDE:**

$$\frac{\partial u}{\partial t} = \alpha \frac{\partial^2 u}{\partial x^2}, \quad x \in [0, L],\; t \in [0, T]$$

**Initial condition:**

$$u(x, 0) = \sin\!\left(\frac{\pi x}{L}\right)$$

**Boundary conditions (Dirichlet):**

$$u(0, t) = 0, \quad u(L, t) = 0$$

**Analytical solution (used for validation only):**

$$u(x, t) = \sin\!\left(\frac{\pi x}{L}\right) \exp\!\left(-\alpha \left(\frac{\pi}{L}\right)^2 t\right)$$

Default parameters: `α = 0.01`, `L = 1.0`, `T = 1.0`.

---

## Results

![PINN results](pinn_heat_equation_results.png)

The 2×3 figure shows:

| Panel | Description |
|-------|-------------|
| Top-left | PINN prediction `u_θ(x, t)` — the network's learned solution |
| Top-centre | Exact analytical solution `u(x, t)` |
| Top-right | Absolute pointwise error (relative L2 ≈ **0.072 %**) |
| Bottom-left | Training loss history (total, PDE, IC, BC) on log scale |
| Bottom-centre | Temperature profiles at `t = 0.0, 0.5, 1.0` — dashed PINN vs solid exact |
| Bottom-right | Relative L2 error as a function of time |

---

## How It Works

### Network architecture

A fully-connected network maps `(x, t) → u`:

```
Input(2) → [Linear(20) → Tanh] × 4 → Linear(1)
```

`tanh` is used instead of ReLU because ReLU's second derivative is zero everywhere, which would nullify the `∂²u/∂x²` term in the PDE residual. Xavier (Glorot) initialisation is applied.

### Loss function

The total loss combines three physics-based terms — no labelled solution data is needed:

```
L = λ_pde · L_pde  +  λ_ic · L_ic  +  λ_bc · L_bc
```

| Term | What it enforces |
|------|-----------------|
| `L_pde` | PDE residual `∂u/∂t − α ∂²u/∂x²` is zero at 10 000 random interior points |
| `L_ic`  | Network matches the initial condition at 200 random points on `t = 0` |
| `L_bc`  | Network matches the Dirichlet BCs at 200 random points on `x = 0` and `x = L` |

Spatial and temporal derivatives are computed via `torch.autograd.grad` — automatic differentiation through the network itself.

### Two-phase training

| Phase | Optimiser | Steps | Purpose |
|-------|-----------|-------|---------|
| 1 | Adam (`lr = 1e-3`) | 5 000 | Fast, noisy convergence to a good basin |
| 2 | L-BFGS (strong Wolfe line search) | up to 500 | Quasi-Newton polishing of the solution |

L-BFGS works well for PINNs because the loss landscape is relatively smooth (no stochastic data noise).

---

## Requirements

```
pip install torch numpy matplotlib
```

Runs on CPU or CUDA automatically.

---

## Usage

```bash
python pinn_heat_equation.py
```

The script will:
1. Print training progress every 500 Adam steps and every 50 L-BFGS calls.
2. Report the final relative L2 error.
3. Save `pinn_heat_equation_results.png` and display the figure.

---

## Configuration

All key parameters are at the top of the script:

```python
ALPHA      = 0.01    # thermal diffusivity
L          = 1.0     # rod length
T          = 1.0     # total simulation time

N_INTERIOR = 10_000  # PDE collocation points
N_IC       = 200     # initial condition points
N_BC       = 200     # boundary condition points per wall
```

Network size and training schedule can be adjusted in the `PINN(...)` constructor call and `train(...)` call inside `__main__`.
