"""
Physics-Informed Neural Network (PINN) — 1D Heat Equation
==========================================================
 
PDE  :  du/dt = alpha * d²u/dx²    for x in [0, L], t in [0, T]
IC   :  u(x, 0) = sin(pi * x / L)
BC   :  u(0, t) = 0,  u(L, t) = 0
 
Analytical solution:
    u(x, t) = sin(pi * x / L) * exp(-alpha * (pi/L)^2 * t)
 
Requirements:
    pip install torch numpy matplotlib
 
Run:
    python pinn_heat_equation.py
"""

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import time

# ─────────────────────────────────────────────
# 0.  REPRODUCIBILITY & DEVICE
# ─────────────────────────────────────────────
torch.manual_seed(42)
np.random.seed(42)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")

# ─────────────────────────────────────────────
# 1.  PROBLEM PARAMETERS
# ─────────────────────────────────────────────
ALPHA = 0.01          # thermal diffusivity  (smaller = slower spread)
L     = 1.0           # rod length
T     = 1.0           # total time to simulate
 
# Collocation point counts
N_INTERIOR = 10_000   # random (x,t) points where we enforce the PDE
N_IC       =  200     # points at t=0 (initial condition)
N_BC       =  200     # points on x=0 and x=L (boundary conditions)

# ─────────────────────────────────────────────
# 2.  ANALYTICAL SOLUTION (ground truth)
# ─────────────────────────────────────────────
def u_exact(x: np.ndarray, t: np.ndarray) -> np.ndarray:
    """True solution — used only for validation, not for training."""
    return np.sin(np.pi * x / L) * np.exp(-ALPHA * (np.pi / L) ** 2 * t)

# ─────────────────────────────────────────────
# 3.  NEURAL NETWORK  u_θ(x, t)
# ─────────────────────────────────────────────
class PINN(nn.Module):
    """
    Fully-connected network mapping (x, t) → u.
 
    Architecture:
        Input(2) → [Linear(20) → Tanh] × 4 → Linear(1)
 
    Why tanh?
        ReLU's second derivative is 0 everywhere, which zeros out the
        d²u/dx² term in the PDE residual.  tanh is infinitely differentiable.
    """
 
    def __init__(self, hidden_layers: int = 4, hidden_dim: int = 20):
        super().__init__()
 
        layers = [nn.Linear(2, hidden_dim), nn.Tanh()]
        for _ in range(hidden_layers - 1):
            layers += [nn.Linear(hidden_dim, hidden_dim), nn.Tanh()]
        layers.append(nn.Linear(hidden_dim, 1))
 
        self.net = nn.Sequential(*layers)
        self._init_weights()
 
    def _init_weights(self):
        """Xavier (Glorot) init — works well with tanh."""
        for m in self.net.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)
 
    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x : shape (N, 1)  — spatial coordinate
            t : shape (N, 1)  — time coordinate
        Returns:
            u : shape (N, 1)  — predicted temperature
        """
        inp = torch.cat([x, t], dim=1)   # (N, 2)
        return self.net(inp)              # (N, 1)
    
# ─────────────────────────────────────────────
# 4.  COLLOCATION POINTS
# ─────────────────────────────────────────────
def sample_interior(n: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Random (x, t) in the open domain — requires_grad for autograd."""
    x = torch.rand(n, 1, device=DEVICE) * L
    t = torch.rand(n, 1, device=DEVICE) * T
    x.requires_grad_(True)
    t.requires_grad_(True)
    return x, t
 
 
def sample_ic(n: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Points at t=0 with known u = sin(πx/L)."""
    x = torch.rand(n, 1, device=DEVICE) * L
    t = torch.zeros(n, 1, device=DEVICE)
    u = torch.sin(np.pi * x / L)          # target values
    return x, t, u
 
 
def sample_bc(n: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Points on the two boundaries: x=0 and x=L.
    Both have u=0 (Dirichlet).
    """
    t = torch.rand(n, 1, device=DEVICE) * T   # n points per boundary
 
    x_left  = torch.zeros(n, 1, device=DEVICE)
    x_right = torch.full((n, 1), L, device=DEVICE)
 
    x_bc = torch.cat([x_left, x_right], dim=0)   # (2n, 1)
    t_bc = torch.cat([t,       t      ], dim=0)   # (2n, 1)
    u_bc = torch.zeros(2 * n, 1, device=DEVICE)   # all zeros
 
    return x_bc, t_bc, u_bc
 
# ─────────────────────────────────────────────
# 5.  PDE RESIDUAL  (the physics loss)
# ─────────────────────────────────────────────
def pde_residual(
    model: PINN,
    x: torch.Tensor,
    t: torch.Tensor,
) -> torch.Tensor:
    """
    Compute  r(x,t) = du/dt - alpha * d²u/dx²
 
    If the network is a perfect solution, r = 0 everywhere.
    We minimise mean(r²) as the PDE loss.
 
    torch.autograd.grad computes exact derivatives through the network
    — this is the core trick that makes PINNs possible.
    """
    u = model(x, t)                            # forward pass → (N, 1)
 
    # First-order derivatives
    du_dx = torch.autograd.grad(
        u, x,
        grad_outputs=torch.ones_like(u),
        create_graph=True,                     # need this to diff again
        retain_graph=True,
    )[0]                                        # (N, 1)
 
    du_dt = torch.autograd.grad(
        u, t,
        grad_outputs=torch.ones_like(u),
        create_graph=True,
        retain_graph=True,
    )[0]                                        # (N, 1)
 
    # Second-order spatial derivative
    d2u_dx2 = torch.autograd.grad(
        du_dx, x,
        grad_outputs=torch.ones_like(du_dx),
        create_graph=True,
        retain_graph=True,
    )[0]                                        # (N, 1)
 
    residual = du_dt - ALPHA * d2u_dx2
    return residual                             # should be ≈ 0
 

# ─────────────────────────────────────────────
# 6.  TOTAL LOSS
# ─────────────────────────────────────────────
def compute_loss(
    model: PINN,
    lambda_pde: float = 1.0,
    lambda_ic:  float = 1.0,
    lambda_bc:  float = 1.0,
) -> tuple[torch.Tensor, dict]:
    """
    Three-term loss:
        L = λ_pde * L_pde  +  λ_ic * L_ic  +  λ_bc * L_bc
 
    Weights (λ) let you balance the three contributions.
    Start with equal weights; tune if one term dominates.
    """
 
    # ── PDE residual ──
    x_r, t_r = sample_interior(N_INTERIOR)
    r = pde_residual(model, x_r, t_r)
    loss_pde = torch.mean(r ** 2)
 
    # ── Initial condition ──
    x_ic, t_ic, u_ic = sample_ic(N_IC)
    u_pred_ic = model(x_ic, t_ic)
    loss_ic = torch.mean((u_pred_ic - u_ic) ** 2)
 
    # ── Boundary conditions ──
    x_bc, t_bc, u_bc = sample_bc(N_BC)
    u_pred_bc = model(x_bc, t_bc)
    loss_bc = torch.mean((u_pred_bc - u_bc) ** 2)
 
    total = lambda_pde * loss_pde + lambda_ic * loss_ic + lambda_bc * loss_bc
 
    info = {
        "total": total.item(),
        "pde":   loss_pde.item(),
        "ic":    loss_ic.item(),
        "bc":    loss_bc.item(),
    }
    return total, info
 

# ─────────────────────────────────────────────
# 7.  TRAINING
# ─────────────────────────────────────────────
def train(
    model:       PINN,
    adam_steps:  int   = 5_000,
    lbfgs_steps: int   = 500,
    lr_adam:     float = 1e-3,
) -> list[dict]:
    """
    Two-phase training:
      Phase 1 — Adam  (fast, noisy convergence)
      Phase 2 — L-BFGS (quasi-Newton, polishes the solution)
 
    L-BFGS often improves PINNs significantly because the loss landscape
    is relatively smooth (no stochastic data noise).
    """
    history = []
 
    # ── Phase 1: Adam ──────────────────────────────────────────────────
    print("\n── Phase 1: Adam optimisation ──")
    optimiser = torch.optim.Adam(model.parameters(), lr=lr_adam)
 
    t0 = time.time()
    for step in range(1, adam_steps + 1):
        optimiser.zero_grad()
        loss, info = compute_loss(model)
        loss.backward()
        optimiser.step()
        history.append(info)
 
        if step % 500 == 0 or step == 1:
            elapsed = time.time() - t0
            print(
                f"  step {step:>5d} | total={info['total']:.4e} "
                f"| pde={info['pde']:.4e} | ic={info['ic']:.4e} "
                f"| bc={info['bc']:.4e} | {elapsed:.1f}s"
            )
 
    # ── Phase 2: L-BFGS ───────────────────────────────────────────────
    print("\n── Phase 2: L-BFGS optimisation ──")
    optimiser_lbfgs = torch.optim.LBFGS(
        model.parameters(),
        max_iter=lbfgs_steps,
        tolerance_grad=1e-9,
        tolerance_change=1e-11,
        history_size=50,
        line_search_fn="strong_wolfe",
    )
 
    lbfgs_calls = [0]
 
    def closure():
        optimiser_lbfgs.zero_grad()
        loss, info = compute_loss(model)
        loss.backward()
        lbfgs_calls[0] += 1
        history.append(info)
        if lbfgs_calls[0] % 50 == 0:
            print(
                f"  L-BFGS call {lbfgs_calls[0]:>4d} | "
                f"total={info['total']:.4e}"
            )
        return loss
 
    optimiser_lbfgs.step(closure)
    print(f"  L-BFGS finished after {lbfgs_calls[0]} function evaluations.")
 
    return history
 

# ─────────────────────────────────────────────
# 8.  EVALUATION & VISUALISATION
# ─────────────────────────────────────────────
def evaluate_and_plot(model: PINN, history: list[dict]):
    """
    Produces a 2×3 figure:
      Row 1 — PINN prediction, exact solution, absolute error
      Row 2 — Loss curves, 1D temperature profiles at three time slices,
               error vs time slice
    """
    model.eval()
 
    # ── Build evaluation grid ──────────────────────────────────────────
    Nx, Nt = 200, 200
    x_vals = np.linspace(0, L, Nx)
    t_vals = np.linspace(0, T, Nt)
    X, Tg = np.meshgrid(x_vals, t_vals)             # each (Nt, Nx)
 
    x_flat = torch.tensor(X.ravel(), dtype=torch.float32, device=DEVICE).unsqueeze(1)
    t_flat = torch.tensor(Tg.ravel(), dtype=torch.float32, device=DEVICE).unsqueeze(1)
 
    with torch.no_grad():
        u_pred_flat = model(x_flat, t_flat).cpu().numpy().ravel()
 
    U_pred  = u_pred_flat.reshape(Nt, Nx)
    U_exact = u_exact(X, Tg)
    Error   = np.abs(U_pred - U_exact)
 
    l2_rel = np.linalg.norm(U_pred - U_exact) / np.linalg.norm(U_exact) * 100
    print(f"\nRelative L2 error: {l2_rel:.4f} %")
 
    # ── Plot ───────────────────────────────────────────────────────────
    fig = plt.figure(figsize=(16, 9))
    fig.patch.set_facecolor("#0f1117")
    gs  = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.35)
 
    cmap_temp  = "inferno"
    cmap_error = "viridis"
 
    def styled_ax(gs_pos, title):
        ax = fig.add_subplot(gs_pos)
        ax.set_facecolor("#1a1d27")
        ax.set_title(title, color="white", fontsize=10, pad=8)
        ax.tick_params(colors="gray", labelsize=8)
        for spine in ax.spines.values():
            spine.set_edgecolor("#444")
        return ax
 
    # ── 1. PINN prediction ──
    ax1 = styled_ax(gs[0, 0], "PINN prediction  u_θ(x, t)")
    im1 = ax1.contourf(X, Tg, U_pred, levels=60, cmap=cmap_temp)
    plt.colorbar(im1, ax=ax1).ax.tick_params(colors="gray", labelsize=7)
    ax1.set_xlabel("x", color="gray", fontsize=8)
    ax1.set_ylabel("t", color="gray", fontsize=8)
 
    # ── 2. Exact solution ──
    ax2 = styled_ax(gs[0, 1], "Exact solution  u(x, t)")
    im2 = ax2.contourf(X, Tg, U_exact, levels=60, cmap=cmap_temp)
    plt.colorbar(im2, ax=ax2).ax.tick_params(colors="gray", labelsize=7)
    ax2.set_xlabel("x", color="gray", fontsize=8)
    ax2.set_ylabel("t", color="gray", fontsize=8)
 
    # ── 3. Absolute error ──
    ax3 = styled_ax(gs[0, 2], f"Absolute error  (L2 = {l2_rel:.3f} %)")
    im3 = ax3.contourf(X, Tg, Error, levels=60, cmap=cmap_error)
    plt.colorbar(im3, ax=ax3).ax.tick_params(colors="gray", labelsize=7)
    ax3.set_xlabel("x", color="gray", fontsize=8)
    ax3.set_ylabel("t", color="gray", fontsize=8)
 
    # ── 4. Loss curves ──
    ax4 = styled_ax(gs[1, 0], "Training loss history")
    total_loss = [h["total"] for h in history]
    pde_loss   = [h["pde"]   for h in history]
    ic_loss    = [h["ic"]    for h in history]
    bc_loss    = [h["bc"]    for h in history]
    steps      = range(1, len(total_loss) + 1)
    ax4.semilogy(steps, total_loss, color="#7B68EE", lw=1.2, label="Total")
    ax4.semilogy(steps, pde_loss,   color="#FF6B6B", lw=0.9, label="PDE",  alpha=0.8)
    ax4.semilogy(steps, ic_loss,    color="#4ECDC4", lw=0.9, label="IC",   alpha=0.8)
    ax4.semilogy(steps, bc_loss,    color="#F7DC6F", lw=0.9, label="BC",   alpha=0.8)
    ax4.legend(fontsize=7, facecolor="#1a1d27", labelcolor="white", framealpha=0.5)
    ax4.set_xlabel("Optimiser step", color="gray", fontsize=8)
    ax4.set_ylabel("Loss (log scale)", color="gray", fontsize=8)
 
    # ── 5. Temperature profiles at three time slices ──
    ax5 = styled_ax(gs[1, 1], "Temperature profiles at t = 0.0, 0.5, 1.0")
    slice_times  = [0.0, 0.5, 1.0]
    slice_colors = ["#FF6B6B", "#F7DC6F", "#4ECDC4"]
    for ts, col in zip(slice_times, slice_colors):
        idx = np.argmin(np.abs(t_vals - ts))
        ax5.plot(x_vals, U_exact[idx], color=col, lw=1.8,
                 label=f"exact  t={ts}")
        ax5.plot(x_vals, U_pred[idx],  color=col, lw=1.0,
                 linestyle="--", label=f"PINN   t={ts}")
    ax5.legend(fontsize=6, facecolor="#1a1d27", labelcolor="white", framealpha=0.5,
               ncol=2)
    ax5.set_xlabel("x", color="gray", fontsize=8)
    ax5.set_ylabel("u(x, t)", color="gray", fontsize=8)
 
    # ── 6. L2 error vs time ──
    ax6 = styled_ax(gs[1, 2], "L2 error over time")
    l2_per_t = [
        np.linalg.norm(U_pred[i] - U_exact[i]) / (np.linalg.norm(U_exact[i]) + 1e-12)
        for i in range(Nt)
    ]
    ax6.plot(t_vals, l2_per_t, color="#7B68EE", lw=1.5)
    ax6.fill_between(t_vals, l2_per_t, alpha=0.15, color="#7B68EE")
    ax6.set_xlabel("t", color="gray", fontsize=8)
    ax6.set_ylabel("Relative L2 error", color="gray", fontsize=8)
 
    plt.suptitle(
        "PINN — 1D Heat Equation   (α = {}, L = {}, T = {})".format(ALPHA, L, T),
        color="white", fontsize=13, y=1.01,
    )
 
    out = "pinn_heat_equation_results.png"
    plt.savefig(out, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    print(f"Plot saved → {out}")
    plt.show()


# ─────────────────────────────────────────────
# 9.  MAIN
# ─────────────────────────────────────────────
if __name__ == "__main__":
 
    print("=" * 60)
    print("  PINN — 1D Heat Equation")
    print(f"  alpha={ALPHA}   L={L}   T={T}")
    print(f"  Interior pts: {N_INTERIOR}   IC pts: {N_IC}   BC pts: {N_BC}")
    print("=" * 60)
 
    # Build model
    model = PINN(hidden_layers=4, hidden_dim=20).to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"\nNetwork: 4 hidden layers × 20 neurons, tanh  ({n_params} parameters)")
 
    # Train
    t_start = time.time()
    history = train(model, adam_steps=5_000, lbfgs_steps=500)
    print(f"\nTotal training time: {time.time() - t_start:.1f}s")
 
    # Evaluate + plot
    evaluate_and_plot(model, history)