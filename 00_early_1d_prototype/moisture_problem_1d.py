import numpy as np
from scipy.integrate import cumulative_trapezoid
from pinn_core_1d import TanhMLP, train_adam

D = 0.15          # diffusion coefficient (normalized)
v0 = 1.0          # baseline drift velocity magnitude
c0, c1 = 1.0, 0.0 # boundary concentrations: source (skin side) -> open edge

def v_uniform(x):
    return np.full_like(x, v0)

def v_patterned(x, n_bumps=3, contrast=0.6):
    """Beetle-inspired alternating drive: near-stagnant 'hydrophilic collection'
    zones alternating with fast 'hydrophobic transport' zones, smoothed with tanh
    so the field stays differentiable."""
    phase = np.sin(2 * np.pi * n_bumps * x)
    smooth = np.tanh(3 * phase)          # smoothed square-wave-like alternation
    return v0 * (1 + contrast * smooth)

def phi(x):    return x * (1 - x)
def dphi(x):   return 1 - 2 * x
def d2phi(x):  return -2.0 * np.ones_like(x)

def trial_c(x, model):
    N, dN, d2N = model.forward_derivs(x)
    G = c0 + x * (c1 - c0)
    dG = (c1 - c0)
    ph, dph, d2ph = phi(x), dphi(x), d2phi(x)
    c = G + ph * N
    dc = dG + dph * N + ph * dN
    d2c = d2ph * N + 2 * dph * dN + ph * d2N
    return c, dc, d2c

def make_loss(v_fn, x_colloc, model):
    v_vals = v_fn(x_colloc)
    def loss(params):
        model.set_params(params)
        c, dc, d2c = trial_c(x_colloc, model)
        residual = D * d2c - v_vals * dc     # steady advection-diffusion: D c'' - v c' = 0
        return np.mean(residual ** 2)
    return loss

def quadrature_reference(v_fn, x_fine):
    """Exact (up to quadrature) solution via integrating factor for
    D c'' - v(x) c' = 0  =>  w=c', D w' = v w  =>  w(x)=w0*exp((1/D)int v dx)."""
    v_vals = v_fn(x_fine)
    V = cumulative_trapezoid(v_vals, x_fine, initial=0.0)
    ratio = np.exp(V / D)
    # c(x) = c0 + w0 * int_0^x ratio(s) ds ; solve w0 from c(1)=c1
    I = cumulative_trapezoid(ratio, x_fine, initial=0.0)
    w0 = (c1 - c0) / I[-1]
    c_ref = c0 + w0 * I
    return c_ref

if __name__ == "__main__":
    x_colloc = np.linspace(0, 1, 220)
    x_fine = np.linspace(0, 1, 400)
    results = {}
    for label, vfn in [('uniform', v_uniform), ('patterned', v_patterned)]:
        model = TanhMLP(n_hidden=24)
        log = []
        loss_fn = make_loss(vfn, x_colloc, model)
        model = train_adam(model, loss_fn, epochs=900, lr=0.03, verbose_every=150, log=log)
        c_pred, _, _ = trial_c(x_fine, model)
        c_ref = quadrature_reference(vfn, x_fine)
        rel_l2_err = np.sqrt(np.mean((c_pred - c_ref) ** 2)) / np.sqrt(np.mean(c_ref ** 2))
        results[label] = dict(c_pred=c_pred, c_ref=c_ref, rel_l2_err=rel_l2_err, log=log)
        print(f"[{label}] final_loss={log[-1][1]:.3e}  rel_L2_err_vs_quadrature={rel_l2_err*100:.3f}%")

    mid_idx = np.argmin(np.abs(x_fine - 0.5))
    c_uniform_mid = results['uniform']['c_pred'][mid_idx]
    c_patterned_mid = results['patterned']['c_pred'][mid_idx]
    pct_reduction = (c_uniform_mid - c_patterned_mid) / c_uniform_mid * 100
    print(f"\nMidpoint concentration: uniform={c_uniform_mid:.4f}  patterned={c_patterned_mid:.4f}")
    print(f"Midpoint reduction from patterned wettability: {pct_reduction:.2f}%")

    np.savez('/home/claude/fabric_pinn/moisture_results.npz',
              x=x_fine,
              c_uniform=results['uniform']['c_pred'], c_uniform_ref=results['uniform']['c_ref'],
              c_patterned=results['patterned']['c_pred'], c_patterned_ref=results['patterned']['c_ref'],
              err_uniform=results['uniform']['rel_l2_err'], err_patterned=results['patterned']['rel_l2_err'],
              pct_reduction=pct_reduction)
