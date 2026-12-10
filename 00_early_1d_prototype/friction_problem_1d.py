import numpy as np
from pinn_core_1d import TanhMLP, train_adam

# Representative (assumed, not measured) normal contact pressure profile:
# two localized high-pressure zones, representing the toe-separator's two
# actual contact faces (against the big toe and the second toe).
def p_of_x(x):
    bump1 = np.exp(-((x - 0.28) ** 2) / (2 * 0.07 ** 2))
    bump2 = np.exp(-((x - 0.72) ** 2) / (2 * 0.07 ** 2))
    return 0.05 + 0.95 * (bump1 + bump2)   # small baseline + two peaks, normalized ~[0.05,1]

L = 1.0
G_t = 1.0          # normalized effective shear stiffness (G_eff * fabric thickness)
mu_fwd = 0.35        # assumed representative anisotropic friction coefficients
mu_bwd = 0.65        # (snake-scale-inspired: low one direction, high the other)
U_L = 0.05           # prescribed relative slip at x=L (normalized)

def phi(x):      return x * (L - x)
def dphi(x):     return L - 2 * x
def d2phi(x):    return -2.0 * np.ones_like(x)

def trial_u(x, model):
    N, dN, d2N = model.forward_derivs(x)
    G = 0.0 + (x / L) * (U_L - 0.0)          # linear BC interpolation: u(0)=0, u(L)=U_L
    dG = (U_L - 0.0) / L
    d2G = 0.0
    ph, dph, d2ph = phi(x), dphi(x), d2phi(x)
    u = G + ph * N
    du = dG + dph * N + ph * dN
    d2u = d2G + d2ph * N + 2 * dph * dN + ph * d2N
    return u, du, d2u

def make_loss(mu, x_colloc, model):
    tau = mu * p_of_x(x_colloc) / G_t   # source term f(x) = tau(x)/(G*t)
    def loss(params):
        model.set_params(params)
        _, _, d2u = trial_u(x_colloc, model)
        residual = d2u - tau
        return np.mean(residual ** 2)
    return loss

def quadrature_reference(mu, x_fine):
    """Essentially-exact reference solution via double numerical integration
    of u'' = f(x), fit to u(0)=0, u(L)=U_L. Serves as the validation benchmark."""
    f = mu * p_of_x(x_fine) / G_t
    # first integration: u'(x) = u'(0) + int_0^x f
    from scipy.integrate import cumulative_trapezoid
    F1 = cumulative_trapezoid(f, x_fine, initial=0.0)
    # second integration: u(x) = u(0) + int_0^x (u'(0) + F1) dx
    F2 = cumulative_trapezoid(F1, x_fine, initial=0.0)
    # u(x) = u'(0)*x + F2 ; solve u'(0) from u(L)=U_L
    up0 = (U_L - F2[-1]) / x_fine[-1]
    u_ref = up0 * x_fine + F2
    return u_ref

if __name__ == "__main__":
    x_colloc = np.linspace(0, L, 200)
    x_fine = np.linspace(0, L, 400)
    results = {}
    for direction, mu in [('forward', mu_fwd), ('backward', mu_bwd)]:
        model = TanhMLP(n_hidden=24)
        log = []
        loss_fn = make_loss(mu, x_colloc, model)
        model = train_adam(model, loss_fn, epochs=900, lr=0.03, verbose_every=150, log=log)
        u_pred, du_pred, _ = trial_u(x_fine, model)
        u_ref = quadrature_reference(mu, x_fine)
        rel_l2_err = np.sqrt(np.mean((u_pred - u_ref) ** 2)) / np.sqrt(np.mean(u_ref ** 2))
        tau_field = mu * p_of_x(x_fine)
        net_traction = np.trapezoid(tau_field, x_fine)
        results[direction] = dict(x=x_fine, u_pred=u_pred, u_ref=u_ref,
                                   rel_l2_err=rel_l2_err, tau=tau_field,
                                   net_traction=net_traction, log=log, mu=mu)
        print(f"[{direction}] mu={mu}  final_loss={log[-1][1]:.3e}  "
              f"rel_L2_err_vs_quadrature={rel_l2_err*100:.3f}%  "
              f"net_traction={net_traction:.4f}")

    anis_ratio = results['backward']['net_traction'] / results['forward']['net_traction']
    print(f"\nAnisotropy ratio (backward/forward net traction): {anis_ratio:.3f}")

    np.savez('/home/claude/fabric_pinn/friction_results.npz',
              x=x_fine,
              u_fwd=results['forward']['u_pred'], u_fwd_ref=results['forward']['u_ref'],
              u_bwd=results['backward']['u_pred'], u_bwd_ref=results['backward']['u_ref'],
              tau_fwd=results['forward']['tau'], tau_bwd=results['backward']['tau'],
              err_fwd=results['forward']['rel_l2_err'], err_bwd=results['backward']['rel_l2_err'],
              anis_ratio=anis_ratio)
