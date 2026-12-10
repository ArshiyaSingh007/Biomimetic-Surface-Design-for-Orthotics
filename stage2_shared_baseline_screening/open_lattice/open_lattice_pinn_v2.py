"""v2: 3D deep-energy PINN, periodic patch of a lattice-textured silicone pad against a skin slab, on the common
baseline setup (pinn_baseline materials, mu=0.6, baseline mean contact pressure) with the shear stage run to GROSS SLIP
and mu(c) as two bounding branches (falling / rising).  Units: mm, MPa, s.  Both bodies compressible Neo-Hookean.
Usage: python lattice_pinn_v2.py <lattice|smooth> <outdir> [quick]   (env NT = torch threads)
"""
import sys, os, math, json, time
import numpy as np, torch, torch.nn as nn

torch.manual_seed(0); np.random.seed(0)
torch.set_num_threads(int(os.environ.get("NT", 4)))
GEOM = sys.argv[1]; OUT = sys.argv[2]; QUICK = len(sys.argv) > 3
LAT = GEOM == "lattice"

# ---------------- parameters ----------------
def lame_mu(E, nu): return E / (2 * (1 + nu))
P = dict(pitch=0.6, strut=float(os.environ.get("STRUT", 0.2)), layers=2, backing=0.8, skin_t=1.0,
         E_si=1.0, nu_si=0.47, E_sk=0.15, nu_sk=0.45,           # pinn_baseline materials
         P0=0.071,                                                # baseline mean contact pressure (71 kPa)
         d_step=0.3, d_max=3.6, mu0=0.6,                          # shear ramp to gross slip; baseline Coulomb mu
         fall_ratio=0.57, rise_ratio=1.75,                        # mu(c): mu0*(1-0.43 s) | mu0*(1+0.75 s), s=m/m_ref in [0,1]
         k_n=100.0, eps=0.003,
         T=600.0, s0=1e-3, D_o=5e-4, D_c=5e-5, k_drain=4e-3, k_evap_o=1e-3, k_evap_c=2e-4)
p, w = P["pitch"], P["strut"]; H = P["layers"] * p; tb = P["backing"]; ts = P["skin_t"]
A_cell = p * p
MAT = dict(si=(lame_mu(P["E_si"], P["nu_si"]), P["nu_si"]), sk=(lame_mu(P["E_sk"], P["nu_sk"]), P["nu_sk"]))
P["mu_si"], P["mu_sk"] = MAT["si"][0], MAT["sk"][0]
def lam(body): mu, nu = MAT[body]; return 2 * mu * nu / (1 - 2 * nu)

# ---------------- geometry ----------------
def band(c): return (torch.remainder(c, p) < w)

def solid_lat(x, y, z):
    if not LAT: return torch.ones_like(x, dtype=torch.bool)
    zeta = H - z
    n = band(x).int() + band(y).int() + band(zeta).int()
    return n >= 2

def contact_mask(x, y):  # contact candidates on the top plane
    if not LAT: return torch.ones_like(x, dtype=torch.bool)
    return band(x) | band(y)

xs = torch.rand(2_000_000); ys = torch.rand(2_000_000); zs = torch.rand(2_000_000)
frac_lat = solid_lat(xs * p, ys * p, zs * H).float().mean().item()
frac_top = contact_mask(xs * p, ys * p).float().mean().item()
V_lat = frac_lat * p * p * H

# ---------------- networks ----------------
NH = 3
def feats(x, y, zn):
    a = 2 * math.pi / p; f = []
    for k in range(1, NH + 1):
        f += [torch.cos(k * a * x), torch.sin(k * a * x), torch.cos(k * a * y), torch.sin(k * a * y)]
    return torch.stack(f + [zn], -1)

class Net(nn.Module):
    def __init__(s, width=64, depth=4):
        super().__init__()
        L = [nn.Linear(4 * NH + 1, width), nn.Tanh()]
        for _ in range(depth - 1): L += [nn.Linear(width, width), nn.Tanh()]
        L += [nn.Linear(width, 3)]
        s.m = nn.Sequential(*L)
    def forward(s, X, zc, zh):
        return s.m(feats(X[:, 0], X[:, 1], (X[:, 2] - zc) / zh))

net_si, net_sk = Net(), Net()
US = 0.05
def u_si(X):
    raw = net_si(X, (H - tb) / 2, (H + tb) / 2) * US
    return raw * ((X[:, 2:3] + tb) / (H + tb))
def u_sk(X, dels):
    raw = net_sk(X, H + ts / 2, ts / 2) * US
    bl = (X[:, 2:3] - H) / ts
    return torch.cat([dels * bl + raw[:, 0:1] * (1 - bl), raw[:, 1:2] * (1 - bl), raw[:, 2:3]], 1)

def defgrad(ufun, X):
    X = X.clone().requires_grad_(True)
    u = ufun(X)
    g = [torch.autograd.grad(u[:, i].sum(), X, create_graph=True)[0] for i in range(3)]
    return u, torch.stack(g, 1) + torch.eye(3), X   # F_ij = delta + du_i/dX_j

def slog(J, J0=0.1):
    return torch.where(J > J0, torch.log(torch.clamp(J, min=J0)), math.log(J0) + (J - J0) / J0)

def W_nh(F, body):
    mu = MAT[body][0]; l = lam(body); J = torch.det(F); lJ = slog(J)
    return 0.5 * mu * ((F ** 2).sum((1, 2)) - 3) - mu * lJ + 0.5 * l * lJ ** 2, J

def cauchy(F, body):
    mu = MAT[body][0]; l = lam(body); J = torch.det(F); B = F @ F.transpose(1, 2); I = torch.eye(3)
    return (mu * (B - I) + (l * slog(J))[:, None, None] * I) / J[:, None, None]

def vonmises(s):
    d = s - torch.diagonal(s, dim1=1, dim2=2).sum(-1)[:, None, None] / 3 * torch.eye(3)
    return torch.sqrt(1.5 * (d ** 2).sum((1, 2)))

def piola_div(ufun, X, body):
    """strong-form equilibrium residual div P (for residual maps)."""
    u, F, X = defgrad(ufun, X)
    mu = MAT[body][0]; l = lam(body); Fi = torch.linalg.inv(F); FiT = Fi.transpose(1, 2); J = torch.det(F)
    Pk = mu * (F - FiT) + (l * slog(J))[:, None, None] * FiT
    res = 0
    comps = []
    for i in range(3):
        r = 0
        for j in range(3):
            r = r + torch.autograd.grad(Pk[:, i, j].sum(), X, retain_graph=True)[0][:, j]
        comps.append(r)
    return torch.stack(comps, 1)

# ---------------- sampling ----------------
def sample_si(n_lat, n_back):
    out = []; cnt = 0
    while cnt < n_lat:
        c = torch.rand(4 * n_lat, 3) * torch.tensor([p, p, H]); k = solid_lat(c[:, 0], c[:, 1], c[:, 2])
        c = c[k]; out.append(c); cnt += len(c)
    lat = torch.cat(out)[:n_lat]
    back = torch.rand(n_back, 3) * torch.tensor([p, p, tb]) + torch.tensor([0, 0, -tb])
    return lat, V_lat / n_lat, back, p * p * tb / n_back

def sample_sk(n_near, n_far, split=0.3):
    near = torch.rand(n_near, 3) * torch.tensor([p, p, split]) + torch.tensor([0, 0, H])
    far = torch.rand(n_far, 3) * torch.tensor([p, p, ts - split]) + torch.tensor([0, 0, H + split])
    return near, p * p * split / n_near, far, p * p * (ts - split) / n_far

def sample_contact(n):
    out = []; cnt = 0
    while cnt < n:
        c = torch.rand(3 * n, 2) * p; k = contact_mask(c[:, 0], c[:, 1]); c = c[k]; out.append(c); cnt += len(c)
    c = torch.cat(out)[:n]
    return c, frac_top * A_cell / n

# periodic bilinear lookup of a (G,G) grid defined at nodes (i*p/G)
def interp(grid, x, y):
    G = grid.shape[0]
    u = torch.remainder(x, p) / p * G - 0.5; v = torch.remainder(y, p) / p * G - 0.5   # grid values live at cell centres
    i0 = torch.floor(u).long(); j0 = torch.floor(v).long(); fu = u - i0; fv = v - j0
    i0 = i0 % G; j0 = j0 % G; i1 = (i0 + 1) % G; j1 = (j0 + 1) % G
    return (grid[i0, j0] * (1 - fu) * (1 - fv) + grid[i1, j0] * fu * (1 - fv)
            + grid[i0, j1] * (1 - fu) * fv + grid[i1, j1] * fu * fv)

# ---------------- energy ----------------
def energy(stage, dels, pts, mu_loc, s0fun=None, detach_p=True):
    lat, wl, back, wb, near, wn, far, wf, cxy, wc, top = pts
    E = 0.0; parts = {}
    for X, wt in ((lat, wl), (back, wb)):
        u, F, _ = defgrad(u_si, X); W, J = W_nh(F, "si"); e = wt * W.sum(); E = E + e
    parts["W_si"] = float(E)
    Esk = 0.0
    for X, wt in ((near, wn), (far, wf)):
        u, F, _ = defgrad(lambda x: u_sk(x, dels), X); W, J = W_nh(F, "sk"); Esk = Esk + wt * W.sum()
    parts["W_sk"] = float(Esk); E = E + Esk
    # pressure load on skin top (dead load)
    ut = u_sk(top, dels); Ep = PNOW[0] * A_cell * ut[:, 2].mean(); E = E + Ep
    # contact (penalty) + regularised Coulomb friction
    Xs = torch.cat([cxy, torch.full((len(cxy), 1), H)], 1)
    a = u_si(Xs); b = u_sk(Xs, dels)
    pen = a[:, 2] - b[:, 2]
    pn = P["k_n"] * torch.clamp(pen, min=0)
    Ec = wc * 0.5 * P["k_n"] * (torch.clamp(pen, min=0) ** 2).sum(); E = E + Ec
    Ef = torch.zeros(())
    if stage == "B":
        s = (b[:, :2] - a[:, :2]) - s0fun(Xs)
        pl = pn.detach() if detach_p else pn
        Ef = wc * (mu_loc * pl * torch.sqrt((s ** 2).sum(1) + P["eps"] ** 2)).sum(); E = E + Ef
    parts.update(Ep=float(Ep), Ec=float(Ec), Ef=float(Ef))
    return E, parts

PNOW = [P["P0"]]
E_NORM = P["P0"] * A_cell * 0.1

def make_pts(n_lat, n_back, n_near, n_far, n_c, n_top=256):
    lat, wl, back, wb = sample_si(n_lat, n_back); near, wn, far, wf = sample_sk(n_near, n_far)
    cxy, wc = sample_contact(n_c); top = torch.cat([torch.rand(n_top, 2) * p, torch.full((n_top, 1), H + ts)], 1)
    return (lat, wl, back, wb, near, wn, far, wf, cxy, wc, top)

def train(stage, dels, mu_loc_fun, s0fun, n_adam, n_lbfgs, tag, lr=2e-3):
    params = list(net_si.parameters()) + list(net_sk.parameters())
    opt = torch.optim.Adam(params, lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, n_adam, eta_min=lr * 0.05)
    hist = []; t0 = time.time()
    for it in range(n_adam):
        pts = make_pts(4000, 800, 1800, 1200, 2500)
        mu = mu_loc_fun(pts[8]) if stage == "B" else None
        E, parts = energy(stage, dels, pts, mu, s0fun)
        opt.zero_grad(); (E / E_NORM).backward(); opt.step(); sched.step()
        hist.append(float(E / E_NORM))
        if it % 200 == 0: print(f"[{tag}] adam {it} E/E0={hist[-1]:.5f} {parts} t={time.time()-t0:.0f}s", flush=True)
    if n_lbfgs <= 0:   # L-BFGS on a fixed point set over-fits the quadrature at 71 kPa (energy -> unphysical minima); Adam with resampled points only
        print(f"[{tag}] adam-only final E/E0={hist[-1]:.5f} t={time.time()-t0:.0f}s", flush=True); return hist
    pts = make_pts(9000, 1500, 3500, 2500, 5000)
    mu = mu_loc_fun(pts[8]) if stage == "B" else None
    lb = torch.optim.LBFGS(params, lr=1, max_iter=n_lbfgs, history_size=30, line_search_fn="strong_wolfe",
                           tolerance_grad=1e-12, tolerance_change=1e-14)
    def closure():
        lb.zero_grad(); E, _ = energy(stage, dels, pts, mu, s0fun); l = E / E_NORM; l.backward(); hist.append(float(l)); return l
    pre = {k: v.clone() for k, v in list(net_si.state_dict().items())}, {k: v.clone() for k, v in net_sk.state_dict().items()}
    e_pre = float(energy(stage, dels, pts, mu, s0fun)[0] / E_NORM)
    lb.step(closure)
    e_post = float(energy(stage, dels, pts, mu, s0fun)[0] / E_NORM)
    if not (e_post <= e_pre + 1e-9):   # L-BFGS made it worse / diverged: revert
        print(f"[{tag}] L-BFGS REVERTED (E/E0 {e_pre:.5f} -> {e_post:.5f})", flush=True)
        net_si.load_state_dict(pre[0]); net_sk.load_state_dict(pre[1]); hist.append(e_pre)
    print(f"[{tag}] lbfgs final E/E0={hist[-1]:.5f} t={time.time()-t0:.0f}s", flush=True)
    return hist

# ---------------- evaluation ----------------
G = 96
gx = (torch.arange(G).float() + 0.5) * p / G
GX, GY = torch.meshgrid(gx, gx, indexing="ij")

def eval_contact(dels, s0fun=None, mu_loc=None):
    X = torch.stack([GX.flatten(), GY.flatten(), torch.full((G * G,), H)], 1)
    msk = contact_mask(X[:, 0], X[:, 1]).float()
    with torch.no_grad():
        a = u_si(X); b = u_sk(X, dels)
    pn = (P["k_n"] * torch.clamp(a[:, 2] - b[:, 2], min=0) * msk)
    out = dict(p=pn.reshape(G, G), mask=msk.reshape(G, G),
               gap=(b[:, 2] - a[:, 2]).reshape(G, G))
    if s0fun is not None:
        s = (b[:, :2] - a[:, :2]) - s0fun(X)
        sn = torch.sqrt((s ** 2).sum(1) + P["eps"] ** 2)
        tau = mu_loc[:, None] * pn[:, None] * s / sn[:, None]
        out.update(tau=tau.reshape(G, G, 2), slip=s.reshape(G, G, 2),
                   sat=(torch.sqrt((tau ** 2).sum(1)) > 0.95 * mu_loc * pn).float().reshape(G, G) * (pn > 0).float().reshape(G, G))
    return out

def interface_metrics(c, tol):
    pm = c["p"]; cm = (pm > tol).float()
    Ntot = pm.sum() * A_cell / G ** 2
    r = dict(contact_fraction=float(cm.mean()), peak_pressure_kPa=float(pm.max() * 1e3),
             mean_contact_pressure_kPa=float(pm[cm > 0].mean() * 1e3) if cm.sum() > 0 else 0.0,
             p99_pressure_kPa=float(torch.quantile(pm[cm > 0], 0.99) * 1e3) if cm.sum() > 0 else 0.0,
             normal_load_N_per_cell=float(Ntot))
    if "tau" in c:
        Fx = c["tau"][..., 0].sum() * A_cell / G ** 2; Fy = c["tau"][..., 1].sum() * A_cell / G ** 2
        r.update(shear_force_x=float(Fx), shear_force_y=float(Fy), mu_eff=float(Fx / Ntot),
                 tau_peak_kPa=float(torch.sqrt((c["tau"] ** 2).sum(-1)).max() * 1e3),
                 slip_fraction_of_contact=float((c["sat"] * cm).sum() / max(cm.sum(), 1)))
    return r

def field_slices(dels, y0, nx=160, nz=200):
    """x-z slice at y=y0 across both bodies: displacement, von Mises, strain energy density, equilibrium residual."""
    xs_ = torch.linspace(0, p, nx); zs_ = torch.linspace(-tb, H + ts, nz)
    ZX, ZZ = torch.meshgrid(xs_, zs_, indexing="ij")
    X = torch.stack([ZX.flatten(), torch.full((nx * nz,), y0), ZZ.flatten()], 1)
    insi = (X[:, 2] <= H) & solid_lat(X[:, 0], X[:, 1], X[:, 2]) | (X[:, 2] < 0)
    insi = ((X[:, 2] < 0) | ((X[:, 2] <= H) & solid_lat(X[:, 0], X[:, 1], X[:, 2])))
    insk = X[:, 2] > H
    out = {k: torch.full((nx * nz,), float("nan")) for k in ("ux", "uy", "uz", "vm", "W", "res")}
    for sel, ufun, mu in ((insi, u_si, "si"), (insk, lambda x: u_sk(x, dels), "sk")):
        Xs = X[sel]
        u, F, _ = defgrad(ufun, Xs)
        Wd, _ = W_nh(F, mu); vm = vonmises(cauchy(F, mu))
        r = piola_div(ufun, Xs, mu)
        for k, v in (("ux", u[:, 0]), ("uy", u[:, 1]), ("uz", u[:, 2]), ("vm", vm), ("W", Wd), ("res", r.norm(dim=1))):
            out[k][sel] = v.detach()
    return {k: v.reshape(nx, nz).numpy() for k, v in out.items()}, xs_.numpy(), zs_.numpy()

# ---------------- moisture (2-D transient, periodic, PINN) ----------------
def moisture_stage(cmask, tag, n_adam, n_lbfgs):
    """cmask: (G,G) contact indicator (1 under skin contact).  Returns dict of results."""
    # smooth mask by a 3x3 periodic blur so coefficients are differentiable
    c = cmask.clone()
    for _ in range(2):
        c = (c + torch.roll(c, 1, 0) + torch.roll(c, -1, 0) + torch.roll(c, 1, 1) + torch.roll(c, -1, 1)) / 5
    Dg = P["D_c"] * c + P["D_o"] * (1 - c)
    Kg = P["k_evap_c"] * c + (P["k_evap_o"] + P["k_drain"]) * (1 - c)
    Kd = P["k_drain"] * (1 - c)
    T, s0 = P["T"], P["s0"]
    mnet = Net(64, 4)  # reuse class: inputs (x,y,zn=tau)
    mnet.m[0] = nn.Linear(4 * NH + 1, 64)
    mnet.m[-1] = nn.Linear(64, 1)
    def mfun(x, y, tau):
        return tau * s0 * T * mnet.m(feats(x, y, 2 * tau - 1))[:, 0]
    def resid(x, y, tau):
        x = x.clone().requires_grad_(True); y = y.clone().requires_grad_(True); tau = tau.clone().requires_grad_(True)
        m = mfun(x, y, tau); one = torch.ones_like(m)
        mt = torch.autograd.grad(m, tau, one, create_graph=True)[0] / T
        mx = torch.autograd.grad(m, x, one, create_graph=True)[0]; my = torch.autograd.grad(m, y, one, create_graph=True)[0]
        D = interp(Dg, x, y); K = interp(Kg, x, y)
        fx, fy = D * mx, D * my
        div = torch.autograd.grad(fx, x, torch.ones_like(fx), create_graph=True)[0] + torch.autograd.grad(fy, y, torch.ones_like(fy), create_graph=True)[0]
        return (mt - div - s0 + K * m) / s0
    params = list(mnet.parameters()); opt = torch.optim.Adam(params, lr=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, n_adam, eta_min=1e-4)
    hist = []
    for it in range(n_adam):
        x = torch.rand(4096) * p; y = torch.rand(4096) * p; tau = torch.rand(4096)
        l = (resid(x, y, tau) ** 2).mean(); opt.zero_grad(); l.backward(); opt.step(); sched.step(); hist.append(float(l))
        if it % 500 == 0: print(f"[{tag}] moist adam {it} loss={hist[-1]:.3e}", flush=True)
    xf = torch.rand(8192) * p; yf = torch.rand(8192) * p; tf = torch.rand(8192)
    lb = torch.optim.LBFGS(params, lr=1, max_iter=n_lbfgs, history_size=30, line_search_fn="strong_wolfe", tolerance_grad=1e-14, tolerance_change=1e-16)
    def closure():
        lb.zero_grad(); l = (resid(xf, yf, tf) ** 2).mean(); l.backward(); hist.append(float(l)); return l
    lb.step(closure)
    # evaluate
    def field(t):
        with torch.no_grad():
            return mfun(GX.flatten(), GY.flatten(), torch.full((G * G,), t / T)).reshape(G, G)
    times = np.linspace(0, T, 25)
    mean_t = np.array([float(field(t).mean()) for t in times])
    mT = field(T)
    # residual map at t=T
    r = resid(GX.flatten(), GY.flatten(), torch.full((G * G,), 1.0)).detach().reshape(G, G)
    # finite-volume reference (same smoothed coefficients)
    fd_mean, fd_T = fd_moisture(Dg.numpy(), Kg.numpy(), times)
    return dict(mT=mT.numpy(), mean_t=mean_t, times=times, fd_mean=fd_mean, fd_T=fd_T, res=r.numpy(), hist=np.array(hist),
                c_smooth=c.numpy(), drain_rate=float((Kd * torch.tensor(fd_T)).mean()), mfun_mean_T=float(mT.mean()))

def fd_moisture(Dg, Kg, times):
    import scipy.sparse as sp, scipy.sparse.linalg as spl
    n = Dg.shape[0]; h = p / n; N = n * n
    idx = np.arange(N).reshape(n, n)
    Lm = sp.lil_matrix((N, N)) if False else None
    rows = []; cols = []; vals = []
    for (di, dj) in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        nb = np.roll(np.roll(idx, -di, 0), -dj, 1)
        Dface = 2 * Dg * np.roll(np.roll(Dg, -di, 0), -dj, 1) / (Dg + np.roll(np.roll(Dg, -di, 0), -dj, 1))
        rows += [idx.ravel()]; cols += [nb.ravel()]; vals += [(Dface / h ** 2).ravel()]
        rows += [idx.ravel()]; cols += [idx.ravel()]; vals += [(-Dface / h ** 2).ravel()]
    L = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(N, N))
    A = (-L + sp.diags(Kg.ravel())).tocsc()
    dt = 2.0; M = (sp.identity(N) / dt + A).tocsc(); lu = spl.splu(M)
    m = np.zeros(N); t = 0.0; out = []; k = 0
    for tt in times:
        while t < tt - 1e-9:
            m = lu.solve(m / dt + P["s0"]); t += dt
        out.append(m.mean())
    return np.array(out), m.reshape(n, n)

def m_ref(t):  # smooth full-contact, no drainage (analytic)
    k = P["k_evap_c"]; return P["s0"] * (1 - math.exp(-k * t)) / k

# ---------------- shear ramp to gross slip ----------------
def skin_vm_stats(dels, n=20000, depth=0.3):
    """von Mises (Cauchy) stats in the skin layer within `depth` of the interface."""
    X = torch.cat([torch.rand(n, 2) * p, H + torch.rand(n, 1) * depth], 1)
    u, F, _ = defgrad(lambda x: u_sk(x, dels), X)
    vm = vonmises(cauchy(F, "sk")).detach()
    return dict(skin_vm_max_kPa=float(vm.max() * 1e3), skin_vm_p99_kPa=float(torch.quantile(vm, .99) * 1e3), skin_vm_mean_kPa=float(vm.mean() * 1e3))

def top_reaction(dels):
    Xt = torch.cat([torch.rand(2000, 2) * p, torch.full((2000, 1), H + ts)], 1)
    u_, F_, X_ = defgrad(lambda x: u_sk(x, dels), Xt)
    Fi = torch.linalg.inv(F_); l = lam("sk"); J = torch.det(F_); mu = MAT["sk"][0]
    Pk = mu * (F_ - Fi.transpose(1, 2)) + (l * slog(J))[:, None, None] * Fi.transpose(1, 2)
    return float(Pk[:, 0, 2].mean() * A_cell), float(Pk[:, 2, 2].mean() * A_cell)

def load_ratio(c): return float(c["p"].sum() * A_cell / G ** 2 / (P["P0"] * A_cell))

def shear_ramp(case, mufun, muG, snap, s0fun, tol, nB, lB, nPolish, lPolish):
    net_si.load_state_dict(snap[0]); net_sk.load_state_dict(snap[1])
    curve = []; hist = []; reached = False; t0 = time.time(); k = 0
    Xg = torch.stack([GX.flatten(), GY.flatten()], 1)
    while True:
        k += 1; d = k * P["d_step"]
        hist += train("B", d, mufun, s0fun, nB, lB, f"B_{case}_d{d:.2f}", lr=3e-4 if k > 1 else 5e-4)
        for retry in range(2):
            c = eval_contact(d, s0fun, muG.flatten())
            if load_ratio(c) > 0.93: break
            hist += train("B", d, mufun, s0fun, 1000, 0, f"B_{case}_d{d:.2f}_retry{retry}", lr=2e-4)
        m = interface_metrics(c, tol); m["d_skin_top_mm"] = d; m["load_ratio"] = load_ratio(c)
        m["mean_slip_um"] = float(torch.sqrt((c["slip"] ** 2).sum(-1))[c["p"] > tol].mean() * 1e3)
        curve.append(m); print(f"[{case}] d={d:.2f} mu_eff={m['mu_eff']:.4f} slipfrac={m['slip_fraction_of_contact']:.3f} load={m['load_ratio']:.3f} t={time.time()-t0:.0f}s", flush=True)
        if k >= 3 and m["slip_fraction_of_contact"] >= 0.9 and abs(m["mu_eff"] - curve[-2]["mu_eff"]) < 0.02 * m["mu_eff"]:
            reached = True; break
        if d + 1e-9 >= P["d_max"]: break
    # polish the final step with a longer optimisation and re-evaluate
    hist += train("B", d, mufun, s0fun, nPolish, lPolish, f"B_{case}_polish", lr=1e-4)
    c = eval_contact(d, s0fun, muG.flatten()); m = interface_metrics(c, tol); m["d_skin_top_mm"] = d; m["load_ratio"] = load_ratio(c)
    m["mean_slip_um"] = float(torch.sqrt((c["slip"] ** 2).sum(-1))[c["p"] > tol].mean() * 1e3)
    m["top_reaction_x"], m["top_reaction_z"] = top_reaction(d)
    m.update(skin_vm_stats(d))
    gross = m["slip_fraction_of_contact"] >= 0.9
    sl = {name: field_slices(d, y0) for name, y0 in (("ystrut", w / 2), ("ypocket", (w + p) / 2))}
    print(f"[{case}] FINAL d={d:.2f} mu_eff={m['mu_eff']:.4f} slipfrac={m['slip_fraction_of_contact']:.3f} gross_slip={gross} load={m['load_ratio']:.3f}", flush=True)
    return dict(final=m, curve=curve, hist=np.array(hist), gross_slip=bool(gross), p=c["p"].numpy(), tau=c["tau"].numpy(), slip=c["slip"].numpy(),
                sat=c["sat"].numpy(), mu=muG.numpy(), slices=sl, wall_s=time.time() - t0)

# ---------------- main ----------------
if __name__ == "__main__":
    import pickle
    if QUICK: nA, lA, nB, lB, nM, lM, nP, lP = 60, 20, 40, 15, 150, 20, 40, 15
    else: nA, lA, nB, lB, nM, lM, nP, lP = 4000, 0, 600, 0, 4000, 300, 1500, 0
    os.makedirs(OUT, exist_ok=True)
    R = dict(params=P, geometry=GEOM, solid_fraction_lattice_zone=frac_lat, top_contact_candidate_fraction=frac_top, quick=QUICK)
    T0 = time.time()
    # ---- stage A: normal pressure (loop L-BFGS until the interface carries the applied load)
    histA = []
    for frac, na, la in ((0.25, nA // 5, 0), (0.6, nA // 5, 0), (1.0, nA, 0)):   # load continuation: avoids lattice collapse / J<0 during the first iterations
        PNOW[0] = frac * P["P0"]; histA += train("A", 0.0, None, None, na, la, f"A_p{frac}")
    PNOW[0] = P["P0"]
    tol = 0.05 * P["P0"]
    for retry in range(3):
        cA = eval_contact(0.0)
        lr_ = load_ratio(cA); print("A load ratio", lr_, flush=True)
        if lr_ > 0.97 or QUICK: break
        histA += train("A", 0.0, None, None, 1500, 0, f"A_retry{retry}", lr=5e-4)
    cA = eval_contact(0.0); R["stageA"] = interface_metrics(cA, tol); R["stageA"]["load_ratio"] = load_ratio(cA)
    with torch.no_grad():
        _t = torch.cat([torch.rand(4000, 2) * p, torch.full((4000, 1), H + ts)], 1); R["stageA"]["skin_top_uz_mean_mm"] = float(u_sk(_t, 0.0)[:, 2].mean())
        _l = torch.cat([torch.rand(4000, 2) * p, torch.full((4000, 1), H)], 1); R["stageA"]["strut_top_uz_mean_mm"] = float(u_si(_l)[:, 2].mean())
    json.dump(R, open(f"{OUT}/results_{GEOM}_stageA.json", "w"), indent=1, default=float)
    if os.environ.get("STAGEA_ONLY"): sys.exit(0)
    R["stageA"].update(skin_vm_stats(0.0)); R["t_stageA_s"] = time.time() - T0
    import copy
    sA_si, sA_sk = copy.deepcopy(net_si), copy.deepcopy(net_sk)
    def s0fun(X, _si=sA_si, _sk=sA_sk):
        with torch.no_grad():
            a = _si(X, (H - tb) / 2, (H + tb) / 2) * US * ((X[:, 2:3] + tb) / (H + tb))
            raw = _sk(X, H + ts / 2, ts / 2) * US
            bl = (X[:, 2:3] - H) / ts
            b = torch.cat([raw[:, 0:1] * (1 - bl), raw[:, 1:2] * (1 - bl)], 1)
            return b - a[:, :2]
    slA = {name: field_slices(0.0, y0) for name, y0 in (("ystrut", w / 2), ("ypocket", (w + p) / 2))}
    # ---- moisture (transient, periodic); finite volume used for mu(c), PINN as cross-check
    cmask = ((cA["p"] > tol).float() * cA["mask"]) if LAT else torch.ones(G, G)
    if LAT:
        M = moisture_stage(cmask, "lat", nM, lM)
        sgrid = torch.clamp(torch.tensor(M["fd_T"]) / m_ref(P["T"]), 0, 1).float()
    else:
        M = None; sgrid = torch.ones(G, G)
    R["t_moisture_done_s"] = time.time() - T0
    mu0 = P["mu0"]
    branches = dict(dry=lambda cxy: torch.full((len(cxy),), mu0),
                    wet_fall=lambda cxy: mu0 * (1 - (1 - P["fall_ratio"]) * interp(sgrid, cxy[:, 0], cxy[:, 1])),
                    wet_rise=lambda cxy: mu0 * (1 + (P["rise_ratio"] - 1) * interp(sgrid, cxy[:, 0], cxy[:, 1])))
    snapshot = {k: v.clone() for k, v in net_si.state_dict().items()}, {k: v.clone() for k, v in net_sk.state_dict().items()}
    Xg = torch.stack([GX.flatten(), GY.flatten()], 1)
    B = {}
    for case, mufun in branches.items():
        muG = mufun(Xg).reshape(G, G)
        B[case] = shear_ramp(case, mufun, muG, snapshot, s0fun, tol, nB, lB, nP, lP)
        R.setdefault("stageB", {})[case] = B[case]["final"]; R.setdefault("curves", {})[case] = B[case]["curve"]
        R.setdefault("gross_slip", {})[case] = B[case]["gross_slip"]
        R["wall_time_s"] = time.time() - T0
        json.dump(R, open(f"{OUT}/results_{GEOM}.json", "w"), indent=1, default=float)   # checkpoint
    if LAT:
        mean_wet = M["fd_T"].mean()
        R["moisture"] = dict(m_ref_smooth=m_ref(P["T"]), mean_m_T_pinn=M["mfun_mean_T"], mean_m_T_fd=float(mean_wet),
                             peak_m_T=float(M["mT"].max()), mean_m_under_contact=float((torch.tensor(M["mT"]) * cmask).sum() / cmask.sum()),
                             accumulation_rel_smooth=float(mean_wet / m_ref(P["T"])), accumulation_rel_smooth_pinn=M["mfun_mean_T"] / m_ref(P["T"]),
                             drain_rate_au_per_s=M["drain_rate"], drain_fraction_of_source=M["drain_rate"] / P["s0"],
                             pinn_vs_fd_rel_L2=float(np.linalg.norm(M["mT"] - M["fd_T"]) / np.linalg.norm(M["fd_T"])),
                             mean_s_for_mu=float(sgrid.mean()))
    else:
        R["moisture"] = dict(m_ref_smooth=m_ref(P["T"]), accumulation_rel_smooth=1.0, drain_fraction_of_source=P["k_evap_c"] * m_ref(P["T"]) / P["s0"], mean_s_for_mu=1.0)
    R["wall_time_s"] = time.time() - T0
    json.dump(R, open(f"{OUT}/results_{GEOM}.json", "w"), indent=1, default=float)
    pickle.dump(dict(R=R, histA=np.array(histA), cA={k: v.numpy() for k, v in cA.items()}, slA=slA, B=B, M=M, cmask=cmask.numpy(), tol=tol, sgrid=sgrid.numpy()),
                open(f"{OUT}/raw_{GEOM}.pkl", "wb"))
    torch.save(dict(si=net_si.state_dict(), sk=net_sk.state_dict()), f"{OUT}/weights_{GEOM}_lastcase.pt")
    print("WALL", R["wall_time_s"])
