"""v2/new_ideas: 3-D deep-energy PINN of a periodic patch of
   smooth  : flat silicone control
   hex     : tree-frog-inspired hexagonal silicone pillars separated by open channels
   hyb     : same pillars, channels filled flush with a soft absorbent (lizard-wicking + Gefen absorbent)
against a skin slab, on the common baseline setup (pinn_baseline materials, mu=0.6, mean contact pressure 71 kPa),
shear run to GROSS SLIP, mu(c) as bounding branches (dry / falling / rising), 2-D transient moisture (FD + PINN).
Units mm, MPa, s. Both bodies (and the absorbent) compressible Neo-Hookean.  Derived from v2/lattice/code/lattice_pinn_v2.py.
Usage: python hex_pinn.py <smooth|hex|hyb> <outdir> [quick]    env NT = torch threads
"""
import sys, math, json, time, os, pickle, copy
import numpy as np, torch, torch.nn as nn
torch.manual_seed(0); np.random.seed(0)
torch.set_num_threads(int(os.environ.get("NT", 2)))
GEOM = sys.argv[1]; OUT = sys.argv[2]; QUICK = len(sys.argv) > 3
assert GEOM in ("smooth", "hex", "hyb")
SQ3 = math.sqrt(3)

P = dict(pitch=0.6, R_in=0.25, h_pillar=0.3, backing=0.8, skin_t=1.0,
         E_si=1.0, nu_si=0.47, E_sk=0.15, nu_sk=0.45, E_ab=0.05, nu_ab=0.30,   # E_ab ASSUMED
         P0=0.071, d_step=0.3, d_max=3.6, mu0=0.6,
         fall_ratio=0.57, rise_ratio=1.75,                                       # silicone mu(c): mu0*(1-0.43 s) | mu0*(1+0.75 s)
         ab_dry_ratio=1.41 / 2.59, ab_wet_ratio=0.47 / 1.41, ab_sat_frac=0.05,   # Gefen 2026 kinetic COF: Hydrofiber/silicone dry; 5%-saturated/dry
         k_n=100.0, eps=0.003,
         T=600.0, s0=1e-3, D_o=5e-4, D_c=5e-5, k_drain=4e-3, k_evap_o=1e-3, k_evap_c=2e-4,   # moisture: inherited from lattice v2 (all ASSUMED)
         D_ab=2e-3, k_abs=1e-2)                                                  # absorbent channel: wicking diffusivity, uptake rate (ASSUMED)
a = P["pitch"]; R = P["R_in"]; H = P["h_pillar"]; tb = P["backing"]; ts = P["skin_t"]
Lx, Ly = a, SQ3 * a; A_cell = Lx * Ly
CEN = [(0.0, 0.0), (a / 2, SQ3 * a / 2)]
NRM = [(math.cos(math.radians(t)), math.sin(math.radians(t))) for t in (0, 60, 120)]
A_hex = 2 * SQ3 * R ** 2
frac_pillar = 2 * A_hex / A_cell
def lame_mu(E, nu): return E / (2 * (1 + nu))
MAT = {0: (lame_mu(P["E_si"], P["nu_si"]), P["nu_si"]), 1: (lame_mu(P["E_ab"], P["nu_ab"]), P["nu_ab"]), 2: (lame_mu(P["E_sk"], P["nu_sk"]), P["nu_sk"])}
def lam_of(mu, nu): return 2 * mu * nu / (1 - 2 * nu)

# ---------------- geometry ----------------
def wrap(d, L): return d - L * torch.round(d / L)
def inhex(x, y):
    m = torch.zeros_like(x, dtype=torch.bool)
    for cx, cy in CEN:
        dx, dy = wrap(x - cx, Lx), wrap(y - cy, Ly)
        q = torch.stack([(dx * n[0] + dy * n[1]).abs() for n in NRM]).max(0).values
        m = m | (q <= R)
    return m

def mat_id(x, y, z):
    """silicone-body material id: 0 silicone, 1 absorbent, -1 void (channel in 'hex')."""
    out = torch.zeros_like(x, dtype=torch.long)
    if GEOM == "smooth": return out
    zone = (z >= 0) & (z <= H); ph = inhex(x, y)
    ch = -1 if GEOM == "hex" else 1
    return torch.where(zone & ~ph, torch.full_like(out, ch), out)

def contact_mask(x, y):
    return inhex(x, y) if GEOM == "hex" else torch.ones_like(x, dtype=torch.bool)
frac_top = frac_pillar if GEOM == "hex" else 1.0
V_zone_solid = (frac_pillar if GEOM == "hex" else 1.0) * A_cell * H

# ---------------- networks ----------------
NH = 4
def feats(x, y, zn):
    f = []
    for k in range(1, NH + 1):
        f += [torch.cos(k * 2 * math.pi * x / Lx), torch.sin(k * 2 * math.pi * x / Lx),
              torch.cos(k * 2 * math.pi * y / Ly), torch.sin(k * 2 * math.pi * y / Ly)]
    return torch.stack(f + [zn], -1)

class Net(nn.Module):
    def __init__(s, width=64, depth=4, nout=3):
        super().__init__()
        L = [nn.Linear(4 * NH + 1, width), nn.Tanh()]
        for _ in range(depth - 1): L += [nn.Linear(width, width), nn.Tanh()]
        L += [nn.Linear(width, nout)]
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
    return u, torch.stack(g, 1) + torch.eye(3), X

def mu_lam(mid):
    mu = torch.tensor([MAT[int(k)][0] for k in range(3)])[mid]
    nu = torch.tensor([MAT[int(k)][1] for k in range(3)])[mid]
    return mu, lam_of(mu, nu)

def W_nh(F, mu, lam):
    J = torch.det(F); lJ = torch.log(torch.clamp(J, min=0.05))
    return 0.5 * mu * ((F ** 2).sum((1, 2)) - 3) - mu * lJ + 0.5 * lam * lJ ** 2, J

def cauchy(F, mu, lam):
    J = torch.det(F); B = F @ F.transpose(1, 2); I = torch.eye(3)
    return (mu[:, None, None] * (B - I) + (lam * torch.log(torch.clamp(J, min=0.05)))[:, None, None] * I) / J[:, None, None]

def vonmises(s):
    d = s - torch.diagonal(s, dim1=1, dim2=2).sum(-1)[:, None, None] / 3 * torch.eye(3)
    return torch.sqrt(1.5 * (d ** 2).sum((1, 2)))

def piola_div(ufun, X, mu, lam):
    u, F, X = defgrad(ufun, X)
    Fi = torch.linalg.inv(F); FiT = Fi.transpose(1, 2); J = torch.det(F)
    Pk = mu[:, None, None] * (F - FiT) + (lam * torch.log(torch.clamp(J, min=0.05)))[:, None, None] * FiT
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
        c = torch.rand(3 * n_lat, 3) * torch.tensor([Lx, Ly, H]); k = mat_id(c[:, 0], c[:, 1], c[:, 2]) >= 0
        c = c[k]; out.append(c); cnt += len(c)
    lat = torch.cat(out)[:n_lat]
    back = torch.rand(n_back, 3) * torch.tensor([Lx, Ly, tb]) + torch.tensor([0, 0, -tb])
    return lat, V_zone_solid / n_lat, back, A_cell * tb / n_back

def sample_sk(n_near, n_far, split=0.3):
    near = torch.rand(n_near, 3) * torch.tensor([Lx, Ly, split]) + torch.tensor([0, 0, H])
    far = torch.rand(n_far, 3) * torch.tensor([Lx, Ly, ts - split]) + torch.tensor([0, 0, H + split])
    return near, A_cell * split / n_near, far, A_cell * (ts - split) / n_far

def sample_contact(n):
    out = []; cnt = 0
    while cnt < n:
        c = torch.rand(3 * n, 2) * torch.tensor([Lx, Ly]); k = contact_mask(c[:, 0], c[:, 1]); c = c[k]; out.append(c); cnt += len(c)
    return torch.cat(out)[:n], frac_top * A_cell / n

def interp(grid, x, y):
    gx_, gy_ = grid.shape
    u = torch.remainder(x, Lx) / Lx * gx_ - 0.5; v = torch.remainder(y, Ly) / Ly * gy_ - 0.5
    i0 = torch.floor(u).long(); j0 = torch.floor(v).long(); fu = u - i0; fv = v - j0
    i0 = i0 % gx_; j0 = j0 % gy_; i1 = (i0 + 1) % gx_; j1 = (j0 + 1) % gy_
    return (grid[i0, j0] * (1 - fu) * (1 - fv) + grid[i1, j0] * fu * (1 - fv) + grid[i0, j1] * (1 - fu) * fv + grid[i1, j1] * fu * fv)

# ---------------- energy ----------------
def energy(stage, dels, pts, mu_loc, s0fun=None):
    lat, wl, lmid, back, wb, near, wn, far, wf, cxy, wc, top = pts
    parts = {}
    mu_l, la_l = mu_lam(lmid); u, F, _ = defgrad(u_si, lat); W, _ = W_nh(F, mu_l, la_l); E = wl * W.sum()
    mu_b, la_b = mu_lam(torch.zeros(len(back), dtype=torch.long)); u, F, _ = defgrad(u_si, back); W, _ = W_nh(F, mu_b, la_b); E = E + wb * W.sum()
    parts["W_si"] = float(E)
    Esk = 0.0
    for X, wt in ((near, wn), (far, wf)):
        m_, l_ = mu_lam(torch.full((len(X),), 2, dtype=torch.long))
        u, F, _ = defgrad(lambda x: u_sk(x, dels), X); W, _ = W_nh(F, m_, l_); Esk = Esk + wt * W.sum()
    parts["W_sk"] = float(Esk); E = E + Esk
    ut = u_sk(top, dels); Ep = P["P0"] * A_cell * ut[:, 2].mean(); E = E + Ep
    Xs = torch.cat([cxy, torch.full((len(cxy), 1), H)], 1)
    a_ = u_si(Xs); b_ = u_sk(Xs, dels)
    pen = a_[:, 2] - b_[:, 2]
    pn = P["k_n"] * torch.clamp(pen, min=0)
    Ec = wc * 0.5 * P["k_n"] * (torch.clamp(pen, min=0) ** 2).sum(); E = E + Ec
    Ef = torch.zeros(())
    if stage == "B":
        s = (b_[:, :2] - a_[:, :2]) - s0fun(Xs)
        Ef = wc * (mu_loc * pn.detach() * torch.sqrt((s ** 2).sum(1) + P["eps"] ** 2)).sum(); E = E + Ef
    parts.update(Ep=float(Ep), Ec=float(Ec), Ef=float(Ef))
    return E, parts

E_NORM = P["P0"] * A_cell * 0.1

def make_pts(n_lat, n_back, n_near, n_far, n_c, n_top=256):
    lat, wl, back, wb = sample_si(n_lat, n_back); near, wn, far, wf = sample_sk(n_near, n_far)
    cxy, wc = sample_contact(n_c); top = torch.cat([torch.rand(n_top, 2) * torch.tensor([Lx, Ly]), torch.full((n_top, 1), H + ts)], 1)
    lmid = mat_id(lat[:, 0], lat[:, 1], lat[:, 2])
    return (lat, wl, lmid, back, wb, near, wn, far, wf, cxy, wc, top)

def train(stage, dels, mu_fun, s0fun, n_adam, n_lbfgs, tag, lr=2e-3, sizes=((4000, 800, 1800, 1200, 2500), (9000, 1500, 3500, 2500, 5000))):
    params = list(net_si.parameters()) + list(net_sk.parameters())
    opt = torch.optim.Adam(params, lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, max(n_adam, 1), eta_min=lr * 0.05)
    hist = []; t0 = time.time()
    for it in range(n_adam):
        pts = make_pts(*sizes[0])
        mu = mu_fun(pts[9]) if stage == "B" else None
        E, parts = energy(stage, dels, pts, mu, s0fun)
        opt.zero_grad(); (E / E_NORM).backward(); opt.step(); sched.step()
        hist.append(float(E / E_NORM))
        if it % 200 == 0: print(f"[{tag}] adam {it} E/E0={hist[-1]:.5f} {parts} t={time.time()-t0:.0f}s", flush=True)
    if n_lbfgs <= 0:
        print(f"[{tag}] adam-only final E/E0={hist[-1]:.5f} t={time.time()-t0:.0f}s", flush=True); return hist
    pts = make_pts(*sizes[1])
    mu = mu_fun(pts[9]) if stage == "B" else None
    lb = torch.optim.LBFGS(params, lr=1, max_iter=n_lbfgs, history_size=30, line_search_fn="strong_wolfe", tolerance_grad=1e-12, tolerance_change=1e-14)
    def closure():
        lb.zero_grad(); E, _ = energy(stage, dels, pts, mu, s0fun); l = E / E_NORM; l.backward(); hist.append(float(l)); return l
    lb.step(closure)
    print(f"[{tag}] lbfgs final E/E0={hist[-1]:.5f} t={time.time()-t0:.0f}s", flush=True)
    return hist

# ---------------- evaluation ----------------
GXN, GYN = (24, 42) if QUICK else (64, 112)
gx = (torch.arange(GXN).float() + 0.5) * Lx / GXN; gy = (torch.arange(GYN).float() + 0.5) * Ly / GYN
GX, GY = torch.meshgrid(gx, gy, indexing="ij")
dA_g = A_cell / (GXN * GYN)

def eval_contact(dels, s0fun=None, mu_loc=None):
    X = torch.stack([GX.flatten(), GY.flatten(), torch.full((GXN * GYN,), H)], 1)
    msk = contact_mask(X[:, 0], X[:, 1]).float()
    with torch.no_grad():
        a_ = u_si(X); b_ = u_sk(X, dels)
    pn = P["k_n"] * torch.clamp(a_[:, 2] - b_[:, 2], min=0) * msk
    out = dict(p=pn.reshape(GXN, GYN), mask=msk.reshape(GXN, GYN), gap=(b_[:, 2] - a_[:, 2]).reshape(GXN, GYN),
               uz_skin=b_[:, 2].reshape(GXN, GYN))
    if s0fun is not None:
        s = (b_[:, :2] - a_[:, :2]) - s0fun(X)
        sn = torch.sqrt((s ** 2).sum(1) + P["eps"] ** 2)
        tau = mu_loc[:, None] * pn[:, None] * s / sn[:, None]
        out.update(tau=tau.reshape(GXN, GYN, 2), slip=s.reshape(GXN, GYN, 2),
                   sat=(torch.sqrt((tau ** 2).sum(1)) > 0.95 * mu_loc * pn).float().reshape(GXN, GYN) * (pn > 0.05 * P["P0"]).float().reshape(GXN, GYN))
    return out

def interface_metrics(c, tol):
    pm = c["p"]; cm = (pm > tol).float()
    Ntot = pm.sum() * dA_g
    r = dict(contact_fraction=float(cm.mean()), peak_pressure_kPa=float(pm.max() * 1e3),
             mean_contact_pressure_kPa=float(pm[cm > 0].mean() * 1e3) if cm.sum() > 0 else 0.0,
             p99_pressure_kPa=float(torch.quantile(pm[cm > 0], 0.99) * 1e3) if cm.sum() > 0 else 0.0,
             normal_load_N_per_cell=float(Ntot))
    if "tau" in c:
        Fx = c["tau"][..., 0].sum() * dA_g; Fy = c["tau"][..., 1].sum() * dA_g
        r.update(shear_force_x=float(Fx), shear_force_y=float(Fy), mu_eff=float(Fx / Ntot),
                 tau_peak_kPa=float(torch.sqrt((c["tau"] ** 2).sum(-1)).max() * 1e3),
                 slip_fraction_of_contact=float(c["sat"].sum() / max(cm.sum(), 1)))
    return r

def channel_sag_um(c):
    """hex only: max skin sag into the channel (um) = -uz of skin lower surface over non-contact grid points; clearance = h_pillar - sag."""
    if GEOM != "hex": return None
    ch = (c["mask"] < 0.5)
    sag = float((-c["uz_skin"][ch]).max()) if ch.any() else 0.0
    return dict(max_sag_um=sag * 1e3, mean_sag_um=float((-c["uz_skin"][ch]).mean() * 1e3), channel_depth_um=H * 1e3, min_clearance_um=(H - sag) * 1e3)

def field_slices(dels, y0, nx=120, nz=170):
    xs_ = torch.linspace(0, Lx, nx); zs_ = torch.linspace(-tb, H + ts, nz)
    ZX, ZZ = torch.meshgrid(xs_, zs_, indexing="ij")
    X = torch.stack([ZX.flatten(), torch.full((nx * nz,), y0), ZZ.flatten()], 1)
    mid = torch.where(X[:, 2] > H, torch.full((nx * nz,), 2, dtype=torch.long), mat_id(X[:, 0], X[:, 1], X[:, 2]))
    out = {k: torch.full((nx * nz,), float("nan")) for k in ("ux", "uy", "uz", "vm", "W", "res")}
    for code in (0, 1, 2):
        sel = mid == code
        if sel.sum() == 0: continue
        Xs = X[sel]; mu_, la_ = mu_lam(torch.full((len(Xs),), code, dtype=torch.long))
        ufun = (lambda x: u_sk(x, dels)) if code == 2 else u_si
        u, F, _ = defgrad(ufun, Xs); Wd, _ = W_nh(F, mu_, la_); vm = vonmises(cauchy(F, mu_, la_)); r = piola_div(ufun, Xs, mu_, la_)
        for k, v in (("ux", u[:, 0]), ("uy", u[:, 1]), ("uz", u[:, 2]), ("vm", vm), ("W", Wd), ("res", r.norm(dim=1))):
            out[k][sel] = v.detach()
    out["mat"] = mid.float()
    return {k: v.reshape(nx, nz).numpy() for k, v in out.items()}, xs_.numpy(), zs_.numpy()

# ---------------- moisture ----------------
def moisture_fields():
    c = (inhex(GX.flatten(), GY.flatten()).float().reshape(GXN, GYN) if GEOM != "smooth" else torch.ones(GXN, GYN))
    cs = c.clone()
    for _ in range(2): cs = (cs + torch.roll(cs, 1, 0) + torch.roll(cs, -1, 0) + torch.roll(cs, 1, 1) + torch.roll(cs, -1, 1)) / 5
    if GEOM == "hyb": Dch, Kch = P["D_ab"], P["k_evap_o"] + P["k_abs"]
    else: Dch, Kch = P["D_o"], P["k_evap_o"] + P["k_drain"]
    Dg = P["D_c"] * cs + Dch * (1 - cs); Kg = P["k_evap_c"] * cs + Kch * (1 - cs)
    Kd = (Kch - P["k_evap_o"]) * (1 - cs)      # drain / uptake part of the sink (excludes evaporation)
    return c, cs, Dg, Kg, Kd

def fd_moisture(Dg, Kg, times):
    import scipy.sparse as sp, scipy.sparse.linalg as spl
    nx, ny = Dg.shape; hx, hy = Lx / nx, Ly / ny; N = nx * ny
    idx = np.arange(N).reshape(nx, ny); rows = []; cols = []; vals = []
    for (di, dj, h) in ((1, 0, hx), (-1, 0, hx), (0, 1, hy), (0, -1, hy)):
        nb = np.roll(np.roll(idx, -di, 0), -dj, 1); Dn = np.roll(np.roll(Dg, -di, 0), -dj, 1)
        Df = 2 * Dg * Dn / (Dg + Dn)
        rows += [idx.ravel(), idx.ravel()]; cols += [nb.ravel(), idx.ravel()]; vals += [(Df / h ** 2).ravel(), (-Df / h ** 2).ravel()]
    L = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(N, N))
    A = (-L + sp.diags(Kg.ravel())).tocsc(); dt = 2.0; lu = spl.splu((sp.identity(N) / dt + A).tocsc())
    m = np.zeros(N); t = 0.0; out = []
    for tt in times:
        while t < tt - 1e-9:
            m = lu.solve(m / dt + P["s0"]); t += dt
        out.append(m.mean())
    return np.array(out), m.reshape(nx, ny)

def moisture_stage(n_adam, n_lbfgs, tag):
    c, cs, Dg, Kg, Kd = moisture_fields(); T, s0 = P["T"], P["s0"]
    mnet = Net(64, 4, 1)
    def mfun(x, y, tau): return tau * s0 * T * mnet.m(feats(x, y, 2 * tau - 1))[:, 0]
    def resid(x, y, tau):
        x = x.clone().requires_grad_(True); y = y.clone().requires_grad_(True); tau = tau.clone().requires_grad_(True)
        m = mfun(x, y, tau); one = torch.ones_like(m)
        mt = torch.autograd.grad(m, tau, one, create_graph=True)[0] / T
        mx = torch.autograd.grad(m, x, one, create_graph=True)[0]; my = torch.autograd.grad(m, y, one, create_graph=True)[0]
        D = interp(Dg, x, y); K = interp(Kg, x, y); fx, fy = D * mx, D * my
        div = torch.autograd.grad(fx, x, torch.ones_like(fx), create_graph=True)[0] + torch.autograd.grad(fy, y, torch.ones_like(fy), create_graph=True)[0]
        return (mt - div - s0 + K * m) / s0
    params = list(mnet.parameters()); opt = torch.optim.Adam(params, lr=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, max(n_adam, 1), eta_min=1e-4); hist = []
    for it in range(n_adam):
        x = torch.rand(4096) * Lx; y = torch.rand(4096) * Ly; tau = torch.rand(4096)
        l = (resid(x, y, tau) ** 2).mean(); opt.zero_grad(); l.backward(); opt.step(); sched.step(); hist.append(float(l))
        if it % 500 == 0: print(f"[{tag}] moist adam {it} loss={hist[-1]:.3e}", flush=True)
    xf = torch.rand(8192) * Lx; yf = torch.rand(8192) * Ly; tf = torch.rand(8192)
    if n_lbfgs > 0:
        lb = torch.optim.LBFGS(params, lr=1, max_iter=n_lbfgs, history_size=30, line_search_fn="strong_wolfe", tolerance_grad=1e-14, tolerance_change=1e-16)
        def closure():
            lb.zero_grad(); l = (resid(xf, yf, tf) ** 2).mean(); l.backward(); hist.append(float(l)); return l
        lb.step(closure)
    def field(t):
        with torch.no_grad(): return mfun(GX.flatten(), GY.flatten(), torch.full((GXN * GYN,), t / T)).reshape(GXN, GYN)
    times = np.linspace(0, T, 25)
    mean_t = np.array([float(field(t).mean()) for t in times]); mT = field(T)
    r = resid(GX.flatten(), GY.flatten(), torch.full((GXN * GYN,), 1.0)).detach().reshape(GXN, GYN)
    fd_mean, fd_T = fd_moisture(Dg.numpy(), Kg.numpy(), times)
    return dict(mT=mT.numpy(), mean_t=mean_t, times=times, fd_mean=fd_mean, fd_T=fd_T, res=r.numpy(), hist=np.array(hist), c=c.numpy(), c_smooth=cs.numpy(),
                drain_rate=float((Kd * torch.tensor(fd_T)).mean()), mfun_mean_T=float(mT.mean()))

def m_ref(t):
    k = P["k_evap_c"]; return P["s0"] * (1 - math.exp(-k * t)) / k

# ---------------- stats ----------------
def skin_vm_stats(dels, n=20000, depth=0.3):
    X = torch.cat([torch.rand(n, 2) * torch.tensor([Lx, Ly]), H + torch.rand(n, 1) * depth], 1)
    m_, l_ = mu_lam(torch.full((n,), 2, dtype=torch.long))
    u, F, _ = defgrad(lambda x: u_sk(x, dels), X); vm = vonmises(cauchy(F, m_, l_)).detach()
    return dict(skin_vm_max_kPa=float(vm.max() * 1e3), skin_vm_p99_kPa=float(torch.quantile(vm, .99) * 1e3), skin_vm_mean_kPa=float(vm.mean() * 1e3))

def top_reaction(dels):
    Xt = torch.cat([torch.rand(2000, 2) * torch.tensor([Lx, Ly]), torch.full((2000, 1), H + ts)], 1)
    m_, l_ = mu_lam(torch.full((2000,), 2, dtype=torch.long))
    u_, F_, X_ = defgrad(lambda x: u_sk(x, dels), Xt)
    Fi = torch.linalg.inv(F_); J = torch.det(F_)
    Pk = m_[:, None, None] * (F_ - Fi.transpose(1, 2)) + (l_ * torch.log(torch.clamp(J, min=0.05)))[:, None, None] * Fi.transpose(1, 2)
    return float(Pk[:, 0, 2].mean() * A_cell), float(Pk[:, 2, 2].mean() * A_cell)

def load_ratio(c): return float(c["p"].sum() * dA_g / (P["P0"] * A_cell))

def shear_ramp(case, mufun, muG, snap, s0fun, tol, nB, lB, nPolish, lPolish):
    net_si.load_state_dict(snap[0]); net_sk.load_state_dict(snap[1])
    curve = []; hist = []; t0 = time.time(); k = 0
    while True:
        k += 1; d = k * P["d_step"]
        hist += train("B", d, mufun, s0fun, nB, lB, f"B_{case}_d{d:.2f}", lr=3e-4 if k > 1 else 5e-4)
        for retry in range(2):
            c = eval_contact(d, s0fun, muG.flatten())
            if load_ratio(c) > 0.93: break
            hist += train("B", d, mufun, s0fun, nB, lB, f"B_{case}_d{d:.2f}_retry{retry}", lr=2e-4)
        m = interface_metrics(c, tol); m["d_skin_top_mm"] = d; m["load_ratio"] = load_ratio(c)
        m["mean_slip_um"] = float(torch.sqrt((c["slip"] ** 2).sum(-1))[c["p"] > tol].mean() * 1e3)
        curve.append(m); print(f"[{case}] d={d:.2f} mu_eff={m['mu_eff']:.4f} slipfrac={m['slip_fraction_of_contact']:.3f} load={m['load_ratio']:.3f} t={time.time()-t0:.0f}s", flush=True)
        if k >= 3 and m["slip_fraction_of_contact"] >= 0.9 and abs(m["mu_eff"] - curve[-2]["mu_eff"]) < 0.02 * m["mu_eff"]: break
        if d + 1e-9 >= P["d_max"]: break
    hist += train("B", d, mufun, s0fun, nPolish, lPolish, f"B_{case}_polish", lr=1e-4)
    c = eval_contact(d, s0fun, muG.flatten()); m = interface_metrics(c, tol); m["d_skin_top_mm"] = d; m["load_ratio"] = load_ratio(c)
    m["mean_slip_um"] = float(torch.sqrt((c["slip"] ** 2).sum(-1))[c["p"] > tol].mean() * 1e3)
    m["top_reaction_x"], m["top_reaction_z"] = top_reaction(d); m.update(skin_vm_stats(d))
    gross = m["slip_fraction_of_contact"] >= 0.9
    sl = {nm: field_slices(d, y0) for nm, y0 in (("ycentre", 0.0), ("yoffset", Ly / 4))}
    print(f"[{case}] FINAL d={d:.2f} mu_eff={m['mu_eff']:.4f} slipfrac={m['slip_fraction_of_contact']:.3f} gross_slip={gross} load={m['load_ratio']:.3f}", flush=True)
    return dict(final=m, curve=curve, hist=np.array(hist), gross_slip=bool(gross), p=c["p"].numpy(), tau=c["tau"].numpy(), slip=c["slip"].numpy(),
                sat=c["sat"].numpy(), mu=muG.numpy(), slices=sl, wall_s=time.time() - t0)

# ---------------- main ----------------
if __name__ == "__main__":
    if QUICK: nA, lA, nB, lB, nM, lM, nP, lP = 40, 15, 30, 10, 100, 15, 30, 10
    else: nA, lA, nB, lB, nM, lM, nP, lP = 4000, 0, 800, 0, 5000, 0, 1500, 0   # Adam only: L-BFGS on fixed points overfits
    os.makedirs(OUT, exist_ok=True)
    R_ = dict(params=P, geometry=GEOM, cell_mm=[Lx, Ly], pillar_area_fraction=frac_pillar, top_contact_candidate_fraction=frac_top, quick=QUICK, threads=torch.get_num_threads())
    T0 = time.time()
    histA = train("A", 0.0, None, None, nA, lA, "A")
    tol = 0.05 * P["P0"]
    for retry in range(3):
        cA = eval_contact(0.0); lr_ = load_ratio(cA); print("A load ratio", lr_, flush=True)
        if lr_ > 0.97 or QUICK: break
        histA += train("A", 0.0, None, None, 800, 0, f"A_retry{retry}", lr=3e-4)
    cA = eval_contact(0.0); R_["stageA"] = interface_metrics(cA, tol); R_["stageA"]["load_ratio"] = load_ratio(cA)
    R_["stageA"].update(skin_vm_stats(0.0)); R_["t_stageA_s"] = time.time() - T0
    sag = channel_sag_um(cA)
    if sag: R_["stageA"]["channel"] = sag
    sA_si, sA_sk = copy.deepcopy(net_si), copy.deepcopy(net_sk)
    def s0fun(X, _si=sA_si, _sk=sA_sk):
        with torch.no_grad():
            a_ = _si(X, (H - tb) / 2, (H + tb) / 2) * US * ((X[:, 2:3] + tb) / (H + tb))
            raw = _sk(X, H + ts / 2, ts / 2) * US; bl = (X[:, 2:3] - H) / ts
            b_ = torch.cat([raw[:, 0:1] * (1 - bl), raw[:, 1:2] * (1 - bl)], 1)
            return b_ - a_[:, :2]
    slA = {nm: field_slices(0.0, y0) for nm, y0 in (("ycentre", 0.0), ("yoffset", Ly / 4))}
    # moisture first (mu(c) needs it)
    M = moisture_stage(nM, lM, GEOM)
    mref = m_ref(P["T"])
    sgrid = torch.clamp(torch.tensor(M["fd_T"]) / mref, 0, 1).float() if GEOM != "smooth" else torch.ones(GXN, GYN)
    sab = torch.clamp(torch.tensor(M["fd_T"]) / (P["ab_sat_frac"] * mref), 0, 1).float()
    R_["t_moisture_done_s"] = time.time() - T0
    mu0 = P["mu0"]; muab0 = mu0 * P["ab_dry_ratio"]
    def is_ab(cxy): return (~inhex(cxy[:, 0], cxy[:, 1])) if GEOM == "hyb" else torch.zeros(len(cxy), dtype=torch.bool)
    def br_dry(cxy): return torch.where(is_ab(cxy), torch.full((len(cxy),), muab0), torch.full((len(cxy),), mu0))
    def br_fall(cxy):
        s = interp(sgrid, cxy[:, 0], cxy[:, 1]); sa = interp(sab, cxy[:, 0], cxy[:, 1])
        return torch.where(is_ab(cxy), muab0 * (1 - (1 - P["ab_wet_ratio"]) * sa), mu0 * (1 - (1 - P["fall_ratio"]) * s))
    def br_rise(cxy):
        s = interp(sgrid, cxy[:, 0], cxy[:, 1]); f = 1 + (P["rise_ratio"] - 1) * s
        return torch.where(is_ab(cxy), muab0 * f, mu0 * f)
    branches = dict(dry=br_dry, wet_fall=br_fall, wet_rise=br_rise)
    snapshot = {k: v.clone() for k, v in net_si.state_dict().items()}, {k: v.clone() for k, v in net_sk.state_dict().items()}
    Xg = torch.stack([GX.flatten(), GY.flatten()], 1); B = {}
    for case, mufun in branches.items():
        muG = mufun(Xg).reshape(GXN, GYN)
        B[case] = shear_ramp(case, mufun, muG, snapshot, s0fun, tol, nB, lB, nP, lP)
        R_.setdefault("stageB", {})[case] = B[case]["final"]; R_.setdefault("curves", {})[case] = B[case]["curve"]
        R_.setdefault("gross_slip", {})[case] = B[case]["gross_slip"]; R_["wall_time_s"] = time.time() - T0
        json.dump(R_, open(f"{OUT}/results_{GEOM}.json", "w"), indent=1, default=float)
    mean_wet = M["fd_T"].mean()
    R_["moisture"] = dict(m_ref_smooth=mref, mean_m_T_pinn=M["mfun_mean_T"], mean_m_T_fd=float(mean_wet), peak_m_T=float(M["mT"].max()),
                          mean_m_under_contact=float((M["fd_T"] * M["c"]).sum() / max(M["c"].sum(), 1)),
                          accumulation_rel_smooth=float(mean_wet / mref), accumulation_rel_smooth_pinn=M["mfun_mean_T"] / mref,
                          drain_rate_au_per_s=M["drain_rate"], drain_fraction_of_source=M["drain_rate"] / P["s0"],
                          pinn_vs_fd_rel_L2=float(np.linalg.norm(M["mT"] - M["fd_T"]) / np.linalg.norm(M["fd_T"])),
                          mean_s_for_mu=float(sgrid.mean()))
    R_["wall_time_s"] = time.time() - T0
    json.dump(R_, open(f"{OUT}/results_{GEOM}.json", "w"), indent=1, default=float)
    pickle.dump(dict(R=R_, histA=np.array(histA), cA={k: v.numpy() for k, v in cA.items()}, slA=slA, B=B, M=M, tol=tol, sgrid=sgrid.numpy(), sab=sab.numpy()),
                open(f"{OUT}/raw_{GEOM}.pkl", "wb"))
    torch.save(dict(si=net_si.state_dict(), sk=net_sk.state_dict()), f"{OUT}/weights_{GEOM}_lastcase.pt")
    print("WALL", R_["wall_time_s"])
