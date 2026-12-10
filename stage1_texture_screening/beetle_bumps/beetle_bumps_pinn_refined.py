"""3D deep-energy PINN: Neo-Hookean skin on Neo-Hookean silicone, periodic Namib-beetle bump patch.
Units: mm, MPa, N, s.  Usage: python beetle_pinn.py bumps|flat OUTDIR [quick]
"""
import sys, time, json, math
import numpy as np, torch
from torch.func import functional_call, vmap, jacfwd

torch.set_default_dtype(torch.float32)
torch.manual_seed(0); np.random.seed(0)

# ------------------------------------------------------------------ parameters
P = dict(
    pitch=0.60, base_d=0.40, H=0.15,              # hex layout, bump base diameter, bump height (mm)
    ts=0.8, tk=1.0,                               # silicone slab / skin slab thickness below/above bump base plane
    mu_s=1.0, mu_k=0.1, nu=0.45,                  # shear moduli (MPa), Poisson ratio (near-incompressible compromise)
    p_n=0.02, slip=0.15,                          # nominal normal pressure (MPa = 20 kPa), imposed skin-top slip in x (mm)
    mu0=0.5, beta=0.5, w_half=0.005,              # dry friction coeff, sweat reduction factor, film thickness for 50% wetness (mm)
    kp=50.0, eps_slip=0.003,                      # contact penalty (MPa/mm), friction smoothing (mm)
    # moisture (simplified ranking model)
    q=8.3e-5, D0=0.05, D_c=1e-3, k_e=2e-3, k_d=6.7e-3, o_min=0.05, g_c=0.004, T=900.0,
)
MODE = sys.argv[1]; OUT = sys.argv[2]; QUICK = len(sys.argv) > 3
if MODE == 'flat':
    P['H_eff'] = 0.0
Lx = P['pitch']; Ly = P['pitch'] * math.sqrt(3.0)
Hb = 0.0 if MODE == 'flat' else P['H']                                     # skin undeformed bottom plane (touching bump tips)
Rb = P['base_d'] / 2
centers = [(0.0, 0.0), (Lx / 2, Ly / 2)]
lam_over_mu = 2 * P['nu'] / (1 - 2 * P['nu'])

def hs(x, y):
    """silicone surface height (bump profile h=H(1-r^2/Rb^2)^2, tip radius Rb^2/(4H)), periodic images."""
    if MODE == 'flat':
        return torch.zeros_like(x)
    h = torch.zeros_like(x)
    for cx, cy in centers:
        for i in (-1, 0, 1):
            for j in (-1, 0, 1):
                r2 = (x - cx - i * Lx) ** 2 + (y - cy - j * Ly) ** 2
                h = h + P['H'] * torch.clamp(1 - r2 / Rb ** 2, min=0) ** 2
    return h

# ------------------------------------------------------------------ networks
def feats(x, y, z, nh=4):
    f = [z.unsqueeze(-1)]
    for k in range(1, nh + 1):
        f += [torch.sin(2 * math.pi * k * x / Lx).unsqueeze(-1), torch.cos(2 * math.pi * k * x / Lx).unsqueeze(-1),
              torch.sin(2 * math.pi * k * y / Ly).unsqueeze(-1), torch.cos(2 * math.pi * k * y / Ly).unsqueeze(-1)]
    return torch.cat(f, -1)

class Net(torch.nn.Module):
    def __init__(self, nin, nout=3, w=64, d=4, scale=0.03):
        super().__init__()
        L = [torch.nn.Linear(nin, w)]
        for _ in range(d - 1): L.append(torch.nn.Linear(w, w))
        self.L = torch.nn.ModuleList(L); self.out = torch.nn.Linear(w, nout); self.scale = scale
        torch.nn.init.zeros_(self.out.bias); self.out.weight.data *= 0.1
    def forward(self, f):
        for l in self.L: f = torch.tanh(l(f))
        return self.out(f) * self.scale

NIN = 1 + 4 * 4
net_s, net_k = Net(NIN), Net(NIN)

def u_s(x, y, z):               # silicone: fixed bottom (z=-ts)
    s = (z + P['ts']) / P['ts']
    return net_s(feats(x, y, z)) * s.unsqueeze(-1)

def u_k(x, y, z):               # skin: top face (z=Hb+tk) has ux=slip, uy=0, uz free
    zeta = ((z - Hb) / P['tk']).unsqueeze(-1)
    n = net_k(feats(x, y, z))
    ux = n[..., 0:1] * (1 - zeta) + P['slip'] * zeta * LOADF[0]
    uy = n[..., 1:2] * (1 - zeta)
    uz = n[..., 2:3]
    return torch.cat([ux, uy, uz], -1)
LOADF = [1.0]                   # slip ramp factor

def grad_u(fn, pts):
    """u and du/dX (N,3,3) via forward-mode AD."""
    def f1(p): return fn(p[0:1], p[1:2], p[2:3])[0]
    J = vmap(jacfwd(f1))(pts)   # (N,3,3): du_i/dX_j
    return fn(pts[:, 0], pts[:, 1], pts[:, 2]), J

def nh_energy(J, mu):
    F = J + torch.eye(3)
    detF = torch.det(F).clamp(min=0.05)
    lnJ = torch.log(detF)
    I1 = (F * F).sum((-1, -2))
    lam = lam_over_mu * mu
    return mu / 2 * (I1 - 3) - mu * lnJ + lam / 2 * lnJ ** 2

def vm_cauchy(J, mu):
    F = J + torch.eye(3)
    detF = torch.det(F).clamp(min=0.05)
    b = F @ F.transpose(-1, -2)
    lam = lam_over_mu * mu
    sig = (mu * (b - torch.eye(3)) + (lam * torch.log(detF))[:, None, None] * torch.eye(3)) / detF[:, None, None]
    dev = sig - torch.diagonal(sig, dim1=-2, dim2=-1).sum(-1)[:, None, None] / 3 * torch.eye(3)
    return torch.sqrt(1.5 * (dev * dev).sum((-1, -2))), sig

# ------------------------------------------------------------------ sampling / energy
def U(n, lo, hi): return lo + (hi - lo) * torch.rand(n)
A = Lx * Ly

def sample_s(n):
    pts, wts = [], []
    for (z0, z1) in [(-P['ts'], -0.25), (-0.25, 0.0)]:
        x, y, z = U(n, 0, Lx), U(n, 0, Ly), U(n, z0, z1)
        pts.append(torch.stack([x, y, z], -1)); wts.append(torch.full((n,), A * (z1 - z0) / n))
    if MODE != 'flat':
        x, y = U(n, 0, Lx), U(n, 0, Ly); h = hs(x, y); z = torch.rand(n) * h
        pts.append(torch.stack([x, y, z], -1)); wts.append(A * h / n)
    return torch.cat(pts), torch.cat(wts)

def sample_k(n):
    pts, wts = [], []
    for (z0, z1) in [(Hb, Hb + 0.2), (Hb + 0.2, Hb + P['tk'])]:
        x, y, z = U(n, 0, Lx), U(n, 0, Ly), U(n, z0, z1)
        pts.append(torch.stack([x, y, z], -1)); wts.append(torch.full((n,), A * (z1 - z0) / n))
    return torch.cat(pts), torch.cat(wts)

def contact_fields(x, y):
    """gap along z, (relative) tangential slip, from current displacement fields."""
    hh = hs(x, y)
    us = u_s(x, y, hh); uk = u_k(x, y, torch.full_like(x, Hb))
    gap = (Hb + uk[:, 2]) - (hh + us[:, 2])
    slip = uk[:, :2] - us[:, :2]
    return gap, slip, hh

MU_FIELD = [None]               # callable (x,y)->local friction coefficient, set after moisture solve
PREV_P = [None]                 # callable (x,y)->lagged contact pressure (MPa)

def total_energy(ns, nc, kp, friction):
    ps, ws = sample_s(ns); pk, wk = sample_k(ns)
    _, Js = grad_u(u_s, ps); _, Jk = grad_u(u_k, pk)
    Es = (nh_energy(Js, P['mu_s']) * ws).sum()
    Ek = (nh_energy(Jk, P['mu_k']) * wk).sum()
    x, y = U(nc, 0, Lx), U(nc, 0, Ly)
    gap, slip, _ = contact_fields(x, y)
    pen = torch.relu(-gap)
    Ec = 0.5 * kp * (pen ** 2).mean() * A
    Ef = torch.zeros(())
    if friction:
        pp = PREV_P[0](x, y); mu = MU_FIELD[0](x, y)
        Ef = (mu * pp * torch.sqrt((slip ** 2).sum(-1) + P['eps_slip'] ** 2)).mean() * A
    xt, yt = U(512, 0, Lx), U(512, 0, Ly)
    uzt = u_k(xt, yt, torch.full_like(xt, Hb + P['tk']))[:, 2]
    Wl = P['p_n'] * uzt.mean() * A      # dead load pressing down (-z)
    return Es + Ek + Ec + Ef + Wl, dict(Es=Es.item(), Ek=Ek.item(), Ec=Ec.item(), Ef=Ef.item(), Wl=Wl.item())

def train(iters, lr, kp_sched, friction, tag, log):
    params = list(net_s.parameters()) + list(net_k.parameters())
    opt = torch.optim.Adam(params, lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iters, eta_min=lr * 0.05)
    ns, nc = (1024, 4096) if not QUICK else (256, 1024)
    t0 = time.time()
    for it in range(iters):
        kp = kp_sched(it / max(iters - 1, 1))
        opt.zero_grad()
        loss, parts = total_energy(ns, nc, kp, friction)
        (loss * 1e3).backward()
        torch.nn.utils.clip_grad_norm_(params, 10.0)
        opt.step(); sched.step()
        if it % 100 == 0 or it == iters - 1:
            log.append(dict(stage=tag, it=it, loss=loss.item(), kp=kp, **parts))
            print(tag, it, f"{loss.item():.3e}", {k: round(v, 5) for k, v in parts.items()}, f"{time.time()-t0:.0f}s", flush=True)

# ------------------------------------------------------------------ evaluation on grid
NXG, NYG = 61, 106
def grid():
    gx = torch.linspace(0, Lx, NXG); gy = torch.linspace(0, Ly, NYG)
    X, Y = torch.meshgrid(gx, gy, indexing='ij')
    return X.reshape(-1), Y.reshape(-1), gx.numpy(), gy.numpy()

@torch.no_grad()
def eval_contact(x, y, mu_fn=None):
    gap, slip, hh = contact_fields(x, y)
    pen = torch.relu(-gap); p = P['kp'] * pen
    return gap, slip, hh, p

def contact_state(mu_fn):
    x, y, gx, gy = grid()
    gap, slip, hh, p = eval_contact(x, y)
    s = torch.sqrt((slip ** 2).sum(-1) + P['eps_slip'] ** 2)
    mu = mu_fn(x, y)
    tau = mu * p * (slip[:, 0] / s)       # x-component of friction traction on skin (opposes slip direction handled by sign below)
    return x, y, gap, slip, hh, p, tau, mu

# ------------------------------------------------------------------ moisture PINN
def wetness_fn_from(w_fn):
    return lambda x, y: P['w_half'] and (w_fn(x, y) / (w_fn(x, y) + P['w_half']))

class MNet(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.net = Net(1 + 4 * 3, nout=1, w=64, d=4, scale=1.0)
    def forward(self, x, y, t):   # t in [0,1] (scaled by T); hard IC w(t=0)=0
        f = [t.unsqueeze(-1)]
        for k in (1, 2, 3):
            f += [torch.sin(2 * math.pi * k * x / Lx).unsqueeze(-1), torch.cos(2 * math.pi * k * x / Lx).unsqueeze(-1),
                  torch.sin(2 * math.pi * k * y / Ly).unsqueeze(-1), torch.cos(2 * math.pi * k * y / Ly).unsqueeze(-1)]
        out = self.net(torch.cat(f, -1)).squeeze(-1)
        return t * (out ** 2) * W_SCALE
W_SCALE = 0.02

def open_frac(g):
    return P['o_min'] + (1 - P['o_min']) * torch.sigmoid((g - P['g_c']) / (0.25 * P['g_c']))

def coeffs(x, y):
    with torch.no_grad():
        gap, _, _ = contact_fields(x, y)
    o = open_frac(gap)
    gn = torch.clamp(gap / P['H'], 0, 1.5)
    D = P['D_c'] + (P['D0'] - P['D_c']) * o * gn ** 2
    ke = P['k_e'] * o
    kd = P['k_d'] * o * gn ** 2
    return D, ke, kd, gap

def solve_moisture(mnet, iters, log):
    opt = torch.optim.Adam(mnet.parameters(), lr=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iters, eta_min=1e-4)
    T = P['T']
    for it in range(iters):
        n = 2048 if not QUICK else 512
        x, y, t = U(n, 0, Lx), U(n, 0, Ly), torch.rand(n)
        x.requires_grad_(); y.requires_grad_(); t.requires_grad_()
        w = mnet(x, y, t)
        gw = torch.autograd.grad(w.sum(), [x, y, t], create_graph=True)
        D, ke, kd, _ = coeffs(x.detach(), y.detach())
        fx, fy = D * gw[0], D * gw[1]
        div = torch.autograd.grad(fx.sum(), x, create_graph=True)[0] + torch.autograd.grad(fy.sum(), y, create_graph=True)[0]
        res = gw[2] / T - div - P['q'] + (ke + kd) * w
        loss = ((res / P['q']) ** 2).mean()
        # integral (mass-balance) form of the same PDE: d<w>/dt = q - <(ke+kd) w>, on 16 times x 512 points each
        tm = torch.rand(16).repeat_interleave(512); xm, ym = U(8192, 0, Lx), U(8192, 0, Ly)
        xm.requires_grad_(); ym.requires_grad_(); tm.requires_grad_()
        wm = mnet(xm, ym, tm); dwdt = torch.autograd.grad(wm.sum(), tm, create_graph=True)[0] / T
        _, kem, kdm, _ = coeffs(xm.detach(), ym.detach())
        mres = (dwdt - P['q'] + (kem + kdm) * wm).reshape(16, 512).mean(1)
        loss = loss + 10 * ((mres / P['q']) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if it % 200 == 0 or it == iters - 1:
            log.append(dict(stage='moisture', it=it, loss=loss.item()))
            print('moist', it, f"{loss.item():.3e}", flush=True)

def moisture_fd_reference(nx=48, ny=84, nt=900):
    """finite-difference reference (implicit Euler) for validating the PINN."""
    import scipy.sparse as sp, scipy.sparse.linalg as spl
    gx = (np.arange(nx) + 0.5) * Lx / nx; gy = (np.arange(ny) + 0.5) * Ly / ny
    X, Y = np.meshgrid(gx, gy, indexing='ij')
    D, ke, kd, _ = coeffs(torch.tensor(X.ravel(), dtype=torch.float32), torch.tensor(Y.ravel(), dtype=torch.float32))
    D = D.numpy().reshape(nx, ny); sink = (ke + kd).numpy().reshape(nx, ny)
    dx, dy = Lx / nx, Ly / ny
    idx = np.arange(nx * ny).reshape(nx, ny)
    rows, cols, vals = [], [], []
    for di, dj, h in [(1, 0, dx), (-1, 0, dx), (0, 1, dy), (0, -1, dy)]:
        nb = np.roll(np.roll(idx, -di, 0), -dj, 1)
        Dn = np.roll(np.roll(D, -di, 0), -dj, 1)
        Df = 2 * D * Dn / (D + Dn)
        rows += [idx.ravel()] * 2; cols += [idx.ravel(), nb.ravel()]
        vals += [(Df / h ** 2).ravel(), (-Df / h ** 2).ravel()]   # -Laplacian-type, assembled as K
    K = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(nx * ny, nx * ny))
    K = K + sp.diags(sink.ravel())
    dt = P['T'] / nt; M = sp.identity(nx * ny, format='csc') + dt * K.tocsc()
    lu = spl.splu(M.tocsc()); w = np.zeros(nx * ny); mean_hist = []
    for _ in range(nt):
        w = lu.solve(w + dt * P['q']); mean_hist.append(w.mean())
    return np.array(mean_hist), w.reshape(nx, ny), (gx, gy)

# ------------------------------------------------------------------ main

import os, copy
def run_refine(log):
    OUTW = os.environ['REFINE']
    ck = torch.load(f'{OUTW}/{MODE}_weights.pt')
    net_s.load_state_dict(ck['s']); net_k.load_state_dict(ck['k'])
    mn = MNet(); mn.load_state_dict(ck['m'])
    return mn

def freeze_p():
    ns_, nk_ = Net(NIN), Net(NIN); ns_.load_state_dict(copy.deepcopy(net_s.state_dict())); nk_.load_state_dict(copy.deepcopy(net_k.state_dict()))
    def pfn(x, y):
        with torch.no_grad():
            hh = hs(x, y); us = ns_(feats(x, y, hh)) * ((hh + P['ts']) / P['ts']).unsqueeze(-1)
            uzk = nk_(feats(x, y, torch.full_like(x, Hb)))[:, 2]
            return P['kp'] * torch.relu(-((Hb + uzk) - (hh + us[:, 2])))
    return pfn

def adam_round(iters, lr, log, tag, ns=3072, nc=12288):
    params = list(net_s.parameters()) + list(net_k.parameters())
    opt = torch.optim.Adam(params, lr=lr); sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iters, eta_min=lr * 0.05)
    t0 = time.time()
    for it in range(iters):
        opt.zero_grad(); loss, parts = total_energy(ns, nc, P['kp'], True)
        (loss * 1e3).backward(); torch.nn.utils.clip_grad_norm_(params, 10.0); opt.step(); sched.step()
        if it % 100 == 0 or it == iters - 1:
            log.append(dict(stage=tag, it=it, loss=loss.item(), **parts)); print(tag, it, f"{loss.item():.4e}", f"{time.time()-t0:.0f}s", flush=True)
    xc, yc = U(40000, 0, Lx), U(40000, 0, Ly)
    fb = float((P['kp'] * torch.relu(-contact_fields(xc, yc)[0])).mean().detach() / P['p_n'])
    log.append(dict(stage=tag + '_lbfgs', it=0, loss=loss.item(), force_balance=fb)); print(tag, 'force balance (independent pts)', fb, flush=True)

if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    log = []; nm = 4000 if not QUICK else 40
    mn = run_refine(log)
    def w_fn(x, y, t=1.0):
        with torch.no_grad(): return mn(x, y, torch.full_like(x, t))
    MU_FIELD[0] = lambda x, y: P['mu0'] * (1 - P['beta'] * w_fn(x, y) / (w_fn(x, y) + P['w_half']))
    its = 500 if not QUICK else 3
    solve_moisture(mn, nm, log)
    for rnd in range(3):
        PREV_P[0] = freeze_p()
        adam_round(its, 3e-4 * 0.5 ** rnd, log, f'R{rnd}')
    solve_moisture(mn, nm, log)
    # ---- fields on grid
    x, y, gx, gy = grid()
    x_, y_, gap, slip, hh, p, tau, mu = contact_state(MU_FIELD[0])
    sl = torch.sqrt((slip ** 2).sum(-1) + P['eps_slip'] ** 2)
    shear_x = (mu * p * slip[:, 0] / sl)
    shear_y = (mu * p * slip[:, 1] / sl)
    shape = (NXG, NYG)
    res = {k: v.numpy().reshape(shape) for k, v in dict(gap=gap, p=p, hs=hh, tx=shear_x, ty=shear_y, mu=mu, slipx=slip[:, 0], slipy=slip[:, 1]).items()}
    res['w'] = w_fn(x, y).numpy().reshape(shape)
    res['gx'], res['gy'] = gx, gy
    # moisture time history + budget
    ts_ = np.linspace(0.02, 1, 50)
    mm = []
    xs, ys = U(4000, 0, Lx), U(4000, 0, Ly)
    D, ke, kd, _ = coeffs(xs, ys)
    for t in ts_:
        w = w_fn(xs, ys, t)
        mm.append(dict(t=float(t * P['T']), mean_w=float(w.mean()), evap=float((ke * w).mean()), drain=float((kd * w).mean())))
    res['moist_hist'] = np.array([[m['t'], m['mean_w'], m['evap'], m['drain']] for m in mm])
    # FD validation
    mh, wfd, (fx, fy) = moisture_fd_reference()
    wP = w_fn(torch.tensor(np.repeat(fx, len(fy)), dtype=torch.float32), torch.tensor(np.tile(fy, len(fx)), dtype=torch.float32)).numpy().reshape(wfd.shape)
    res['w_fd'] = wfd; res['w_pinn_on_fd'] = wP
    rel = float(np.linalg.norm(wP - wfd) / np.linalg.norm(wfd))
    res['fd_mean_hist'] = mh

    # 3D slice fields: von Mises / energy density / displacement in x-z planes through y=0 (bump centre) and y=Ly/2 (centre of 2nd row)
    sl_out = {}
    nxs, nzs = 80, 90
    for name, yv in [('y0', 0.0), ('yhalf', Ly / 2)]:
        xs_ = torch.linspace(0, Lx, nxs)
        for body, fn, mu_b, z0, z1 in [('si', u_s, P['mu_s'], -P['ts'], None), ('sk', u_k, P['mu_k'], Hb, Hb + P['tk'])]:
            X, Z = torch.meshgrid(xs_, torch.linspace(0, 1, nzs), indexing='ij')
            Xf = X.reshape(-1); Yf = torch.full_like(Xf, yv)
            if body == 'si':
                top = hs(Xf, Yf); Zf = z0 + (top - z0) * Z.reshape(-1)
            else:
                Zf = z0 + (z1 - z0) * Z.reshape(-1)
            pts = torch.stack([Xf, Yf, Zf], -1)
            with torch.no_grad(): u, Jm = grad_u(fn, pts)
            vm, sig = vm_cauchy(Jm, mu_b); W = nh_energy(Jm, mu_b)
            sl_out[f'{name}_{body}'] = dict(X=Xf.numpy().reshape(nxs, nzs), Z=Zf.numpy().reshape(nxs, nzs), u=u.numpy().reshape(nxs, nzs, 3),
                                           vm=vm.numpy().reshape(nxs, nzs), W=W.numpy().reshape(nxs, nzs), szz=sig[:, 2, 2].numpy().reshape(nxs, nzs))
    for k, v in sl_out.items():
        for kk, vv in v.items(): res[f'sl_{k}_{kk}'] = vv

    # volumetric integrals: strain energy, peak von Mises (random points)
    with torch.no_grad():
        ps, ws = sample_s(4000); pk, wk = sample_k(4000)
        _, Js = grad_u(u_s, ps); _, Jk = grad_u(u_k, pk)
        Es = float((nh_energy(Js, P['mu_s']) * ws).sum()); Ek = float((nh_energy(Jk, P['mu_k']) * wk).sum())
        vms = vm_cauchy(Js, P['mu_s'])[0]; vmk = vm_cauchy(Jk, P['mu_k'])[0]
        ZT = torch.full((2000,), Hb + P['tk']); xt = U(2000, 0, Lx); yt = U(2000, 0, Ly)
        uz_top = float(u_k(xt, yt, ZT)[:, 2].mean())
    # ---- metrics
    pg = res['p']; dA = A / (NXG * NYG)
    thr = 0.001   # 1 kPa
    Fn = float(pg.mean() * A)                       # integrated contact force (N) vs applied p_n*A
    Ft = float(res['tx'].mean() * A)                # friction force along slip direction (N) -- reaction opposing slip
    metrics = dict(
        design=('flat_reference' if MODE == 'flat' else 'namib_beetle_bumps'),
        friction_coeff_eff=Ft / Fn if Fn > 0 else None,          # friction force / integrated contact normal force (independent of load imbalance)
        friction_coeff_applied_basis=Ft / (P['p_n'] * A),   # friction force / nominal applied force (inflated by force-balance error)
        peak_pressure_kPa=float(np.percentile(pg, 99.9) * 1000),
        mean_pressure_kPa_applied=P['p_n'] * 1000,
        contact_fraction=float((pg > thr).mean()),
        moisture_accum_uL_cm2=float(res['moist_hist'][-1, 1] * 100),       # mean film (mm) -> uL/cm2
        drainage_rate_uL_cm2_min=float(res['moist_hist'][-1, 3] * 100 * 60),
        evaporation_rate_uL_cm2_min=float(res['moist_hist'][-1, 2] * 100 * 60),
        source_rate_uL_cm2_min=P['q'] * 100 * 60,
        mean_wetness_at_contact=float(np.mean((res['w'] / (res['w'] + P['w_half']))[pg > thr])) if (pg > thr).any() else None,
        peak_von_mises_skin_kPa=float(vmk.max() * 1000), peak_von_mises_silicone_kPa=float(vms.max() * 1000),
        p99_von_mises_skin_kPa=float(np.percentile(vmk.numpy(), 99) * 1000),
        strain_energy_skin_uJ=Ek * 1e3, strain_energy_silicone_uJ=Es * 1e3,
        force_balance_contact_over_applied=Fn / (P['p_n'] * A),
        skin_top_uz_mm=uz_top, mean_slip_mm=float(np.mean(np.abs(res['slipx']))),
        moisture_pinn_vs_FD_relL2=rel,
        mean_w_FD_end_uL_cm2=float(mh[-1] * 100), mean_w_PINN_end_uL_cm2=float(res['moist_hist'][-1, 1] * 100),
        mu_local_mean_at_contact=float(res['mu'][pg > thr].mean()) if (pg > thr).any() else None,
    )
    print(json.dumps(metrics, indent=1))
    json.dump(dict(metrics=metrics, params={k: v for k, v in P.items()}, log=log), open(f'{OUT}/{MODE}_metrics.json', 'w'), indent=1, default=float)
    np.savez_compressed(f'{OUT}/{MODE}_fields.npz', **res)
    torch.save(dict(s=net_s.state_dict(), k=net_k.state_dict(), m=mn.state_dict()), f'{OUT}/{MODE}_weights.pt')
