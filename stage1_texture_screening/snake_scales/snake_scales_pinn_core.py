"""Energy-based 3D PINN (deep-energy method) for a periodic snake-skin textured silicone patch
sliding on a Neo-Hookean skin block. Units: mm, MPa, s.
Mechanics: incremental potential = hyperelastic energy (both bodies) + augmented-Lagrangian
normal contact (gap along the silicone facet normal) + regularised Coulomb friction dissipation
(frozen normal pressure, fixed-point) - platen dead load work."""
import math, time, json, torch
import torch.nn as nn
torch.set_default_dtype(torch.float64)
PI = math.pi

DEF = dict(Lx=0.30, Ly=0.30, h=0.05, Hs=0.60, Hz=0.40,       # patch / texture geometry [mm]
           ramp_frac=0.80, apex_beta=30.0, stagger=0.15, keel=0.30,  # scale shape
           mu_sil=1.0, nu_sil=0.45, mu_skin=0.10, nu_skin=0.45,      # Neo-Hookean shear modulus [MPa], nu
           p0=0.02, mu_f=0.5, kn=100.0, eps=1.0e-3, K=4, width=64, depth=4, uscale=0.02)

def zb_fn(x, y, P):
    """Reference silicone skin-facing surface height (0 at scale ridge, h in valleys)."""
    xi = x / P['Lx'] + P['stagger'] * torch.cos(2 * PI * y / P['Ly'])
    xi = xi - torch.floor(xi)
    r = xi / P['ramp_frac']
    q = (1 - xi) / (1 - P['ramp_frac'])
    b = P['apex_beta']
    prof = -torch.log(torch.exp(-b * r) + torch.exp(-b * q)) / b
    prof = prof / (-math.log(2 * math.exp(-b)) / b)          # normalise apex to 1 (r=q=1 at apex)
    env = 1 - P['keel'] * torch.sin(PI * y / P['Ly']) ** 2
    return P['h'] * (1 - prof * env)

def zb_slope(x, y, P):
    x = x.detach().clone().requires_grad_(True); y = y.detach().clone().requires_grad_(True)
    z = zb_fn(x, y, P)
    gx, gy = torch.autograd.grad(z.sum(), (x, y))
    return gx.detach(), gy.detach()

def feats(x, y, P, K):
    f = []
    for k in range(1, K + 1):
        a = 2 * PI * k * x / P['Lx']; b = 2 * PI * k * y / P['Ly']
        f += [torch.cos(a), torch.sin(a), torch.cos(b), torch.sin(b)]
    return torch.stack(f, -1)

class MLP(nn.Module):
    def __init__(s, din, w, d):
        super().__init__()
        L = [nn.Linear(din, w), nn.Tanh()]
        for _ in range(d - 1): L += [nn.Linear(w, w), nn.Tanh()]
        L += [nn.Linear(w, 3)]
        s.net = nn.Sequential(*L)
        for m in s.net:
            if isinstance(m, nn.Linear): nn.init.xavier_normal_(m.weight); nn.init.zeros_(m.bias)
        with torch.no_grad(): s.net[-1].weight *= 0.1
    def forward(s, z): return s.net(z)

class Model(nn.Module):
    def __init__(s, P):
        super().__init__()
        s.P = P; K = P['K']
        s.sil = MLP(4 * K + 2, P['width'], P['depth'])
        s.skin = MLP(4 * K + 1, P['width'], P['depth'])
        s.wt = nn.Parameter(torch.zeros(()))           # platen normal displacement (free)
        s.ztop = P['h'] + P['Hz']

    def u_sil(s, X, U):                                  # X: (N,3) reference silicone coords
        P = s.P; x, y, z = X[:, 0], X[:, 1], X[:, 2]
        zb = zb_fn(x, y, P)
        zeta = (z - zb) / (s.ztop - zb)
        inp = torch.cat([feats(x, y, P, P['K']), zeta[:, None], (zb / (P['h'] or 1.0))[:, None]], -1)
        n = s.sil(inp) * P['uscale']
        T = torch.stack([U.expand_as(x), torch.zeros_like(x), s.wt.expand_as(x)], -1)
        return T + (1 - zeta)[:, None] * n

    def u_skin(s, X):
        P = s.P; x, y, z = X[:, 0], X[:, 1], X[:, 2]
        inp = torch.cat([feats(x, y, P, P['K']), (z / P['Hs'])[:, None]], -1)
        return ((z + P['Hs']) / P['Hs'])[:, None] * s.skin(inp) * P['uscale']

def grad_u(uf, X):
    X = X.clone().requires_grad_(True)
    u = uf(X)
    rows = [torch.autograd.grad(u[:, i].sum(), X, create_graph=True)[0] for i in range(3)]
    F = torch.stack(rows, 1) + torch.eye(3)
    return X, u, F

def nh_energy(F, mu, nu):
    lam = 2 * mu * nu / (1 - 2 * nu)
    J = torch.det(F)
    lnJ = torch.log(J.clamp_min(1e-6))
    I1 = (F * F).sum((1, 2))
    return 0.5 * mu * (I1 - 3) - mu * lnJ + 0.5 * lam * lnJ ** 2, J

def nh_pk1(F, mu, nu):
    lam = 2 * mu * nu / (1 - 2 * nu)
    J = torch.det(F); Fit = torch.linalg.inv(F).transpose(1, 2)
    return mu * (F - Fit) + lam * torch.log(J)[:, None, None] * Fit, J

def cauchy_vm(F, mu, nu):
    Pk, J = nh_pk1(F, mu, nu)
    S = Pk @ F.transpose(1, 2) / J[:, None, None]
    tr = S.diagonal(dim1=1, dim2=2).sum(1) / 3
    D = S - tr[:, None, None] * torch.eye(3)
    return torch.sqrt(1.5 * (D * D).sum((1, 2))), S

class Sampler:
    def __init__(s, P, nv, seed=0):
        s.P = P; s.nv = nv; s.g = torch.Generator().manual_seed(seed)
    def draw(s, model):
        P = s.P; n = s.nv; g = s.g
        sob = torch.quasirandom.SobolEngine(3, scramble=True, seed=int(torch.randint(0, 10**6, (1,), generator=g)))
        a = sob.draw(n); b = sob.draw(n)
        x = a[:, 0] * P['Lx']; y = a[:, 1] * P['Ly']
        v = a[:, 2]; zeta = v ** 2; w_sil = 2 * v
        zb = zb_fn(x, y, P); H = model.ztop - zb
        Xs = torch.stack([x, y, zb + zeta * H], -1)
        wsil = w_sil * H
        x2 = b[:, 0] * P['Lx']; y2 = b[:, 1] * P['Ly']; v2 = b[:, 2]
        Xk = torch.stack([x2, y2, -P['Hs'] * v2 ** 2], -1)
        wk = 2 * v2 * P['Hs']
        return Xs, wsil, Xk, wk

def contact_grid(P, n):
    xs = (torch.arange(n) + 0.5) / n
    gx, gy = torch.meshgrid(xs * P['Lx'], xs * P['Ly'], indexing='ij')
    return gx.reshape(-1), gy.reshape(-1)

def gap_state(model, gx, gy, U, iters=5):
    """Normal gap of each skin surface point to the (deformed) silicone texture."""
    P = model.P
    z0 = torch.zeros_like(gx)
    us = model.u_skin(torch.stack([gx, gy, z0], -1))
    xc, yc, zc = gx + us[:, 0], gy + us[:, 1], us[:, 2]
    Xp, Yp = xc - U.detach(), yc.clone()
    for _ in range(iters):
        zb = zb_fn(Xp, Yp, P)
        uS = model.u_sil(torch.stack([Xp, Yp, zb], -1), U)
        Xp, Yp = xc - uS[:, 0], yc - uS[:, 1]
    zb = zb_fn(Xp, Yp, P)
    uS = model.u_sil(torch.stack([Xp, Yp, zb], -1), U)
    zsil = zb + uS[:, 2]
    sx, sy = zb_slope(Xp, Yp, P)
    gn = (zsil - zc) / torch.sqrt(1 + sx ** 2 + sy ** 2)
    return gn, Xp, Yp, xc, yc

class Energy:
    """Total incremental potential, normalised per patch area (x1e3)."""
    def __init__(s, model, sampler, ngrid=48):
        s.m = model; s.P = model.P; s.sam = sampler
        s.gx, s.gy = contact_grid(s.P, ngrid); s.A = s.P['Lx'] * s.P['Ly']
        s.pts = None
    def resample(s): s.pts = s.sam.draw(s.m)
    def terms(s, U, load, lam, Xp_prev, Yp_prev, mu_f_field, friction=True):
        m, P = s.m, s.P
        Xs, wsil, Xk, wk = s.pts
        _, _, Fs = grad_u(lambda X: m.u_sil(X, U), Xs)
        _, _, Fk = grad_u(m.u_skin, Xk)
        ws, _ = nh_energy(Fs, P['mu_sil'], P['nu_sil'])
        wkn, _ = nh_energy(Fk, P['mu_skin'], P['nu_skin'])
        Esil = (ws * wsil).mean() * s.A
        Eskin = (wkn * wk).mean() * s.A
        gn, Xp, Yp, xc, yc = gap_state(m, s.gx, s.gy, U)
        kn = P['kn']
        pn = torch.clamp(lam - kn * gn, min=0)
        Ec = ((pn ** 2 - lam ** 2) / (2 * kn)).mean() * s.A
        Ef = torch.zeros(())
        if friction:
            d2 = (Xp - Xp_prev) ** 2 + (Yp - Yp_prev) ** 2
            Ef = (mu_f_field * lam * torch.sqrt(d2 + P['eps'] ** 2)).mean() * s.A
        Ew = load * P['p0'] * m.wt * s.A
        return dict(sil=Esil, skin=Eskin, contact=Ec, fric=Ef, work=Ew), (gn, pn, Xp, Yp)
    def total(s, *a, **k):
        t, aux = s.terms(*a, **k)
        return sum(t.values()) / s.A * 1e3, t, aux

def solve(en, U, load, lam, Xp_prev, Yp_prev, muf, friction, adam=0, lbfgs=200, lr=2e-3, log=None, tag=''):
    m = en.m; params = list(m.parameters())
    hist = []
    def closure_val():
        L, t, aux = en.total(U, load, lam, Xp_prev, Yp_prev, muf, friction=friction)
        return L, t
    if adam:
        opt = torch.optim.Adam(params, lr=lr)
        sch = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=0.05 ** (1 / adam))
        for i in range(adam):
            en.resample()
            opt.zero_grad(); L, t = closure_val(); L.backward(); opt.step(); sch.step(); hist.append(L.item())
    if lbfgs:
        en.resample()
        opt = torch.optim.LBFGS(params, lr=1, max_iter=lbfgs, history_size=50, tolerance_grad=1e-12,
                                tolerance_change=1e-14, line_search_fn='strong_wolfe')
        def clo():
            opt.zero_grad(); L, t = closure_val(); L.backward(); hist.append(L.item()); return L
        opt.step(clo)
    return hist
