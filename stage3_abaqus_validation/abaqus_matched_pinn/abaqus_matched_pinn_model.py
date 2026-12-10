"""Deep-energy PINN rebuilt to match the first Abaqus baseline run (Baseline.odb, 2026-10-09).
Units: mm, N, MPa.

What is matched to the Abaqus model (as recorded in PROJECT_OVERVIEW_REPORT.md section 7):
  * separator: user's lofted CAD, end ellipses 20x30 mm (z = +/-10), waist ellipse 15x22.5 mm (z = 0),
    no fillet, base face z = -10 encastre, top face free.  Loft profile between sections is ASSUMED
    ruled (linear in |z|); 'parab' gives the old PINN's parabolic profile as a sensitivity case.
  * skin: ONE flat slab 17 (y) x 12 (z) x 3.5 (x) mm, inner face at x = 7.5, outer face x = 11.0.
    Abaqus 'adjust to remove overclosure' moved overclosed inner-face nodes onto the separator,
    strain free.  Emulated by making the stress-free inner face x_in(y,z) = max(7.5, x_sep(y,z)).
  * materials: Abaqus NEO HOOKE  W = C10 (Ibar1 - 3) + (J - 1)^2 / D1
    silicone C10 0.17007, D1 0.36 ; skin C10 0.025862, D1 4.0
  * contact: friction mu 0.6 active in BOTH steps (as in Abaqus), penalty normal contact,
    regularised Coulomb with elastic slip 0.0076 mm (Abaqus default 0.005 x characteristic length
    1.5226 mm), finite-sliding-style pairing (separator point re-paired to the skin point's
    current tangential position each evaluation).
  * loads: outer skin face fully prescribed: squeeze ux = -1 (in increments), then slide uz.
"""
import math, torch
import torch.nn as nn
torch.set_default_dtype(torch.float64)

AE, BE, AW, BW, H = 10.0, 15.0, 7.5, 11.25, 20.0
X_IN0, X_OUT, YH, ZH = 7.5, 11.0, 8.5, 6.0           # slab: inner plane, outer face, half-width, half-height
C10_S, D1_S = 0.17007, 0.36
C10_K, D1_K = 0.025862, 4.0
KN = 10.0                                            # normal penalty, MPa/mm
MU_F = 0.6
EPS = 0.0076                                         # elastic slip, mm
LOFT = 'linear'

def set_loft(kind):
    global LOFT
    assert kind in ('linear', 'parab'); LOFT = kind

def _f(z):
    t = 2 * z / H
    return t.abs() if LOFT == 'linear' else t ** 2

def a_of(z): return AW + (AE - AW) * _f(z)
def b_of(z): return BW + (BE - BW) * _f(z)

def x_sep(y, z):
    return a_of(z) * torch.sqrt((1 - (y / b_of(z)) ** 2).clamp(min=1e-9))

def sep_normal(x, y, z):
    """outward unit normal of the reference separator side surface at (x, y, z) on it."""
    zz = z.detach().clone().requires_grad_(True)
    a, b = a_of(zz), b_of(zz)
    da = torch.autograd.grad(a.sum(), zz, retain_graph=True)[0]
    db = torch.autograd.grad(b.sum(), zz)[0]
    a, b = a.detach(), b.detach()
    g = torch.stack([2 * x / a ** 2, 2 * y / b ** 2, -2 * x ** 2 * da / a ** 3 - 2 * y ** 2 * db / b ** 3], 1)
    return g / g.norm(dim=1, keepdim=True)

def x_inner(y, z):
    return torch.maximum(torch.full_like(y, X_IN0), x_sep(y, z))

# ---------------- material ----------------
def psi_abq(F, C10, D1):
    J = torch.det(F)
    Jc = J.clamp(min=1e-3)
    I1 = (F * F).sum((-1, -2))
    return C10 * (Jc ** (-2.0 / 3.0) * I1 - 3) + (J - 1) ** 2 / D1

def cauchy_abq(F, C10, D1):
    J = torch.det(F)
    B = F @ F.transpose(-1, -2)
    Bb = J[:, None, None] ** (-2.0 / 3.0) * B
    I = torch.eye(3).expand_as(B)
    dev = Bb - (Bb.diagonal(dim1=-2, dim2=-1).sum(-1) / 3)[:, None, None] * I
    return 2 * C10 / J[:, None, None] * dev + (2 / D1) * (J - 1)[:, None, None] * I

def mises(s):
    d = s - (s.diagonal(dim1=-2, dim2=-1).sum(-1) / 3)[:, None, None] * torch.eye(3)
    return torch.sqrt(1.5 * (d * d).sum((-1, -2)))

# ---------------- networks ----------------
class Net(nn.Module):
    def __init__(self, w=48, d=4, seed=0):
        super().__init__()
        torch.manual_seed(seed)
        layers, n = [], 3
        for _ in range(d):
            layers += [nn.Linear(n, w), nn.Tanh()]; n = w
        layers += [nn.Linear(n, 3)]
        self.f = nn.Sequential(*layers)
        with torch.no_grad():
            self.f[-1].weight.mul_(0.1); self.f[-1].bias.zero_()
    def forward(self, x): return self.f(x)

SCALE_S = torch.tensor([10., 15., 10.])

def u_sep(net, X):
    return net(X / SCALE_S) * ((X[:, 2:3] + H / 2) / H)       # hard encastre at z = -H/2

def u_skin(net, q, ubc):
    zeta = q[:, 0:1]
    return zeta * ubc + (1 - zeta) * net(q)                   # outer face (zeta = 1) fully prescribed

def sobol(n, d, seed=0):
    return torch.quasirandom.SobolEngine(d, scramble=True, seed=seed).draw(n)

def grad_u(u, x):
    rows = [torch.autograd.grad(u[:, i].sum(), x, create_graph=True)[0] for i in range(3)]
    return torch.stack(rows, 1)

# ---------------- separator volume ----------------
def sep_points(n, seed):
    s = sobol(n, 3, seed)
    rho = s[:, 0].sqrt(); phi = 2 * math.pi * s[:, 1]; z = (s[:, 2] - .5) * H
    a, b = a_of(z), b_of(z)
    X = torch.stack([a * rho * torch.cos(phi), b * rho * torch.sin(phi), z], 1)
    w = math.pi * a * b * H / n                                # exact density weight per point
    return X.requires_grad_(True), w

def sep_volume():
    z = torch.linspace(-H / 2, H / 2, 200001)
    return (math.pi * a_of(z) * b_of(z)).mean().item() * H

# ---------------- skin slab ----------------
def skin_map(q):
    """q = (zeta in [0,1], eta in [-1,1], xi in [-1,1]) -> X, and J = dX/dq (no graph)."""
    qq = q.detach().clone().requires_grad_(True)
    y, z = YH * qq[:, 1], ZH * qq[:, 2]
    xin = x_inner(y, z)
    x = xin + qq[:, 0] * (X_OUT - xin)
    X = torch.stack([x, y, z], 1)
    J = torch.stack([torch.autograd.grad(X[:, i].sum(), qq, retain_graph=True)[0] for i in range(3)], 1)
    return X.detach(), J.detach()

def skin_points(n, seed):
    s = sobol(n, 3, seed)
    q = torch.stack([s[:, 0], 2 * s[:, 1] - 1, 2 * s[:, 2] - 1], 1)
    X, J = skin_map(q)
    return q.requires_grad_(True), J, torch.det(J).abs() * 4.0 / n

def E_sep(net, X, w):
    F = torch.eye(3) + grad_u(u_sep(net, X), X)
    return (psi_abq(F, C10_S, D1_S) * w).sum()

def F_skin(net, q, J, ubc):
    return torch.eye(3) + grad_u(u_skin(net, q, ubc), q) @ torch.linalg.inv(J)

def E_skin(net, q, J, w, ubc):
    return (psi_abq(F_skin(net, q, J, ubc), C10_K, D1_K) * w).sum()

# ---------------- contact ----------------
def surf_samples(eta, xi):
    """skin inner-face points, area weights per unit (eta, xi) parameter area."""
    q = torch.stack([torch.zeros_like(eta), eta, xi], 1)
    X, J = skin_map(q)
    dA = torch.linalg.cross(J[:, :, 1], J[:, :, 2]).norm(dim=1)
    return q, X, dA

def contact_state(sep, skin, ubc, q, X):
    """gap along separator normal (finite-sliding style re-pairing), relative tangential displacement."""
    uk = u_skin(skin, q, ubc)
    Xs0 = torch.stack([x_sep(X[:, 1], X[:, 2]), X[:, 1], X[:, 2]], 1)
    with torch.no_grad():
        d0 = uk - u_sep(sep, Xs0)
    y2 = X[:, 1] + d0[:, 1]; z2 = (X[:, 2] + d0[:, 2]).clamp(-H / 2 + 1e-6, H / 2 - 1e-6)
    Xs = torch.stack([x_sep(y2, z2), y2, z2], 1).detach()
    n = sep_normal(Xs[:, 0], Xs[:, 1], Xs[:, 2]).detach()
    us = u_sep(sep, Xs)
    gap = ((X + uk - Xs - us) * n).sum(1)
    rel = uk - u_sep(sep, Xs0)                         # material relative displacement at reference pair
    return gap, n, rel

def E_contact_fric(sep, skin, ubc, q, X, dA, w, rel_prev):
    gap, n, rel = contact_state(sep, skin, ubc, q, X)
    pen = torch.relu(-gap)
    Ec = (0.5 * KN * pen ** 2 * dA).sum() * w
    p_lag = (KN * pen).detach()                         # pressure lagged (not differentiated)
    d = rel - rel_prev
    dt = d - (d * n).sum(1, keepdim=True) * n
    slip = torch.sqrt((dt ** 2).sum(1) + EPS ** 2) - EPS
    Ef = (MU_F * p_lag * slip * dA).sum() * w
    return Ec + Ef

def rel_state(sep, skin, ubc, q, X):
    with torch.no_grad():
        Xs0 = torch.stack([x_sep(X[:, 1], X[:, 2]), X[:, 1], X[:, 2]], 1)
        return u_skin(skin, q, ubc) - u_sep(sep, Xs0)
