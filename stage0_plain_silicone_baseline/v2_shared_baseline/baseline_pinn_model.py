"""3D Neo-Hookean PINN (deep-energy / variational) for a plain-silicone toe separator
pressed and slid against two skin pads. Units: mm, N, MPa."""
import math, torch
import torch.nn as nn
torch.set_default_dtype(torch.float64)

# ---------------- geometry (assumed from user's 3 / 2 / 1.5 cm figures) ----------------
AE, AW = 10.0, 7.5      # x semi-axis at ends / waist  (2.0 / 1.5 cm width)
BE, BW = 15.0, 11.25    # y semi-axis at ends / waist  (3.0 cm length at ends, scaled at waist)
H = 20.0                # separator height (ASSUMED, not given)
PHI0 = math.radians(50) # skin pad half-angle
Z0 = 6.0                # skin pad half-height
TAU = 0.4               # skin thickness in rho: t = 0.4*a  (~3-4 mm)

def a_of(z): return AW + (AE - AW) * (2 * z / H) ** 2
def b_of(z): return BW + (BE - BW) * (2 * z / H) ** 2
def da(z): return (AE - AW) * 8 * z / H ** 2
def db(z): return (BE - BW) * 8 * z / H ** 2

# ---------------- material ----------------
def lame(E, nu): return E / (2 * (1 + nu)), E * nu / ((1 + nu) * (1 - 2 * nu))
MU_S, LA_S = lame(1.0, 0.47)    # silicone
MU_K, LA_K = lame(0.15, 0.45)   # skin (soft tissue composite)
KN = 10.0                        # contact penalty stiffness, MPa/mm
MU_F = 0.6                       # Coulomb friction coefficient (dry silicone/skin, assumed)
EPS = 0.05                       # regularised-Coulomb slip tolerance, mm
D_SQ = 1.0                       # toe squeeze per side, mm
S_SL = 1.0                       # toe sliding along z, mm

def psi_nh(F, mu, la):
    J = torch.det(F).clamp(min=1e-3)
    I1 = (F * F).sum((-1, -2))
    lnJ = torch.log(J)
    return 0.5 * mu * (I1 - 3) - mu * lnJ + 0.5 * la * lnJ ** 2

class Net(nn.Module):
    def __init__(self, w=48, d=4, seed=0):
        super().__init__()
        torch.manual_seed(seed)
        layers, n = [], 3
        for _ in range(d):
            layers += [nn.Linear(n, w), nn.Tanh()]; n = w
        layers += [nn.Linear(n, 3)]
        self.f = nn.Sequential(*layers)
    def forward(self, x): return self.f(x)

def sobol(n, d, seed=0):
    return torch.quasirandom.SobolEngine(d, scramble=True, seed=seed).draw(n)

def grad_u(u, x):
    rows = [torch.autograd.grad(u[:, i].sum(), x, create_graph=True)[0] for i in range(3)]
    return torch.stack(rows, 1)  # (N,3,3): du_i/dx_j

SCALE_X = torch.tensor([10., 15., 10.])

def u_sep(net, X):
    return net(X / SCALE_X) * ((X[:, 2:3] + H / 2) / H)   # hard fixed base z=-H/2

def u_skin(net, q, ubc):
    zeta = q[:, 0:1]
    inp = torch.cat([zeta, q[:, 1:2] / PHI0, q[:, 2:3] / Z0], 1)
    return zeta * ubc + (1 - zeta) * net(inp)

def sep_points(n, seed):
    s = sobol(n, 3, seed)
    rho = s[:, 0].sqrt(); phi = 2 * math.pi * s[:, 1]; z = (s[:, 2] - .5) * H
    X = torch.stack([a_of(z) * rho * torch.cos(phi), b_of(z) * rho * torch.sin(phi), z], 1)
    vol = math.pi * (a_of(torch.linspace(-H/2, H/2, 20001)) * b_of(torch.linspace(-H/2, H/2, 20001))).mean() * H
    return X.requires_grad_(True), vol / n

def skin_points(n, seed):
    s = sobol(n, 3, seed)
    q = torch.stack([s[:, 0], (s[:, 1] * 2 - 1) * PHI0, (s[:, 2] * 2 - 1) * Z0], 1)
    return q.requires_grad_(True)

def skin_geom(q):
    zeta, phi, z = q[:, 0], q[:, 1], q[:, 2]
    a, b, a1, b1 = a_of(z), b_of(z), da(z), db(z)
    rho = 1 + zeta * TAU
    c, s = torch.cos(phi), torch.sin(phi)
    zero, one = torch.zeros_like(z), torch.ones_like(z)
    col_zeta = torch.stack([a * TAU * c, b * TAU * s, zero], 1)
    col_phi = torch.stack([-a * rho * s, b * rho * c, zero], 1)
    col_z = torch.stack([a1 * rho * c, b1 * rho * s, one], 1)
    J = torch.stack([col_zeta, col_phi, col_z], 2)   # dX/dq, (N,3,3)
    return J

def E_sep(net, X, w):
    u = u_sep(net, X)
    F = torch.eye(3) + grad_u(u, X)
    return psi_nh(F, MU_S, LA_S).sum() * w

def E_skin(net, q, ubc):
    u = u_skin(net, q, ubc)
    dudq = grad_u(u, q)
    J = skin_geom(q)
    F = torch.eye(3) + dudq @ torch.linalg.inv(J)
    dV = torch.det(J).abs()
    vol = 1.0 * 2 * PHI0 * 2 * Z0
    return (psi_nh(F, MU_K, LA_K) * dV).sum() * vol / q.shape[0]

# ---------------- contact patch ----------------
def patch_grid(n_phi, n_z):
    p = (torch.arange(n_phi) + .5) / n_phi * 2 * PHI0 - PHI0
    z = (torch.arange(n_z) + .5) / n_z * 2 * Z0 - Z0
    P, Z = torch.meshgrid(p, z, indexing='ij')
    return P.reshape(-1), Z.reshape(-1), (2 * PHI0 / n_phi) * (2 * Z0 / n_z)

def surf_geom(phi, z):
    a, b, a1, b1 = a_of(z), b_of(z), da(z), db(z)
    c, s = torch.cos(phi), torch.sin(phi)
    r_phi = torch.stack([-a * s, b * c, torch.zeros_like(z)], 1)
    r_z = torch.stack([a1 * c, b1 * s, torch.ones_like(z)], 1)
    nn_ = torch.linalg.cross(r_phi, r_z)
    dA = nn_.norm(dim=1)
    n = nn_ / dA[:, None]
    r = torch.stack([a * c, b * s, z], 1)
    return r, n, dA, r_phi, r_z

MIR = {1: torch.tensor([1., 1., 1.]), -1: torch.tensor([-1., 1., 1.])}

def contact_fields(sep, skin, ubc, phi, z):
    """returns per-sigma dict(gap, n, dA, usk, usp) for pad sigma=+-1 (pad -1 = mirrored pad)."""
    out = {}
    r, n, dA, _, _ = surf_geom(phi, z)
    q0 = torch.stack([torch.zeros_like(phi), phi, z], 1)
    us = u_skin(skin, q0, ubc)
    for sg in (1, -1):
        m = MIR[sg]
        Xp = r * m
        nsg = n * m
        usg = us * m
        up = u_sep(sep, Xp)
        out[sg] = dict(gap=(nsg * (usg - up)).sum(1), n=nsg, dA=dA, usk=usg, usp=up)
    return out

def E_contact(cf, w):
    tot = 0.
    for sg in (1, -1):
        pen = torch.relu(-cf[sg]['gap'])
        tot = tot + (0.5 * KN * pen ** 2 * cf[sg]['dA']).sum() * w
    return tot

def E_fric(cf, cf1, p1, w):
    tot = 0.
    for sg in (1, -1):
        d = (cf[sg]['usk'] - cf[sg]['usp']) - (cf1[sg]['usk'] - cf1[sg]['usp'])
        n = cf[sg]['n']
        dt = d - (d * n).sum(1, keepdim=True) * n
        slip = torch.sqrt((dt ** 2).sum(1) + EPS ** 2) - EPS
        tot = tot + (MU_F * p1[sg] * slip * cf[sg]['dA']).sum() * w
    return tot
