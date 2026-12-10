import sys, json, time, torch, numpy as np
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from baseline_pinn_model import *
import scipy.sparse as sp, scipy.sparse.linalg as spl
torch.set_num_threads(4)
OUT = '/mnt/project-files/pinn_baseline'
H0, HMIN, P0, QSRC = 1.0, 0.1, 0.02, 0.01   # normalised film thickness, floor, MPa, source

def load(path):
    ck = torch.load(path)
    sep, skin, sep1, skin1 = Net(), Net(), Net(), Net()
    sep.load_state_dict(ck['sep']); skin.load_state_dict(ck['skin'])
    sep1.load_state_dict(ck['sep1']); skin1.load_state_dict(ck['skin1'])
    return sep, skin, sep1, skin1, ck

def fields(sep, skin, sep1, skin1, n_phi=48, n_z=48):
    phi, z, w = patch_grid(n_phi, n_z)
    ubc1 = torch.tensor([-D_SQ, 0., 0.]); ubc2 = torch.tensor([-D_SQ, 0., S_SL])
    with torch.no_grad():
        cf1 = contact_fields(sep1, skin1, ubc1, phi, z)
        cf2 = contact_fields(sep, skin, ubc2, phi, z)
    r = {}
    for sg in (1,):
        p1 = KN * torch.relu(-cf1[sg]['gap']); p2 = KN * torch.relu(-cf2[sg]['gap'])
        d = (cf2[sg]['usk'] - cf2[sg]['usp']) - (cf1[sg]['usk'] - cf1[sg]['usp'])
        n = cf2[sg]['n']; dt = d - (d * n).sum(1, keepdim=True) * n
        sl = dt.norm(dim=1)
        tau_mag = MU_F * p2 * sl / torch.sqrt(sl ** 2 + EPS ** 2)    # friction traction magnitude, MPa
        # traction vector direction = slip direction
        tvec = tau_mag[:, None] * dt / sl.clamp(min=1e-12)[:, None]
        dA = cf2[sg]['dA']
        r = dict(phi=phi, z=z, dA=dA, p1=p1, p2=p2, slip=sl, tau=tau_mag, tvec=tvec, gap2=cf2[sg]['gap'],
                 n=n, w=w, usk=cf2[sg]['usk'], usp=cf2[sg]['usp'])
    return r

def summary(r):
    dA, w = r['dA'] * r['w'], 1.0
    dA = r['dA'] * r['w']
    Fn = (r['p2'] * dA).sum().item()
    Ft = (r['tvec'][:, 2] * dA).sum().item()
    cont = (r['p2'] > 0.05 * r['p2'].max()).double()
    slipping = ((r['tau'] > 0.95 * MU_F * r['p2']) & (r['p2'] > 0.01 * r['p2'].max())).double()
    return dict(F_normal_per_pad_N=Fn, F_tangential_per_pad_N=Ft, F_ratio_eff_mu=Ft / Fn,
                p_peak_kPa=1e3 * r['p2'].max().item(), p_mean_contact_kPa=1e3 * (r['p2'] * dA).sum().item() / (cont * dA).sum().item(),
                contact_area_fraction=((cont * dA).sum() / dA.sum()).item(), slip_area_fraction=((slipping * dA).sum() / dA.sum()).item(),
                max_slip_mm=r['slip'].max().item(), patch_area_mm2=dA.sum().item(),
                shear_peak_kPa=1e3 * r['tau'].max().item())

# --------------- moisture (steady sweat film on the interface patch) ---------------
def kappa(p): return (HMIN + (H0 - HMIN) * torch.exp(-p / P0)) ** 3 / H0 ** 3

def metric(phi, z):
    _, _, dA, rp, rz = surf_geom(phi, z)
    g11, g12, g22 = (rp * rp).sum(1), (rp * rz).sum(1), (rz * rz).sum(1)
    det = g11 * g22 - g12 ** 2
    return dA, g22 / det, -g12 / det, g11 / det   # sqrt(g), g^11, g^12, g^22

def pressure_at(sep, skin, phi, z):
    ubc2 = torch.tensor([-D_SQ, 0., S_SL])
    with torch.no_grad():
        cf = contact_fields(sep, skin, ubc2, phi, z)
    return KN * torch.relu(-cf[1]['gap'])

def fem_reference(kfun, nphi=60, nz=60):
    pe = torch.linspace(-PHI0, PHI0, nphi + 1); ze = torch.linspace(-Z0, Z0, nz + 1)
    dp, dz = (pe[1] - pe[0]).item(), (ze[1] - ze[0]).item()
    gp = np.array([-1, 1]) / np.sqrt(3)
    ndof = (nphi + 1) * (nz + 1)
    idx = lambda i, j: i * (nz + 1) + j
    rows, cols, vals = [], [], []; f = np.zeros(ndof)
    I, J = np.meshgrid(np.arange(nphi), np.arange(nz), indexing='ij'); I, J = I.ravel(), J.ravel()
    nodes = np.stack([idx(I, J), idx(I + 1, J), idx(I + 1, J + 1), idx(I, J + 1)], 1)
    Ke = np.zeros((len(I), 4, 4)); Fe = np.zeros((len(I), 4))
    for xi in gp:
        for et in gp:
            N = 0.25 * np.array([(1 - xi) * (1 - et), (1 + xi) * (1 - et), (1 + xi) * (1 + et), (1 - xi) * (1 + et)])
            dNx = 0.25 * np.array([-(1 - et), (1 - et), (1 + et), -(1 + et)]) * 2 / dp
            dNy = 0.25 * np.array([-(1 - xi), -(1 + xi), (1 + xi), (1 - xi)]) * 2 / dz
            phi = pe[I].numpy() + (xi + 1) / 2 * dp; z = ze[J].numpy() + (et + 1) / 2 * dz
            phit, zt = torch.tensor(phi), torch.tensor(z)
            sg, g11, g12, g22 = [t.numpy() for t in metric(phit, zt)]
            kap = kfun(phit, zt).numpy()
            wgt = (dp / 2) * (dz / 2)
            c = (sg * kap * wgt)[:, None, None]
            Ke += c * (g11[:, None, None] * dNx[None, :, None] * dNx[None, None, :]
                       + g12[:, None, None] * (dNx[None, :, None] * dNy[None, None, :] + dNy[None, :, None] * dNx[None, None, :])
                       + g22[:, None, None] * dNy[None, :, None] * dNy[None, None, :])
            Fe += (sg * QSRC * wgt)[:, None] * N[None, :]
    Kc = sp.coo_matrix((Ke.ravel(), (np.repeat(nodes, 4, 1).ravel(), np.tile(nodes, (1, 4)).ravel())), shape=(ndof, ndof)).tocsr()
    np.add.at(f, nodes.ravel(), Fe.ravel())
    ii, jj = np.meshgrid(np.arange(nphi + 1), np.arange(nz + 1), indexing='ij')
    bd = ((ii == 0) | (ii == nphi) | (jj == 0) | (jj == nz)).ravel()
    free = ~bd
    c = np.zeros(ndof); c[free] = spl.spsolve(Kc[free][:, free].tocsc(), f[free])
    cg = c.reshape(nphi + 1, nz + 1)
    return pe.numpy(), ze.numpy(), cg

def interp(pe, ze, cg, phi, z):
    from scipy.interpolate import RegularGridInterpolator
    return RegularGridInterpolator((pe, ze), cg)(np.stack([phi, z], 1))

class CNet(nn.Module):
    def __init__(s):
        super().__init__(); torch.manual_seed(5)
        s.f = nn.Sequential(nn.Linear(2, 40), nn.Tanh(), nn.Linear(40, 40), nn.Tanh(), nn.Linear(40, 40), nn.Tanh(), nn.Linear(40, 1))
    def forward(s, phi, z):
        a, b = phi / PHI0, z / Z0
        return 50 * (1 - a ** 2) * (1 - b ** 2) * s.f(torch.stack([a, b], 1))[:, 0]

def train_moisture(kfun, n=4000, adam=2500, lb=600, seed=3):
    net = CNet()
    s = sobol(n, 2, seed)
    phi = ((s[:, 0] * 2 - 1) * PHI0).requires_grad_(True); z = ((s[:, 1] * 2 - 1) * Z0).requires_grad_(True)
    sg, g11, g12, g22 = metric(phi.detach(), z.detach()); kap = kfun(phi.detach(), z.detach())
    wq = 2 * PHI0 * 2 * Z0 / n
    def loss():
        c = net(phi, z)
        cp = torch.autograd.grad(c.sum(), phi, create_graph=True)[0]; cz = torch.autograd.grad(c.sum(), z, create_graph=True)[0]
        e = 0.5 * kap * (g11 * cp ** 2 + 2 * g12 * cp * cz + g22 * cz ** 2) - QSRC * c
        return (e * sg).sum() * wq
    opt = torch.optim.Adam(net.parameters(), lr=2e-3)
    for i in range(adam):
        opt.zero_grad(); l = loss(); l.backward(); opt.step()
    o2 = torch.optim.LBFGS(net.parameters(), max_iter=lb, history_size=50, line_search_fn='strong_wolfe', tolerance_grad=1e-12, tolerance_change=1e-16)
    def cl():
        o2.zero_grad(); l = loss(); l.backward(); return l
    o2.step(cl)
    return net

if __name__ == '__main__':
    path = sys.argv[1]
    sep, skin, sep1, skin1, ck = load(path)
    r = fields(sep, skin, sep1, skin1)
    res = dict(mechanics=summary(r), E1=ck['E1'], E2=ck['E2'])
    s1 = load(sys.argv[2]); res['mechanics_seed1'] = summary(fields(*s1[:4]))
    print(json.dumps(res['mechanics'], indent=1))
    # moisture
    kfun = lambda phi, z: kappa(pressure_at(sep, skin, phi, z))
    k_free = lambda phi, z: torch.ones_like(phi)
    t0 = time.time()
    pe, ze, c_fem = fem_reference(kfun); _, _, c_free = fem_reference(k_free)
    net = train_moisture(kfun)
    ph, zz = torch.meshgrid(torch.tensor(pe), torch.tensor(ze), indexing='ij')
    with torch.no_grad(): c_pinn = net(ph.reshape(-1), zz.reshape(-1)).reshape(ph.shape).numpy()
    sgm = metric(ph.reshape(-1), zz.reshape(-1))[0].reshape(ph.shape).numpy()
    dphi, dz = pe[1] - pe[0], ze[1] - ze[0]
    acc = lambda c: (c * sgm).sum() * dphi * dz
    res['moisture'] = dict(rel_L2_pinn_vs_fem=float(np.linalg.norm(c_pinn - c_fem) / np.linalg.norm(c_fem)),
        peak_c_contact_fem=float(c_fem.max()), peak_c_free_fem=float(c_free.max()), peak_c_pinn=float(c_pinn.max()),
        accum_ratio_contact_over_free_fem=float(acc(c_fem) / acc(c_free)), accum_ratio_pinn=float(acc(c_pinn) / acc(c_free)),
        centre_kappa_mean=float(kfun(torch.zeros(1), torch.zeros(1))[0]), time_s=time.time() - t0,
        params=dict(h0=H0, hmin=HMIN, p0_MPa=P0, q=QSRC))
    print(json.dumps(res['moisture'], indent=1))
    np.savez(OUT + '/baseline_fields.npz', **{k: v.numpy() for k, v in r.items() if torch.is_tensor(v)}, c_pinn=c_pinn, c_fem=c_fem, c_free=c_free, pe=pe, ze=ze)
    json.dump(res, open(OUT + '/baseline_results.json', 'w'), indent=1)
