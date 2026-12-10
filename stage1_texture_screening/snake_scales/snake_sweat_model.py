"""Simplified moisture model for ranking (thin-film Reynolds drainage + sweat balance), PINN-solved.
Gap field comes from the preload contact solution. Units: mm, MPa, s."""
import sys, json, math, numpy as np, torch, torch.nn as nn
import scipy.sparse as sp, scipy.sparse.linalg as spl
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from snake_scales_pinn_core import *
torch.set_default_dtype(torch.float64)
M = dict(eta=1e-9, G=2e-4, Ld=5.0, s=1.7e-4, ke=0.02, D=0.01, hmin=1e-3, hc=2e-3, mh=2e-3, wet_a=0.5)

def load_gap(tag, out, ngrid=48):
    P = dict(DEF)
    if tag.startswith('flat'): P['h'] = 0.0
    m = Model(P); st = torch.load(f'{out}/{tag}_preload.pt'); m.load_state_dict(st['model'])
    gx, gy = contact_grid(P, ngrid)
    gn, *_ = gap_state(m, gx, gy, torch.tensor(0.0))
    return P, gn.detach().reshape(ngrid, ngrid).numpy(), st['lam'].reshape(ngrid, ngrid).numpy()

def interp_periodic(F, x, y, P):
    n = F.shape[0]
    fx = x / P['Lx'] * n - 0.5; fy = y / P['Ly'] * n - 0.5
    i0 = torch.floor(fx); j0 = torch.floor(fy); tx = fx - i0; ty = fy - j0
    i0 = i0.long() % n; j0 = j0.long() % n; i1 = (i0 + 1) % n; j1 = (j0 + 1) % n
    return ((1 - tx) * (1 - ty) * F[i0, j0] + tx * (1 - ty) * F[i1, j0] + (1 - tx) * ty * F[i0, j1] + tx * ty * F[i1, j1])

class Net2D(nn.Module):
    def __init__(s, P, K=4, w=48, d=3):
        super().__init__(); s.P = P; s.K = K
        L = [nn.Linear(4 * K, w), nn.Tanh()]
        for _ in range(d - 1): L += [nn.Linear(w, w), nn.Tanh()]
        L += [nn.Linear(w, 1)]; s.net = nn.Sequential(*L)
    def forward(s, x, y): return s.net(feats(x, y, s.P, s.K))[:, 0]

def train(loss_fn, net, adam=1500, lb=400):
    opt = torch.optim.Adam(net.parameters(), lr=3e-3); h = []
    sch = torch.optim.lr_scheduler.ExponentialLR(opt, 0.02 ** (1 / adam))
    for i in range(adam):
        opt.zero_grad(); L = loss_fn(); L.backward(); opt.step(); sch.step(); h.append(L.item())
    o2 = torch.optim.LBFGS(net.parameters(), max_iter=lb, history_size=40, line_search_fn='strong_wolfe', tolerance_grad=1e-14, tolerance_change=1e-16)
    def clo():
        o2.zero_grad(); L = loss_fn(); L.backward(); h.append(L.item()); return L
    o2.step(clo); return h

def fd_cell(kap, P, d):
    """Periodic finite-volume reference for the cell problem div(kap (e_d + grad phi)) = 0."""
    n = kap.shape[0]; dx = P['Lx'] / n; dy = P['Ly'] / n
    idx = np.arange(n * n).reshape(n, n)
    kx = 2 * kap * np.roll(kap, -1, 0) / (kap + np.roll(kap, -1, 0))     # face between (i,j),(i+1,j)
    ky = 2 * kap * np.roll(kap, -1, 1) / (kap + np.roll(kap, -1, 1))
    rows = []; cols = []; vals = []; b = np.zeros(n * n)
    for (kf, sh, ax, hh) in ((kx, -1, 0, dx), (ky, -1, 1, dy)):
        nb = np.roll(idx, sh, ax); w = kf / hh ** 2
        rows += [idx.ravel(), idx.ravel(), nb.ravel(), nb.ravel()]
        cols += [idx.ravel(), nb.ravel(), nb.ravel(), idx.ravel()]
        vals += [w.ravel(), -w.ravel(), w.ravel(), -w.ravel()]
    A = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n * n, n * n))
    # rhs: -(kf_{i+1/2} - kf_{i-1/2})/h for e_d forcing
    kf = kx if d == 0 else ky; hh = dx if d == 0 else dy; ax = d
    b = (kf - np.roll(kf, 1, ax)) / hh
    A = A + sp.eye(n * n) * 1e-12 * A.diagonal().mean()
    phi = spl.spsolve(A.tocsc(), b.ravel()).reshape(n, n)
    g = np.gradient(phi, dx if d == 0 else dy, axis=d) if False else None
    # effective conductivity: mean over faces of kf*(1 + dphi/dh)^2 in e_d direction + transverse part
    dphx = (np.roll(phi, -1, 0) - phi) / dx; dphy = (np.roll(phi, -1, 1) - phi) / dy
    kd = np.mean(kx * (dphx + (d == 0)) ** 2) if d == 0 else None
    k0 = np.mean(kx * (dphx + (1 if d == 0 else 0)) ** 2) + np.mean(ky * (dphy + (1 if d == 1 else 0)) ** 2)
    return phi, k0

def run(tag, out):
    P, gn, lam = load_gap(tag, out); n = gn.shape[0]
    heff = np.maximum(gn, M['hmin'])                                  # mm
    kap = heff ** 3 / (12 * M['eta'])                                  # mm^3/(MPa s)
    kapt = torch.tensor(kap); Lx, Ly = P['Lx'], P['Ly']; res = {}
    # ---- cell problems (PINN energy minimisation) --------------------------------------------------
    gen = torch.Generator().manual_seed(1)
    cell = {}
    for d, name in ((0, 'x_axis'), (1, 'y_circ')):
        net = Net2D(P)
        def loss():
            x = torch.rand(4096, generator=gen) * Lx; y = torch.rand(4096, generator=gen) * Ly
            x.requires_grad_(True); y.requires_grad_(True)
            ph = net(x, y)
            gx_, gy_ = torch.autograd.grad(ph.sum(), (x, y), create_graph=True)
            k = interp_periodic(kapt, x.detach(), y.detach(), P)
            e = ((gx_ + (1.0 if d == 0 else 0.0)) ** 2 + (gy_ + (1.0 if d == 1 else 0.0)) ** 2)
            return 0.5 * (k * e).mean() / kap.mean()
        h = train(loss, net)
        # k_eff by the same functional on a dense fixed grid
        xs = (torch.arange(96) + .5) / 96 * Lx; ys = (torch.arange(96) + .5) / 96 * Ly
        X, Y = torch.meshgrid(xs, ys, indexing='ij'); X = X.reshape(-1).requires_grad_(True); Y = Y.reshape(-1).requires_grad_(True)
        ph = net(X, Y); gx_, gy_ = torch.autograd.grad(ph.sum(), (X, Y))
        k = interp_periodic(kapt, X.detach(), Y.detach(), P)
        keff = (k * ((gx_ + (d == 0)) ** 2 + (gy_ + (d == 1)) ** 2)).mean().item()
        _, kfd = fd_cell(kap, P, d)
        cell[name] = dict(keff_pinn=keff, keff_fd=kfd, loss=h)
        res[f'Q_drain_{name}_um2_s'] = keff * M['G'] * 1e6          # mm^2/s -> um^2... (per unit width) in um^2/s
    Qflat = (M['hmin'] ** 3 / (12 * M['eta'])) * M['G'] * 1e6
    res['Q_flat_ref_um2_s'] = Qflat
    for nme in ('x_axis', 'y_circ'): res[f'drain_gain_{nme}'] = res[f'Q_drain_{nme}_um2_s'] / Qflat
    # ---- sweat balance: -D lap m + k(x,y) m = s ---------------------------------------------------
    hh = torch.tensor(heff); chi = hh / (hh + M['hc'])
    vloc = hh ** 2 / (12 * M['eta']) * M['G']                         # mean film velocity mm/s
    kloc = M['ke'] * chi + vloc / M['Ld']
    net = Net2D(P); sc = M['s'] / kloc.mean().item()
    def lossm():
        x = torch.rand(4096, generator=gen) * Lx; y = torch.rand(4096, generator=gen) * Ly
        x.requires_grad_(True); y.requires_grad_(True)
        mm = net(x, y) * sc
        gx_, gy_ = torch.autograd.grad(mm.sum(), (x, y), create_graph=True)
        k = interp_periodic(kloc, x.detach(), y.detach(), P)
        return ((0.5 * M['D'] * (gx_ ** 2 + gy_ ** 2) + 0.5 * k * mm ** 2 - M['s'] * mm).mean()) / (M['s'] * sc) 
    hm = train(lossm, net, adam=2000, lb=500)
    xs = (torch.arange(n) + .5) / n * Lx; ys = (torch.arange(n) + .5) / n * Ly
    X, Y = torch.meshgrid(xs, ys, indexing='ij'); Xf = X.reshape(-1).clone().requires_grad_(True); Yf = Y.reshape(-1).clone().requires_grad_(True)
    mm = net(Xf, Yf) * sc
    g1x, g1y = torch.autograd.grad(mm.sum(), (Xf, Yf), create_graph=True)
    g2x = torch.autograd.grad(g1x.sum(), Xf, retain_graph=True)[0]; g2y = torch.autograd.grad(g1y.sum(), Yf)[0]
    resid = (-M['D'] * (g2x + g2y) + kloc.reshape(-1) * mm - M['s']).detach().reshape(n, n).numpy()
    mfield = mm.detach().reshape(n, n).numpy()
    # FD reference
    dx = Lx / n; dy = Ly / n; idx = np.arange(n * n).reshape(n, n)
    rows = []; cols = []; vals = []
    for (sh, ax, hh_) in ((1, 0, dx), (-1, 0, dx), (1, 1, dy), (-1, 1, dy)):
        nb = np.roll(idx, sh, ax); w = M['D'] / hh_ ** 2
        rows += [idx.ravel(), idx.ravel()]; cols += [idx.ravel(), nb.ravel()]; vals += [np.full(n * n, w), np.full(n * n, -w)]
    A = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n * n, n * n)) + sp.diags(kloc.reshape(-1).numpy())
    mfd = spl.spsolve(A.tocsc(), np.full(n * n, M['s'])).reshape(n, n)
    open_ = (gn > 5e-4)
    res.update(m_mean_um=1e3 * mfield.mean(), m_p95_um=1e3 * np.percentile(mfield, 95), m_max_um=1e3 * mfield.max(),
               m_fd_mean_um=1e3 * mfd.mean(), m_rel_err_vs_fd=float(np.linalg.norm(mfield - mfd) / np.linalg.norm(mfd)),
               retention_time_s=mfield.mean() / M['s'], saturated_frac=float((mfield > heff).mean()),
               contact_frac=float((~open_).mean()), open_area_mean_gap_um=1e3 * float(gn[open_].mean()) if open_.any() else 0.0,
               evap_loss_frac=float((M['ke'] * chi.numpy() * mfield).mean() / M['s']),
               drain_loss_frac=float(((vloc / M['Ld']).numpy() * mfield).mean() / M['s']))
    mu_field = P['mu_f'] * (1 - M['wet_a'] * mfield / (mfield + M['mh']))
    np.savez(f'{out}/{tag}_moisture.npz', gap=gn, heff=heff, m=mfield, m_fd=mfd, resid=resid, mu_field=mu_field.reshape(-1),
             loss_cell_x=np.array(cell['x_axis']['loss']), loss_cell_y=np.array(cell['y_circ']['loss']), loss_m=np.array(hm))
    res['cell_check'] = {k: dict(keff_pinn=v['keff_pinn'], keff_fd=v['keff_fd']) for k, v in cell.items()}
    res['mu_wet_mean'] = float(mu_field.mean()); res['params'] = M
    json.dump(res, open(f'{out}/{tag}_moisture.json', 'w'), indent=1, default=float)
    print(json.dumps({k: v for k, v in res.items() if k != 'params'}, indent=1, default=float))

if __name__ == '__main__':
    torch.set_num_threads(int(sys.argv[3]) if len(sys.argv) > 3 else 2)
    run(sys.argv[1], sys.argv[2])
