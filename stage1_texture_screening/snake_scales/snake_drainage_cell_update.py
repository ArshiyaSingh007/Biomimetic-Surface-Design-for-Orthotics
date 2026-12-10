"""Re-solve the two drainage cell problems with a stronger PINN (full-grid quadrature) and cross-check against periodic finite volumes.
Updates tex_moisture.json (drain metrics use the finite-volume value, PINN value kept as an energy upper bound)."""
import sys; import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from snake_sweat_model import *
torch.set_num_threads(4)
R = '/mnt/project-files/textures/snakeskin/results'
P, gn, lam = load_gap('tex', R); heff = np.maximum(gn, M['hmin']); kap = heff ** 3 / (12 * M['eta']); kapt = torch.tensor(kap)
n = 96; xs = (torch.arange(n) + .5) / n * P['Lx']; ys = (torch.arange(n) + .5) / n * P['Ly']
X, Y = torch.meshgrid(xs, ys, indexing='ij'); X = X.reshape(-1).requires_grad_(True); Y = Y.reshape(-1).requires_grad_(True)
k = interp_periodic(kapt, X.detach(), Y.detach(), P)
res = json.load(open(f'{R}/tex_moisture.json')); losses = {}
Qflat = (M['hmin'] ** 3 / (12 * M['eta'])) * M['G'] * 1e6
for d, name in ((0, 'x_axis'), (1, 'y_circ')):
    net = Net2D(P, K=6, w=64, d=3)
    def loss():
        ph = net(X, Y); gx, gy = torch.autograd.grad(ph.sum(), (X, Y), create_graph=True)
        return 0.5 * (k * ((gx + (d == 0)) ** 2 + (gy + (d == 1)) ** 2)).mean() / kap.mean()
    h = train(loss, net, adam=3000, lb=3000); losses[name] = np.array(h)
    kp = 2 * h[-1] * kap.mean().item(); _, kf = fd_cell(kap, P, d)
    res['cell_check'][name] = dict(keff_pinn=kp, keff_fd=kf, pinn_over_fd=kp / kf)
    res[f'Q_drain_{name}_um2_s'] = kf * M['G'] * 1e6; res[f'drain_gain_{name}'] = res[f'Q_drain_{name}_um2_s'] / Qflat
    res[f'Q_drain_{name}_pinn_um2_s'] = kp * M['G'] * 1e6
res['note_cell'] = 'drain metrics use the periodic finite-volume cell solution; the PINN energy is an upper bound (keff_pinn>=keff_fd) and is reported in cell_check'
json.dump(res, open(f'{R}/tex_moisture.json', 'w'), indent=1, default=float)
np.savez(f'{R}/tex_cell_losses.npz', **losses); print(json.dumps(res['cell_check'], indent=1)); print({a: res[a] for a in res if 'drain_gain' in a})
