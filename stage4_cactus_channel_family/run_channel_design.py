"""Three cactus-family slot designs + flat control on the cactus-v2 engine (dry squeeze + 1 mm slide, then FV sweat film).
usage: run_slots.py <flat|A|B|C> <outdir> [steps] [threads]
  A  segmented slots 0.30 x 1.20 mm, skin slides ACROSS them (the cactus v2 design)
  B  continuous channels running to the open ends, width chosen for the same open area as A, slide across
  C  segmented slots as A, skin slides ALONG them
"""
import sys, os, json, time, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
design, out = sys.argv[1], sys.argv[2]
steps = int(sys.argv[3]) if len(sys.argv) > 3 else 6000
torch.set_num_threads(int(sys.argv[4]) if len(sys.argv) > 4 else 1)
import cactus_channel_pinn as C, sweat_film_fv as FV
from cactus_channel_pinn import P, lam_of
p = dict(P)
open_area_A = p['slot_w'] * p['slot_l'] - (4 - np.pi) * p['plan_fillet'] ** 2
cfg = dict(flat=dict(d=0.0), A=dict(d=p['slot_d'], kind='seg', slide_dir='x'),
           B=dict(d=p['slot_d'], kind='cont', cont_w=open_area_A / p['Ly'], slide_dir='x'),
           C=dict(d=p['slot_d'], kind='seg', slide_dir='y'))[design]
p.update({k: v for k, v in cfg.items() if k != 'd'})
os.makedirs(out, exist_ok=True); log = open(f"{out}/{design}_train.log", "w")
torch.manual_seed(0); np.random.seed(0)
M = C.Mech(p, cfg['d']); T0 = time.time()
k_sl = 1 if p.get('slide_dir', 'x') == 'y' else 0

def cauchy_vm(fun, x, y, z, mu, nu):
    X = torch.stack([x, y, z], 1).requires_grad_(True); u = fun(X[:, 0], X[:, 1], X[:, 2])
    G = torch.stack([torch.autograd.grad(u[:, i].sum(), X, retain_graph=True)[0] for i in range(3)], 1)
    F = (G + torch.eye(3)).detach(); J = torch.det(F); lam = lam_of(mu, nu); I = torch.eye(3)
    B = F @ F.transpose(1, 2); s = (mu / J)[:, None, None] * (B - I) + (lam * torch.log(J) / J)[:, None, None] * I
    dev = s - (s.diagonal(dim1=1, dim2=2).sum(1) / 3)[:, None, None] * I
    return torch.sqrt(1.5 * (dev ** 2).sum((1, 2))).detach()

@torch.no_grad()
def metrics(M, n=200000):
    torch.manual_seed(123)
    x, y = torch.rand(n) * p['Lx'], torch.rand(n) * p['Ly']
    gap, pr, dut = M.pc(x, y)
    fmax = p['mu_c'] * pr; slipmag = torch.sqrt((dut ** 2).sum(1))
    tau = fmax * dut[:, k_sl] / torch.sqrt(slipmag ** 2 + 4e-6)
    cm = pr > 0.05 * p['p0']; H = M.g.H(x, y); groove = H < -0.5 * cfg['d'] if cfg['d'] else torch.zeros_like(cm)
    r = dict(mu_eff=float(tau.mean() / pr.mean()), peak_p_kPa=float(pr.max() * 1e3), p99_p_kPa=float(torch.quantile(pr, .99) * 1e3),
             mean_p_kPa=float(pr.mean() * 1e3), contact_frac=float(cm.float().mean()), load_balance=float(pr.mean() / p['p0']),
             slip_frac_of_contact=float(((slipmag > 0.01) & cm).float().sum() / cm.float().sum()),
             land_frac=float((H > -1e-3).float().mean()))
    if groove.any():
        r.update(groove_gap_mean_mm=float(gap[groove].mean()), groove_open_frac=float((gap[groove] > 0.02).float().mean()))
    return r

zero = lambda x, y: torch.zeros_like(x)
res = dict(design=design, cfg={k: (float(v) if isinstance(v, (float, np.floating)) else v) for k, v in cfg.items()}, steps=steps)
hist = C.train_mech(M, zero, 'none', steps=steps, log=log, tag='dry', squeeze=int(0.25 * steps), ramp=int(0.4 * steps))
torch.save(dict(ns=M.ns.state_dict(), nk=M.nk.state_dict(), cfg=cfg), f"{out}/{design}_weights.pt")
res['mech'] = metrics(M); res['time_s'] = time.time() - T0
xs_, ys_, w, h = FV.solve(M, p); res['moisture'] = FV.summary(w, h, p)
np.savez_compressed(f"{out}/{design}_moisture.npz", x=xs_, y=ys_, w=w, h=h)
torch.manual_seed(7); (xs, ys, zs, ws), (xk, yk, zk, wk) = M.sample(30000)
vk = cauchy_vm(M.uk, xk, yk, zk, p['mu_skin'], p['nu_skin']); vs = cauchy_vm(M.us, xs, ys, zs, p['mu_sil'], p['nu_sil'])
res['stress_kPa'] = dict(skin_vm_p99=float(torch.quantile(vk, .99) * 1e3), skin_vm_max=float(vk.max() * 1e3), sil_vm_p99=float(torch.quantile(vs, .99) * 1e3))
# surface maps for figures (one unit cell)
nx, ny = 80, 120
X, Y = torch.meshgrid(torch.linspace(0, p['Lx'], nx), torch.linspace(0, p['Ly'], ny), indexing='ij')
with torch.no_grad():
    gap, pr, _ = M.pc(X.reshape(-1), Y.reshape(-1)); Hm = M.g.H(X.reshape(-1), Y.reshape(-1))
np.savez_compressed(f"{out}/{design}_maps.npz", p=(pr * 1e3).reshape(nx, ny).numpy(), gap=gap.reshape(nx, ny).numpy(), H=Hm.reshape(nx, ny).numpy())
json.dump(res, open(f"{out}/{design}_metrics.json", "w"), indent=1, default=float)
json.dump(hist, open(f"{out}/{design}_loss_history.json", "w"), default=float)
print(json.dumps(res, indent=1, default=float), file=log, flush=True); print('done', time.time() - T0, file=log, flush=True)
