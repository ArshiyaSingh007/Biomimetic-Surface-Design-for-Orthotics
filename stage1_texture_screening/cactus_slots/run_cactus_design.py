"""Run one design ('slots' or 'smooth' control).  usage: run_design.py <design> <outdir> [steps1] [steps2]"""
import sys, os, json, time, math, numpy as np, torch
sys.path.insert(0, os.path.dirname(__file__))
import cactus_slots_pinn as C
from cactus_slots_pinn import P, lam_of
torch.set_num_threads(2)
design, out = sys.argv[1], sys.argv[2]
st1 = int(sys.argv[3]) if len(sys.argv) > 3 else 3000
st2 = int(sys.argv[4]) if len(sys.argv) > 4 else 1200
os.makedirs(out, exist_ok=True)
log = open(f"{out}/{design}_train.log", "w")
p = dict(P); d = p['slot_d'] if design == 'slots' else 0.0
M = C.Mech(p, d)
Lm = p['n_tiles']*p['Ly']

# ---------------------------------------------------------------- moisture PINN (energy form, steady)
class WNet(torch.nn.Module):
    def __init__(s, K=4, W=64, D=4):
        super().__init__(); s.K = K
        s.L = torch.nn.ModuleList([torch.nn.Linear(2*K+2*K+1, W)] + [torch.nn.Linear(W, W) for _ in range(D-1)] + [torch.nn.Linear(W, 1)])
    def forward(s, x, y):
        k = torch.arange(1, s.K+1, dtype=C.dt)
        ax, ay = 2*math.pi*x[:,None]*k/p['Lx'], 2*math.pi*y[:,None]*k/p['Ly']
        f = torch.cat([ax.sin(), ax.cos(), ay.sin(), ay.cos(), (y/Lm)[:,None]], 1)
        for l in s.L[:-1]: f = torch.tanh(l(f))
        return 0.02*s.L[-1](f)[:,0]*4*y*(Lm-y)/Lm**2     # hard w=0 at y=0, Lm (open ends)

@torch.no_grad()
def hfield(x, y):
    gap, _, _ = M.pc(x, torch.remainder(y, p['Ly']))
    return torch.clamp(gap, min=p['h0'])
def Mob(h): return p['D0']*(h/p['h_ref'])**3 + p['D_f']
def ke(h): return p['ke0']*h/(h+p['h_e'])

MSTEPS = int(sys.argv[5]) if len(sys.argv) > 5 else 2500
def train_moist(steps=None):
    steps = steps or MSTEPS
    net = WNet(); opt = torch.optim.Adam(net.parameters(), lr=2e-3)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=1e-4); hist = []
    for it in range(steps):
        x, y = torch.rand(6000)*p['Lx'], torch.rand(6000)*Lm
        h = hfield(x, y); y.requires_grad_(True)
        w = net(x, y); gy = torch.autograd.grad(w.sum(), y, create_graph=True)[0]
        x2 = x.clone().requires_grad_(True); w2 = net(x2, y.detach()); gx = torch.autograd.grad(w2.sum(), x2, create_graph=True)[0]
        e = (0.5*Mob(h)*(gx**2+gy**2) + 0.5*ke(h)*w**2 - p['S']*w).mean()*p['Lx']*Lm
        opt.zero_grad(); (e*1e3).backward(); opt.step(); sch.step()
        if it % 100 == 0:
            hist.append(dict(it=it, energy=e.item())); print(f"  moist it {it} E={e.item():.6e}", file=log, flush=True)
    return net, hist

def fv_reference(nx=64, ny_per=100):
    """independent finite-volume solve of the same steady problem (validation of the PINN)."""
    import scipy.sparse as sp, scipy.sparse.linalg as sl
    ny = ny_per*p['n_tiles']; dx, dy = p['Lx']/nx, Lm/ny
    xs = (torch.arange(nx)+0.5)*dx; ys = (torch.arange(ny)+0.5)*dy
    X, Y = torch.meshgrid(xs, ys, indexing='ij'); h = hfield(X.reshape(-1), Y.reshape(-1)).reshape(nx, ny)
    Mm = Mob(h).numpy().astype(np.float64); K = ke(h).numpy().astype(np.float64)
    idx = lambda i, j: (i % nx)*ny + j
    A = sp.lil_matrix((nx*ny, nx*ny)); b = np.full(nx*ny, p['S']*dx*dy)
    for i in range(nx):
        for j in range(ny):
            r = idx(i, j); A[r, r] += K[i, j]*dx*dy
            ie = (i+1) % nx; m = 2*Mm[i, j]*Mm[ie, j]/(Mm[i, j]+Mm[ie, j])*dy/dx
            A[r, r] += m; A[r, idx(ie, j)] -= m; iw = (i-1) % nx; m = 2*Mm[i, j]*Mm[iw, j]/(Mm[i, j]+Mm[iw, j])*dy/dx
            A[r, r] += m; A[r, idx(iw, j)] -= m
            if j+1 < ny:
                m = 2*Mm[i, j]*Mm[i, j+1]/(Mm[i, j]+Mm[i, j+1])*dx/dy; A[r, r] += m; A[r, idx(i, j+1)] -= m
            else: A[r, r] += 2*Mm[i, j]*dx/dy
            if j > 0:
                m = 2*Mm[i, j]*Mm[i, j-1]/(Mm[i, j]+Mm[i, j-1])*dx/dy; A[r, r] += m; A[r, idx(i, j-1)] -= m
            else: A[r, r] += 2*Mm[i, j]*dx/dy
    w = sl.spsolve(A.tocsr(), b).reshape(nx, ny)
    return xs.numpy(), ys.numpy(), w

# ---------------------------------------------------------------- stage 1: dry mechanics
dry_theta = lambda x, y: torch.zeros_like(x)
print("stage 1 mechanics (dry)", file=log, flush=True)
hist1 = C.train_mech(M, dry_theta, steps=st1, log=log)
torch.save(dict(ns=M.ns.state_dict(), nk=M.nk.state_dict()), f"{out}/{design}_ckpt_dry.pt")
# ---------------------------------------------------------------- moisture round 1
print("moisture 1", file=log, flush=True)
wnet, mh1 = train_moist()
def theta_of(x, y):
    with torch.no_grad():
        w = wnet(x, torch.remainder(y, p['Ly']) + p['Ly'])    # evaluate in the middle tile
        return torch.clamp(w/(w+p['w_half']), 0, 1)
# ---------------------------------------------------------------- stage 2: wet mechanics (mu lowered by sweat), then moisture again
snap_dry = dict(mech_state=None)
def mech_metrics(theta_fn, n=120000):
    x, y = torch.rand(n)*p['Lx'], torch.rand(n)*p['Ly']
    with torch.no_grad():
        gap, pr, dut = M.pc(x, y)
        th = theta_fn(x, y); c = torch.clamp(pr/(0.02*p['p0']), 0, 1)
        fmax = p['mu_c']*(1-p['alpha_mu']*th)*pr + p['tau_a']*(1-p['alpha_a']*th)*c
        tau = fmax[:, None]*dut/torch.sqrt((dut**2).sum(1, keepdim=True)+4e-6)
    A = 1.0
    N = pr.mean().item(); Tx = tau[:, 0].mean().item()
    return dict(mu_eff=Tx/N, peak_p=pr.max().item(), p99=torch.quantile(pr, 0.99).item(), p999=torch.quantile(pr, 0.999).item(),
                contact_frac=(pr > 0.05*p['p0']).float().mean().item(), A_real_c=c.mean().item(), mean_p=N,
                load_balance=N/p['p0'], slip_mean=dut[:, 0].mean().item())
m_dry = mech_metrics(dry_theta)
mu_dry_state = {k: v.clone() for k, v in M.ns.state_dict().items()}
print("stage 2 mechanics (wet mu)", file=log, flush=True)
hist2 = C.train_mech(M, theta_of, steps=st2, log=log)
m_wet = mech_metrics(theta_of)
print("moisture 2", file=log, flush=True)
wnet, mh2 = train_moist()
m_wet2 = mech_metrics(theta_of)

# ---------------------------------------------------------------- moisture metrics + FV validation
xs, ys, wfv = fv_reference()
Xg, Yg = torch.meshgrid(torch.tensor(xs, dtype=C.dt), torch.tensor(ys, dtype=C.dt), indexing='ij')
with torch.no_grad(): wp = wnet(Xg.reshape(-1), Yg.reshape(-1)).reshape(Xg.shape).numpy()
rel_err = float(np.linalg.norm(wp-wfv)/np.linalg.norm(wfv))
Hg = hfield(Xg.reshape(-1), Yg.reshape(-1)).reshape(Xg.shape).numpy()
Kg, Mg = ke(torch.tensor(Hg)).numpy(), Mob(torch.tensor(Hg)).numpy()
dy = ys[1]-ys[0]; dx = xs[1]-xs[0]
Amoist = p['Lx']*Lm
w_mean_fv, w_mean_p = wfv.mean(), wp.mean()
evap_rate = (Kg*wp).mean()                      # mm/s per area
sweat_in = p['S']
drain_frac = max(0.0, 1.0 - evap_rate/sweat_in)
contact_mask = (Hg <= 2*p['h0'])
moist = dict(w_mean=float(w_mean_p), w_mean_fv=float(w_mean_fv), w_max=float(wp.max()), w_under_contact=float(wp[contact_mask].mean()) if contact_mask.any() else float('nan'),
             w_in_slots=float(wp[~contact_mask].mean()) if (~contact_mask).any() else float('nan'),
             theta_mean=float((wp/(wp+p['w_half'])).mean()), drainage_fraction=drain_frac, drainage_rate=drain_frac*sweat_in,
             evaporation_rate=float(evap_rate), sweat_source=sweat_in, pinn_vs_fv_rel_L2=rel_err, contact_area_frac_grid=float(contact_mask.mean()))
res = dict(design=design, params=p | dict(slot_d_used=d), dry=m_dry, wet_round1=m_wet, wet_final=m_wet2, moisture=moist)
torch.save(dict(ns=M.ns.state_dict(), nk=M.nk.state_dict(), wnet=wnet.state_dict()), f"{out}/{design}_weights.pt")
json.dump(res, open(f"{out}/{design}_metrics.json", "w"), indent=1, default=float)
json.dump(dict(mech_stage1=hist1, mech_stage2=hist2, moist1=mh1, moist2=mh2), open(f"{out}/{design}_loss_history.json", "w"), default=float)
np.savez_compressed(f"{out}/{design}_moisture_grid.npz", x=xs, y=ys, w_pinn=wp, w_fv=wfv, h=Hg)
print("done", json.dumps(res["wet_final"], default=float), json.dumps(moist, default=float), file=log, flush=True)
