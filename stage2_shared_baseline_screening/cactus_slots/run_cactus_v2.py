"""usage: run_v2.py <flat|slots> <outdir> [dry_steps] [wet_steps]
Stage A dry mechanics -> FV moisture (dry gap) -> for branch in (falling, rising): wet mechanics warm-started from dry
(mu(theta), theta from FV) -> FV moisture again on the wet gap -> metrics (friction re-evaluated with the final theta)."""
import sys, os, json, copy, time, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cactus_slots_pinn_v2 as C, sweat_film_fv as FV
from cactus_slots_pinn_v2 import P, mfac
design, out = sys.argv[1], sys.argv[2]
st1 = int(sys.argv[3]) if len(sys.argv) > 3 else 3000
st2 = int(sys.argv[4]) if len(sys.argv) > 4 else 1200
torch.set_num_threads(int(os.environ.get('NT', 2)))
os.makedirs(out, exist_ok=True); log = open(f"{out}/{design}_train.log", "a")
p = dict(P); d = p['slot_d'] if design == 'slots' else 0.0
M = C.Mech(p, d); T0 = time.time()

@torch.no_grad()
def metrics(M, theta_fn, branch, n=200000):
    torch.manual_seed(123)
    x, y = torch.rand(n)*p['Lx'], torch.rand(n)*p['Ly']
    gap, pr, dut = M.pc(x, y); th = theta_fn(x, y); c = torch.clamp(pr/(0.02*p['p0']), 0, 1)
    mu = p['mu_c']*mfac(th, branch, p); fmax = mu*pr
    slipmag = torch.sqrt((dut**2).sum(1)); tau = fmax*dut[:, 0]/torch.sqrt(slipmag**2+4e-6)
    cm = pr > 0.05*p['p0']
    return dict(mu_eff=float(tau.mean()/pr.mean()), mu_local_mean=float((mu*pr).sum()/pr.sum()), peak_p_kPa=float(pr.max()*1e3),
                p99_p_kPa=float(torch.quantile(pr, .99)*1e3), p999_p_kPa=float(torch.quantile(pr, .999)*1e3), mean_p_kPa=float(pr.mean()*1e3),
                contact_frac=float(cm.float().mean()), load_balance=float(pr.mean()/p['p0']),
                slip_frac_of_contact=float(((slipmag > 0.01) & cm).float().sum()/cm.float().sum()),
                traction_saturation=float((tau.abs()[cm]/fmax[cm].clamp(min=1e-9)).mean()), slip_mean_mm=float(dut[:, 0].mean()))

zero = lambda x, y: torch.zeros_like(x)
res = dict(design=design, params=p | dict(slot_d_used=d, dry_steps=st1, wet_steps=st2))
print("stage A dry", file=log, flush=True)
h1 = C.train_mech(M, zero, 'none', steps=st1, log=log, tag='dry', squeeze=int(0.25*st1), ramp=int(0.4*st1))
torch.save(dict(ns=M.ns.state_dict(), nk=M.nk.state_dict()), f"{out}/{design}_weights_dry.pt")
res['dry'] = metrics(M, zero, 'none'); res['time_dry_s'] = time.time()-T0
xs, ys, w0, hg0 = FV.solve(M, p); res['moisture_dry_gap'] = FV.summary(w0, hg0, p)
np.savez_compressed(f"{out}/{design}_moisture_dry.npz", x=xs, y=ys, w=w0, h=hg0)
hist = dict(dry=h1)
for br in ['falling', 'rising']:
    Mb = copy.deepcopy(M); th_fn = FV.theta_fn_from(w0, p)
    print(f"stage B wet {br}", file=log, flush=True)
    hist[br] = C.train_mech(Mb, th_fn, br, steps=st2, log=log, tag=br, lr=1e-3)
    xs, ys, w1, hg1 = FV.solve(Mb, p); th1 = FV.theta_fn_from(w1, p)   # moisture on the wet gap, friction re-evaluated with it
    res[br] = dict(mech=metrics(Mb, th1, br), mech_first_pass_theta=metrics(Mb, th_fn, br), moisture=FV.summary(w1, hg1, p))
    torch.save(dict(ns=Mb.ns.state_dict(), nk=Mb.nk.state_dict()), f"{out}/{design}_weights_{br}.pt")
    np.savez_compressed(f"{out}/{design}_moisture_{br}.npz", x=xs, y=ys, w=w1, h=hg1)
    res[f'time_{br}_s'] = time.time()-T0
json.dump(res, open(f"{out}/{design}_metrics.json", "w"), indent=1, default=float)
json.dump(hist, open(f"{out}/{design}_loss_history.json", "w"), default=float)
print("done", time.time()-T0, file=log, flush=True)
