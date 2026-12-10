import sys, time, json, argparse, numpy as np, torch
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from snake_scales_pinn_core import *
ap = argparse.ArgumentParser()
ap.add_argument('--mode', default='preload'); ap.add_argument('--dir', default='against')
ap.add_argument('--tag', default='tex'); ap.add_argument('--flat', action='store_true')
ap.add_argument('--threads', type=int, default=2); ap.add_argument('--out', default='/mnt/project-files/textures/snakeskin/results')
ap.add_argument('--nsteps', type=int, default=9); ap.add_argument('--dU', type=float, default=0.05)
ap.add_argument('--wet', default=''); ap.add_argument('--lb', type=int, default=150); ap.add_argument('--nout', type=int, default=3)
ap.add_argument('--ngrid', type=int, default=48); ap.add_argument('--nv', type=int, default=2500)
a = ap.parse_args()
torch.set_num_threads(a.threads); torch.manual_seed(0)
import os; os.makedirs(a.out, exist_ok=True)
P = dict(DEF)
if a.flat: P['h'] = 0.0
m = Model(P); en = Energy(m, Sampler(P, a.nv), ngrid=a.ngrid); N = a.ngrid ** 2
ck = f'{a.out}/{a.tag}_preload.pt'
def stats(gn, pn, tag):
    c = (gn < 5e-4)   # real contact: normal gap < 0.5 um
    return dict(wt_um=1e3 * m.wt.item(), contact_frac=c.double().mean().item(), peak_p_kPa=1e3 * pn.max().item(),
                mean_pn_kPa=1e3 * pn.mean().item(), min_gap_um=1e3 * gn.min().item())
log = open(f'{a.out}/{a.tag}_{a.mode}_{a.dir}.log', 'a')
def say(*s):
    msg = ' '.join(str(x) for x in s); print(msg, flush=True); log.write(msg + '\n'); log.flush()
muf_dry = torch.full((N,), P['mu_f'])
if a.mode == 'preload':
    lam = torch.zeros(N); Xp = en.gx.clone(); Yp = en.gy.clone(); U = torch.tensor(0.0)
    losses = []
    for li, load in enumerate([0.15, 0.4, 0.7, 1.0]):
        for o in range(a.nout + (1 if load == 1.0 else 0)):
            t0 = time.time()
            h = solve(en, U, load, lam, Xp, Yp, muf_dry, False, adam=(300 if (li == 0 and o == 0) else 0), lbfgs=a.lb)
            losses += h
            L, t, (gn, pn, Xpn, Ypn) = en.total(U, load, lam, Xp, Yp, muf_dry, friction=False)
            lam = pn.detach().clone()
            say(f'load {load} outer {o} loss {L.item():.5e} t={time.time()-t0:.0f}s', json.dumps(stats(gn, pn, '')))
    en.resample()
    L, t, (gn, pn, Xpn, Ypn) = en.total(U, 1.0, lam, Xp, Yp, muf_dry, friction=False)
    torch.save(dict(model=m.state_dict(), lam=lam, Xp=Xpn.detach(), Yp=Ypn.detach(), losses=losses), ck)
    say('preload done', json.dumps(stats(gn, pn, '')))
else:
    st = torch.load(ck); m.load_state_dict(st['model']); lam = st['lam']; Xp = st['Xp']; Yp = st['Yp']
    sgn = 1.0 if a.dir == 'against' else -1.0
    muf = torch.full((N,), P['mu_f'])
    if a.wet:
        w = np.load(a.wet); muf = torch.tensor(w['mu_field'])  # (N,) on same grid
    rec = []; losses = []; U0 = 0.0
    for k in range(1, a.nsteps + 1):
        U = torch.tensor(sgn * k * a.dU)
        for o in range(a.nout):
            t0 = time.time()
            h = solve(en, U, 1.0, lam, Xp, Yp, muf, True, adam=0, lbfgs=a.lb); losses += h
            L, t, (gn, pn, Xpn, Ypn) = en.total(U, 1.0, lam, Xp, Yp, muf, friction=True)
            lam = pn.detach().clone()
        Ut = U.clone().requires_grad_(True)
        L, t, (gn, pn, Xpn, Ypn) = en.total(Ut, 1.0, lam, Xp, Yp, muf, friction=True)
        tau = torch.autograd.grad(L, Ut)[0].item() / 1e3          # MPa  (dPi/dU per area)
        d = Xpn.detach() - Xp; dy = Ypn.detach() - Yp
        sl = torch.sqrt(d ** 2 + dy ** 2 + P['eps'] ** 2)
        tx = (muf * lam * d / sl).detach()
        r = dict(step=k, U_mm=U.item(), tau_kPa=1e3 * tau, mu_eff=tau / P['p0'] * sgn, **stats(gn, pn, ''),
                 mean_tx_kPa=1e3 * tx.mean().item(), loss=L.item())
        rec.append(r); say(json.dumps(r), f't={time.time()-t0:.0f}s')
        np.savez(f'{a.out}/{a.tag}_{a.mode}_{a.dir}_step{k}.npz', gn=gn.detach().numpy(), pn=pn.detach().numpy(),
                 tx=tx.numpy(), dx=d.numpy(), dy=dy.numpy(), gx=en.gx.numpy(), gy=en.gy.numpy(), rec=json.dumps(r))
        Xp = Xpn.detach().clone(); Yp = Ypn.detach().clone()
        torch.save(dict(model=m.state_dict(), lam=lam, Xp=Xp, Yp=Yp), f'{a.out}/{a.tag}_{a.dir}_last.pt')
    json.dump(dict(rec=rec, losses=losses), open(f'{a.out}/{a.tag}_{a.dir}_slide.json', 'w'))
