import sys, time, copy, json, torch
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from baseline_pinn_model import *
torch.set_num_threads(2)
seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
out = sys.argv[2] if len(sys.argv) > 2 else f'/mnt/project-files/v2/baseline/code/run_s{seed}.pt'
ADAM, LB = (int(sys.argv[3]), int(sys.argv[4])) if len(sys.argv) > 4 else (1500, 400)

NS, NK, NC = 6000, 4000, 2000
def draw(k):
    global Xs, ws, qk, phi_c, z_c, wc
    Xs, ws = sep_points(NS, 1000 * seed + k)
    qk = skin_points(NK, 1000 * seed + k + 500)
    sc = sobol(NC, 2, 1000 * seed + k + 900)
    phi_c, z_c = (sc[:, 0] * 2 - 1) * PHI0, (sc[:, 1] * 2 - 1) * Z0
    wc = 2 * PHI0 * 2 * Z0 / NC
draw(0)
ubc1 = torch.tensor([-D_SQ, 0., 0.])
ubc2 = torch.tensor([-D_SQ, 0., S_SL])

def fit(params, loss_fn, tag):
    opt = torch.optim.Adam(params, lr=2e-3)
    t0 = time.time()
    for i in range(ADAM):
        if i % 5 == 0: draw(i + 1)
        opt.zero_grad(); l = loss_fn(); l.backward(); opt.step()
        if i % 250 == 0: print(tag, 'adam', i, f'{l.item():.5f}', f'{time.time()-t0:.0f}s', flush=True)
    draw(99999)
    lb = torch.optim.LBFGS(params, lr=1, max_iter=LB, history_size=50, line_search_fn='strong_wolfe',
                           tolerance_grad=1e-10, tolerance_change=1e-14)
    def closure():
        lb.zero_grad(); l = loss_fn(); l.backward(); return l
    lb.step(closure)
    l = loss_fn().item(); print(tag, 'final', f'{l:.6f}', f'{time.time()-t0:.0f}s', flush=True)
    return l

sep, skin = Net(seed=seed), Net(seed=seed + 100)
def loss1():
    cf = contact_fields(sep, skin, ubc1, phi_c, z_c)
    return E_sep(sep, Xs, ws) + 2 * E_skin(skin, qk, ubc1) + E_contact(cf, wc)
E1 = fit(list(sep.parameters()) + list(skin.parameters()), loss1, 'S1')
sep1, skin1 = copy.deepcopy(sep), copy.deepcopy(skin)
def p_from(sp, kk, ubc, phi, z):
    with torch.no_grad():
        c = contact_fields(sp, kk, ubc, phi, z)
    return {sg: KN * torch.relu(-c[sg]['gap']) for sg in (1, -1)}
pref = (sep1, skin1, ubc1)   # state that supplies the lagged normal pressure
E2 = []
for it in range(2):   # lagged-normal-pressure fixed point for friction
    pr = pref
    def loss2():
        cf = contact_fields(sep, skin, ubc2, phi_c, z_c)
        with torch.no_grad():
            cf1 = contact_fields(sep1, skin1, ubc1, phi_c, z_c)
        p1 = p_from(*pr, phi_c, z_c)
        return (E_sep(sep, Xs, ws) + 2 * E_skin(skin, qk, ubc2) + E_contact(cf, wc)
                + E_fric(cf, cf1, p1, wc))
    E2.append(fit(list(sep.parameters()) + list(skin.parameters()), loss2, f'S2.{it}'))
    pref = (copy.deepcopy(sep), copy.deepcopy(skin), ubc2)
torch.save(dict(sep1=sep1.state_dict(), skin1=skin1.state_dict(), sep=sep.state_dict(), skin=skin.state_dict(),
                E1=E1, E2=E2, seed=seed), out)
print('saved', out)
