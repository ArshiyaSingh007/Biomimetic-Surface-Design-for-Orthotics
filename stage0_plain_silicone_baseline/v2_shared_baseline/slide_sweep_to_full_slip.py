"""Gross-slip validation sweep: warm start from the 1 mm shear state, re-solve at slide S.
usage: sweep.py seed S_mm adam_steps [out_dir]"""
import sys, time, copy, json, torch
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from baseline_pinn_model import *
torch.set_num_threads(2)
seed, S, ADAM = int(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3])
W = '/mnt/project-files/v2/baseline'
import os
TAG = os.environ.get('TAG', '')
out = f'{W}/sweep/slide_{S:g}{TAG}_s{seed}.pt'
NS, NK, NC = 6000, 4000, 2000
def draw(k):
    global Xs, ws, qk, phi_c, z_c, wc
    Xs, ws = sep_points(NS, 1000 * seed + k); qk = skin_points(NK, 1000 * seed + k + 500)
    sc = sobol(NC, 2, 1000 * seed + k + 900)
    phi_c, z_c = (sc[:, 0] * 2 - 1) * PHI0, (sc[:, 1] * 2 - 1) * Z0
    wc = 2 * PHI0 * 2 * Z0 / NC
draw(0)
ubc1 = torch.tensor([-D_SQ, 0., 0.]); ubc2 = torch.tensor([-D_SQ, 0., S])
def fit(params, loss_fn, tag):
    opt = torch.optim.Adam(params, lr=5e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, ADAM, eta_min=2e-5)
    t0 = time.time()
    for i in range(ADAM):
        if i % 5 == 0: draw(i + 1)
        opt.zero_grad(); l = loss_fn(); l.backward(); opt.step(); sch.step()
        if i % 250 == 0: print(tag, i, f'{l.item():.5f}', f'{time.time()-t0:.0f}s', flush=True)
    return l.item()
ck = torch.load(os.environ.get('INIT', f'{W}/run2_s{seed}.pt'))
sep, skin, sep1, skin1 = Net(seed=seed), Net(seed=seed + 100), Net(seed=seed), Net(seed=seed + 100)
sep.load_state_dict(ck['sep']); skin.load_state_dict(ck['skin']); sep1.load_state_dict(ck['sep1']); skin1.load_state_dict(ck['skin1'])
def p_from(sp, kk, ubc, phi, z):
    with torch.no_grad(): c = contact_fields(sp, kk, ubc, phi, z)
    return {sg: KN * torch.relu(-c[sg]['gap']) for sg in (1, -1)}
pref = (copy.deepcopy(sep), copy.deepcopy(skin), torch.tensor([-D_SQ, 0., float(ck.get('S', S_SL))]))
E2 = []
for it in range(2):
    pr = pref
    def loss2():
        cf = contact_fields(sep, skin, ubc2, phi_c, z_c)
        with torch.no_grad(): cf1 = contact_fields(sep1, skin1, ubc1, phi_c, z_c)
        p1 = p_from(*pr, phi_c, z_c)
        return (E_sep(sep, Xs, ws) + 2 * E_skin(skin, qk, ubc2) + E_contact(cf, wc) + E_fric(cf, cf1, p1, wc))
    E2.append(fit(list(sep.parameters()) + list(skin.parameters()), loss2, f'S{S:g}.{it}'))
    pref = (copy.deepcopy(sep), copy.deepcopy(skin), ubc2)
torch.save(dict(sep1=ck['sep1'], skin1=ck['skin1'], sep=sep.state_dict(), skin=skin.state_dict(), E1=ck['E1'], E2=E2, seed=seed, S=S), out)
print('saved', out)
