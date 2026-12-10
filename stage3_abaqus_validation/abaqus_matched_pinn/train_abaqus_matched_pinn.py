"""Train the Abaqus-matched PINN through the load path.
usage: python train_abq.py <loft linear|parab> <seed> <iters_first> <iters_next> <outdir> [threads]"""
import sys, os, time, copy, json, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import abaqus_matched_pinn_model as M

loft, seed, IT0, IT1, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
torch.set_num_threads(int(sys.argv[6]) if len(sys.argv) > 6 else 1)
M.set_loft(loft)
os.makedirs(out, exist_ok=True)
NS, NK, NC = 6000, 3000, 2000

# load path: (name, ubc, iterations). Squeeze in 2 increments, slide checkpoints at Abaqus inc 5 and 1 mm.
STAGES = [('sq050', [-0.5, 0, 0], IT0), ('sq100', [-1.0, 0, 0], IT1),
          ('sl0675', [-1.0, 0, 0.0675], IT1), ('sl050', [-1.0, 0, 0.5], IT1), ('sl100', [-1.0, 0, 1.0], IT1)]
STOP_AFTER = os.environ.get('STOP_AFTER')

sep, skin = M.Net(seed=seed), M.Net(seed=seed + 100)
prev = None   # (sep, skin, ubc) of the previous converged stage
log = []
for name, ubc_l, iters in STAGES:
    ubc = torch.tensor(ubc_l, dtype=torch.float64)
    opt = torch.optim.Adam(list(sep.parameters()) + list(skin.parameters()), lr=1e-3)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iters, eta_min=2e-5)
    t0 = time.time()
    def draw(k):
        global Xs, ws, qk, Jk, wk, qc, Xc, dAc, wc, rel_prev
        Xs, ws = M.sep_points(NS, 7919 * seed + k)
        qk, Jk, wk = M.skin_points(NK, 7919 * seed + k + 500)
        sc = M.sobol(NC, 2, 7919 * seed + k + 900)
        qc, Xc, dAc = M.surf_samples(2 * sc[:, 0] - 1, 2 * sc[:, 1] - 1)
        wc = 4.0 / NC
        rel_prev = torch.zeros(NC, 3) if prev is None else M.rel_state(*prev, qc, Xc)
    for i in range(iters):
        if i % 5 == 0: draw(1000 * len(log) + i)
        opt.zero_grad()
        l = (M.E_sep(sep, Xs, ws) + M.E_skin(skin, qk, Jk, wk, ubc)
             + M.E_contact_fric(sep, skin, ubc, qc, Xc, dAc, wc, rel_prev))
        l.backward(); opt.step(); sch.step()
        if i % 250 == 0 or i == iters - 1:
            print(name, i, f'{l.item():.6f}', f'{time.time() - t0:.0f}s', flush=True)
    log.append(dict(stage=name, ubc=ubc_l, iters=iters, final_loss=l.item(), seconds=time.time() - t0))
    torch.save(dict(sep=sep.state_dict(), skin=skin.state_dict(), ubc=ubc_l, loft=loft, seed=seed,
                    prev=None if prev is None else dict(sep=prev[0].state_dict(), skin=prev[1].state_dict(), ubc=prev[2].tolist())),
               f'{out}/{name}.pt')
    prev = (copy.deepcopy(sep), copy.deepcopy(skin), ubc.clone())
    json.dump(log, open(f'{out}/log.json', 'w'), indent=1)
    if STOP_AFTER == name: break
print('done')
