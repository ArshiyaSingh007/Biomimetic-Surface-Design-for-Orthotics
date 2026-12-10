import sys, json, itertools; import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, sweat_fv_solver as fv
B0 = fv.BASE; out = {}
D = {n: fv.load(n) for n in ['flat', 'A', 'B', 'C']}
nx, ny = 64, 300; Lx, L = 1.0, 4.5; dx, dy = Lx/nx, L/ny

# 1. exact solution, uniform gap: Mob w'' - k w + S = 0, w(0)=w(L)=0
ex = []
for hval in [0.002, 0.02, 0.1, 0.18]:
    Mob = B0['D0']*(hval/B0['h_ref'])**3 + B0['D_f']; k = B0['ke0']*hval/(hval+B0['h_e']); m = np.sqrt(k/Mob)
    for nyy in [75, 150, 300, 600]:
        yy = (np.arange(nyy)+0.5)*L/nyy
        wex = B0['S']/k*(1 - np.cosh(m*(yy-L/2))/np.cosh(m*L/2))
        wfv = fv.solve_h(np.full((4, nyy), hval), Lx/4, L/nyy, B0)[0]
        ex.append(dict(h_um=hval*1e3, ny=nyy, max_rel_err=float(np.abs(wfv-wex).max()/wex.max()), mean_rel_err=float(abs(wfv.mean()-wex.mean())/wex.mean())))
out['exact_solution'] = ex

# 2. mass balance on the real designs
mb = {}
for n, (h, *_ ) in D.items():
    w, parts = fv.solve_h(h, dx, dy, B0, return_parts=True)
    mb[n] = dict(**parts, imbalance=abs(parts['source']-parts['evaporation']-parts['edge_outflow'])/parts['source'],
                 share_drained_at_edges=parts['edge_outflow']/parts['source'])
out['mass_balance'] = mb

# 3. grid refinement (same geometry, each cell split r x r)
gr = {}
for n, (h, *_ ) in D.items():
    gr[n] = {}
    for r in [1, 2, 4]:
        hr = np.repeat(np.repeat(h, r, 0), r, 1); gr[n][r] = float(fv.solve_h(hr, dx/r, dy/r, B0).mean()*1e3)
out['grid_um'] = gr

def ratios(p, hs=None, tiles=3):
    res = {}
    for n, (h, *_ ) in D.items():
        hh = h if hs is None else hs(h)
        if tiles != 3:                          # re-tile the periodic middle tile to change the drainage length
            t = hh[:, 100:200]; hh = np.tile(t, (1, tiles))
        res[n] = fv.solve_h(hh, dx, L/300, p).mean()
    return {n: res[n]/res['flat'] for n in ['A', 'B', 'C']}

# 4. sweat-rate independence
out['sweat_rate'] = {f'S x{f}': ratios(dict(B0, S=B0['S']*f)) for f in [0.02, 0.1, 1, 3]}

# 5. one-at-a-time sensitivity
sens = {}
for key, vals in dict(D0=[0.2, 0.5, 2, 5, 20], D_f=[0.0005, 0.0015, 0.005, 0.015, 0.05], ke0=[0.0002, 0.0007, 0.002, 0.006, 0.02],
                      h_e=[0.01, 0.025, 0.05, 0.1, 0.2], h_ref=[0.1, 0.25, 0.5]).items():
    sens[key] = {str(v): ratios(dict(B0, **{key: v})) for v in vals}
sens['h0 (gap under contact, um)'] = {str(v*1e3): ratios(dict(B0, h0=v), hs=lambda h, v=v: np.where(h <= 0.00201, v, h)) for v in [0.0005, 0.001, 0.002, 0.005, 0.01]}
sens['drainage length (mm)'] = {str(1.5*t): ratios(B0, tiles=t) for t in [1, 2, 3, 4, 6]}
out['one_at_a_time'] = sens

# 6. joint random sample, every uncertain constant at once (log-uniform)
rng = np.random.default_rng(0); mc = []
for _ in range(300):
    p = dict(B0, D0=10**rng.uniform(np.log10(0.2), np.log10(20)), D_f=10**rng.uniform(np.log10(5e-4), np.log10(5e-2)),
             ke0=10**rng.uniform(np.log10(2e-4), np.log10(2e-2)), h_e=10**rng.uniform(np.log10(0.01), np.log10(0.2)))
    h0 = 10**rng.uniform(np.log10(5e-4), np.log10(1e-2)); t = int(rng.integers(1, 7))
    r = ratios(p, hs=lambda h, v=h0: np.where(h <= 0.00201, v, h), tiles=t); mc.append(dict(r, h0=h0, tiles=t, **{k: p[k] for k in ['D0', 'D_f', 'ke0', 'h_e']}))
red = lambda k: np.array([1-m[k] for m in mc])
out['monte_carlo'] = dict(n=len(mc),
    B_reduction_pct=dict(zip(['p5', 'median', 'p95', 'min', 'max'], [float(100*np.percentile(red('B'), q)) for q in [5, 50, 95, 0, 100]])),
    A_reduction_pct=dict(zip(['p5', 'median', 'p95', 'min', 'max'], [float(100*np.percentile(red('A'), q)) for q in [5, 50, 95, 0, 100]])),
    B_best_fraction=float(np.mean([m['B'] < min(m['A'], m['C']) for m in mc])),
    B_beats_flat_fraction=float(np.mean([m['B'] < 1 for m in mc])),
    A_vs_C_within_5pct=float(np.mean([abs(m['A']-m['C']) < 0.05 for m in mc])))
json.dump(out, open('results/checks.json', 'w'), indent=1); json.dump(mc, open('results/mc_samples.json', 'w'))
print(json.dumps({k: out[k] for k in ['mass_balance', 'grid_um', 'sweat_rate', 'monte_carlo']}, indent=1))
print('exact max rel err (ny=300):', [round(e['max_rel_err'], 5) for e in ex if e['ny'] == 300])
print('exact conv (h=0.02):', [round(e['max_rel_err'], 6) for e in ex if e['h_um'] == 20])
for k, v in sens.items(): print(k, {a: round(1-b['B'], 3) for a, b in v.items()}, ' A:', {a: round(1-b['A'], 3) for a, b in v.items()})
