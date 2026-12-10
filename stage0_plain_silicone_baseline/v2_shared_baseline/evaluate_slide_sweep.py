import sys, json, glob, torch
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from postprocess_baseline import *
W = '/mnt/project-files/v2/baseline'
rows = []
files = {1.0: f'{W}/run2_s0.pt'}
for f in glob.glob(f'{W}/sweep/slide_*_s0.pt'): k = f.split('slide_')[1].rsplit('_s0',1)[0]; files[k] = f
for k in sorted(files, key=lambda x: (float(x.split('_')[0]) if isinstance(x,str) else x, str(x))):
    S = float(k.split('_')[0]) if isinstance(k,str) else k
    import postprocess_baseline as post, baseline_pinn_model as model
    model.S_SL = S; post.S_SL = S
    sep, skin, sep1, skin1, ck = load(files[k])
    r = fields(sep, skin, sep1, skin1, 64, 64)
    m = summary(r); m['slide_mm'] = S; m['run'] = str(k); rows.append(m)
    print(f"S={S:4.1f} Fn={m['F_normal_per_pad_N']:.2f} Ft={m['F_tangential_per_pad_N']:.2f} Ft/Fn={m['F_ratio_eff_mu']:.3f} slipA={m['slip_area_fraction']:.2f} maxslip={m['max_slip_mm']:.2f}")
json.dump(rows, open(f'{W}/sweep/sweep_results.json', 'w'), indent=1)
