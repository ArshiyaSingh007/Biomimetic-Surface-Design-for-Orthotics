"""Compare flat, A, B, C: table + figures.  usage: compare.py runs"""
import sys, json, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
for f in font_manager.findSystemFonts():
    if 'Carlito' in f: font_manager.fontManager.addfont(f)
plt.rcParams.update({'font.family': 'Carlito', 'font.size': 13, 'axes.spines.top': False, 'axes.spines.right': False})
NAVY, GOLD, ORANGE, INK, GREY = '#2A528B', '#A8790E', '#E8871E', '#1B1B1B', '#8C8C8C'
SEQ = LinearSegmentedColormap.from_list('seq', ['#ffffff', '#cce3fd', '#9dc8f7', '#6aabf1', '#338ced', '#2370cd', '#1757ac', '#0e3d7e'])
R = sys.argv[1]
names = dict(flat='Flat silicone', A='A · Segmented slots,\nslide across', B='B · Continuous channels,\nslide across', C='C · Segmented slots,\nslide along')
D = {k: json.load(open(f'{R}/{k}_metrics.json')) for k in ['flat', 'A', 'B', 'C']}
F = D['flat']
rows = []
for k in ['flat', 'A', 'B', 'C']:
    m, mo, st = D[k]['mech'], D[k]['moisture'], D[k]['stress_kPa']
    rows.append(dict(design=k, sweat_um=mo['w_mean_um'], sweat_vs_flat=mo['w_mean_um'] / F['moisture']['w_mean_um'] - 1,
                     drainage=mo['drainage_fraction'], grip_mu=m['mu_eff'], slip_frac=m['slip_frac_of_contact'],
                     p99_kPa=m['p99_p_kPa'], p99_vs_flat=m['p99_p_kPa'] / F['mech']['p99_p_kPa'], peak_kPa=m['peak_p_kPa'],
                     skin_vm_p99=st['skin_vm_p99'], skin_vm_vs_flat=st['skin_vm_p99'] / F['stress_kPa']['skin_vm_p99'],
                     load_balance=m['load_balance'], contact=m['contact_frac'],
                     groove_gap_um=1e3 * m.get('groove_gap_mean_mm', np.nan), groove_open=m.get('groove_open_frac', np.nan)))
json.dump(rows, open(f'{R}/comparison.json', 'w'), indent=1, default=float)
hdr = ['design', 'sweat_um', 'sweat_vs_flat', 'drainage', 'grip_mu', 'slip_frac', 'p99_kPa', 'p99_vs_flat', 'skin_vm_p99', 'skin_vm_vs_flat', 'load_balance', 'contact', 'groove_gap_um', 'groove_open']
print(' '.join(f'{h[:12]:>12}' for h in hdr))
for r in rows: print(' '.join(f'{r[h]:>12}' if isinstance(r[h], str) else f'{r[h]:>12.3f}' for h in hdr))

# sweat-film maps, shared scale, slot outlines
Ms = {k: np.load(f'{R}/{k}_moisture.npz') for k in ['flat', 'A', 'B', 'C']}
vmax = 1e3 * max(M['w'].max() for M in Ms.values())
fig, axs = plt.subplots(1, 4, figsize=(11.5, 5.6), dpi=200, constrained_layout=True)
for ax, k in zip(axs, ['flat', 'A', 'B', 'C']):
    M = Ms[k]; im = ax.pcolormesh(M['x'], M['y'], 1e3 * M['w'].T, cmap=SEQ, vmin=0, vmax=vmax, shading='auto')
    if k != 'flat': ax.contour(M['x'], M['y'], M['h'].T, levels=[0.05], colors=[ORANGE], linewidths=1.8)
    r = [x for x in rows if x['design'] == k][0]
    sub = f"{r['sweat_um']:.0f} µm" + ('' if k == 'flat' else f"  ({100 * r['sweat_vs_flat']:+.0f}%)")
    ax.set_title(f"{names[k]}\n{sub}", fontsize=13, loc='left'); ax.set_aspect('equal'); ax.tick_params(labelsize=10)
    ax.set_xlabel('across (mm)', fontsize=11)
axs[0].set_ylabel('towards the open edge (mm)', fontsize=11)
cb = fig.colorbar(im, ax=axs, shrink=0.8); cb.set_label('sweat film thickness (µm)', fontsize=11)
fig.savefig(f'{R}/sweat_maps_ABC.png', bbox_inches='tight', pad_inches=0.05, transparent=True); plt.close(fig)

# contact pressure in one unit cell (after sliding)
P = {k: np.load(f'{R}/{k}_maps.npz') for k in ['flat', 'A', 'B', 'C']}
vmax = max(np.quantile(P[k]['p'], 0.995) for k in P)
fig, axs = plt.subplots(1, 4, figsize=(11.5, 4.4), dpi=200, constrained_layout=True)
for ax, k in zip(axs, ['flat', 'A', 'B', 'C']):
    im = ax.imshow(P[k]['p'].T, origin='lower', extent=(0, 1.0, 0, 1.5), cmap=SEQ, vmin=0, vmax=vmax)
    if k != 'flat': ax.contour(np.linspace(0, 1, P[k]['H'].shape[0]), np.linspace(0, 1.5, P[k]['H'].shape[1]), P[k]['H'].T, levels=[-0.02], colors=[ORANGE], linewidths=1.2)
    ax.set_title(names[k], fontsize=12, loc='left'); ax.tick_params(labelsize=10); ax.set_xlabel('across (mm)', fontsize=11)
cb = fig.colorbar(im, ax=axs, shrink=0.85); cb.set_label('contact pressure (kPa)', fontsize=11)
fig.savefig(f'{R}/pressure_cells_ABC.png', bbox_inches='tight', pad_inches=0.05, transparent=True); plt.close(fig)
print('figures written')
