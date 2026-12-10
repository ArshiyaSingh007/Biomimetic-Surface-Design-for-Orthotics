"""Figures: Abaqus vs Abaqus-matched PINN.  usage: python plots_abq.py <run_linear> <run_parab> <outdir> [stage]"""
import sys, os, json, numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

RL, RP, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
ST = sys.argv[4] if len(sys.argv) > 4 else 'sq100'
os.makedirs(OUT, exist_ok=True)
TXT, TXT2, GRID = '#191919', '#666666', '#e5e5e5'
C_ABQ, C_LIN, C_PAR, C_OLD = '#257de0', '#f47230', '#00b894', '#9c9c9c'
SEQ = LinearSegmentedColormap.from_list('seq', ['#f7f7f7', '#cce3fd', '#9dc8f7', '#6aabf1', '#338ced', '#2370cd', '#1757ac', '#0e3d7e'])
plt.rcParams.update({'font.size': 10, 'text.color': TXT, 'axes.labelcolor': TXT2, 'xtick.color': TXT2, 'ytick.color': TXT2,
                     'axes.edgecolor': GRID, 'axes.spines.top': False, 'axes.spines.right': False})

A = np.load('/home/claude/match/abq/abaqus_maps.npz'); AS = json.load(open('/home/claude/match/abq/abaqus_summary.json'))
ML, MP = np.load(f'{RL}/maps.npz'), np.load(f'{RP}/maps.npz')
PL, PP = json.load(open(f'{RL}/post.json')), json.load(open(f'{RP}/post.json'))
ABQ_KEY = 'P_sq' if ST.startswith('sq') else 'P_sl'
Pa = A[ABQ_KEY]
# orientation of the Abaqus height index is not known: pick the flip that best matches the PINN (linear)
Pl = np.clip(MP[f'{ST}_Pstress'], 0, None)
c0 = np.corrcoef(Pa.ravel(), Pl.ravel())[0, 1]; c1 = np.corrcoef(Pa[:, ::-1].ravel(), Pl.ravel())[0, 1]
FLIP = c1 > c0
Pa_o = Pa[:, ::-1] if FLIP else Pa
json.dump(dict(stage=ST, flip_height_index=bool(FLIP), corr_noflip=c0, corr_flip=c1), open(f'{OUT}/orientation_{ST}.json', 'w'), indent=1)

# ---------- 1. contact pressure maps on the 12 x 9 skin-face node grid ----------
maps = [('Abaqus', Pa_o), ('PINN, straight-loft waist', np.clip(ML[f'{ST}_Pstress'], 0, None)), ('PINN, parabolic waist', np.clip(MP[f'{ST}_Pstress'], 0, None))]
vmax = max(m.max() for _, m in maps)
fig, axs = plt.subplots(1, 3, figsize=(12, 4.8), constrained_layout=True)
y = np.linspace(-8.5, 8.5, 12); z = np.linspace(-6, 6, 9)
for ax, (t, m) in zip(axs, maps):
    im = ax.pcolormesh(y, z, m.T, cmap=SEQ, vmin=0, vmax=vmax, shading='nearest', edgecolors='white', linewidth=1)
    cont = (m > 0.5).mean(); inc = m[m > 0.5]
    ax.set_title(f'{t}\n{inc.mean():.0f} kPa mean, {100*cont:.0f}% of nodes in contact', fontsize=9.5, loc='left')
    ax.set_xlabel('across the pad, y (mm)'); ax.set_aspect('equal')
    for i in range(12):
        for j in range(9):
            if m[i, j] > 0.5:
                ax.text(y[i], z[j], f'{m[i, j]:.0f}', ha='center', va='center', fontsize=6.5,
                        color='white' if m[i, j] > 0.55 * vmax else TXT)
axs[0].set_ylabel('along the height, z (mm)\n(fixed base below, free top above)')
fig.colorbar(im, ax=axs, shrink=0.8, label='contact pressure (kPa)')
fig.suptitle(f'Contact pressure on the skin face, {"end of squeeze (1 mm)" if ST.startswith("sq") else "slide increment 5"}: Abaqus vs matched PINN',
             x=0.01, ha='left', fontsize=12)
fig.savefig(f'{OUT}/pressure_maps_{ST}.png', dpi=160); plt.close(fig)

# ---------- 2. pressure profile along the height, centre two rows ----------
fig, ax = plt.subplots(figsize=(6.4, 4), constrained_layout=True)
for lab, m, c, mk in [('Abaqus', Pa_o, C_ABQ, 'o'), ('PINN, straight-loft waist', np.clip(ML[f'{ST}_Pstress'], 0, None), C_LIN, 's'), ('PINN, parabolic waist', np.clip(MP[f'{ST}_Pstress'], 0, None), C_PAR, '^')]:
    prof = m[5:7].mean(0)
    ax.plot(z, prof, color=c, lw=2, marker=mk, ms=7, label=lab)
ax.axhline(70.7, color=C_OLD, lw=1.5, ls='--'); ax.text(-5.9, 73, 'old two-pad PINN mean, 70.7 kPa', color=TXT2, fontsize=8)
ax.set_xlabel('height on the pad, z (mm)   base side  ←   → free top'); ax.set_ylabel('contact pressure (kPa)')
ax.set_title('Pressure along the pad height (centre of the pad)', loc='left')
ax.grid(axis='y', color=GRID); ax.legend(frameon=False, fontsize=8)
fig.savefig(f'{OUT}/pressure_profile_{ST}.png', dpi=160); plt.close(fig)

# ---------- 3. headline metrics, small multiples ----------
sq = AS['squeeze'] if ST.startswith('sq') else AS['slide5']
wy = np.ones(12); wy[[0, -1]] = .5; wz = np.ones(9); wz[[0, -1]] = .5
Fn_abq = float((Pa * 1e-3 * np.outer(wy, wz) * (17 / 11) * (12 / 8)).sum())
inA = Pa > 0.5
rows = [('Mean pressure over\ncontact nodes (kPa)', float(Pa[inA].mean()), PL[ST]['node_grid_stress']['cpress_mean_contact_kPa'], PP[ST]['node_grid_stress']['cpress_mean_contact_kPa'], 70.7),
        ('Nodes in contact (%)', 100 * float(inA.mean()), 100 * PL[ST]['node_grid_stress']['contact_node_fraction'], 100 * PP[ST]['node_grid_stress']['contact_node_fraction'], 90.0),
        ('Normal force, nodal\nestimate (N)', Fn_abq, PL[ST]['node_grid_stress']['Fn_nodal_trapezoid_N'], PP[ST]['node_grid_stress']['Fn_nodal_trapezoid_N'], 14.96),
        ('Skin von Mises,\nmean (kPa)', sq['skin_stress_kPa']['mises_mean'], PL[ST]['skin_stress_kPa']['mises_mean'], PP[ST]['skin_stress_kPa']['mises_mean'], None),
        ('Skin von Mises,\n99th percentile (kPa)', sq['skin_stress_kPa']['mises_p99'], PL[ST]['skin_stress_kPa']['mises_p99'], PP[ST]['skin_stress_kPa']['mises_p99'], None),
        ('Peak contact\npressure (kPa)', sq['cpress_max_kPa'], PL[ST]['node_grid_stress']['cpress_max_kPa'], PP[ST]['node_grid_stress']['cpress_max_kPa'], None)]
fig, axs = plt.subplots(2, 3, figsize=(11, 6), constrained_layout=True)
labs = ['Abaqus', 'PINN\nstraight', 'PINN\nparabolic', 'old PINN\n(2 pads)']
for ax, (t, a, l, p, o) in zip(axs.ravel(), rows):
    vals = [a, l, p] + ([o] if o is not None else [])
    cols = [C_ABQ, C_LIN, C_PAR, C_OLD][:len(vals)]
    b = ax.bar(range(len(vals)), vals, color=cols, width=0.62)
    for k, v in enumerate(vals):
        ax.text(k, v, f'{v:.1f}' if v < 20 else f'{v:.0f}', ha='center', va='bottom', fontsize=9)
    ax.set_xticks(range(len(vals))); ax.set_xticklabels(labs[:len(vals)], fontsize=8)
    ax.set_title(t, loc='left', fontsize=10); ax.grid(axis='y', color=GRID); ax.set_axisbelow(True)
    ax.set_ylim(0, max(vals) * 1.18)
fig.suptitle('Abaqus vs Abaqus-matched PINN, end of squeeze (node in contact = pressure above 0.5 kPa)' if ST.startswith('sq') else 'Abaqus vs matched PINN, slide increment 5',
             x=0.01, ha='left', fontsize=12)
fig.savefig(f'{OUT}/metrics_{ST}.png', dpi=160); plt.close(fig)
print('flip', FLIP, round(c0, 3), round(c1, 3), 'Fn_abq_nodal', round(Fn_abq, 2))
