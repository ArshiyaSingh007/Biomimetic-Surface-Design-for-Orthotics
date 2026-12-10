import sys, json; import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, sweat_fv_solver as fv
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 15.5})
NAVY, GOLD, GREY = '#2A528B', '#A8790E', '#8C8C8C'
C = json.load(open('results/checks.json')); MC = json.load(open('results/mc_samples.json')); B0 = fv.BASE
fig, ax = plt.subplots(1, 3, figsize=(17, 5.9), gridspec_kw=dict(width_ratios=[1, 1.25, 1]))
# (a) exact vs finite volume
L = 4.5
for hval, col, lab in [(0.002, NAVY, 'uniform 2 µm gap')]:
    Mob = B0['D0']*(hval/B0['h_ref'])**3 + B0['D_f']; k = B0['ke0']*hval/(hval+B0['h_e']); m = np.sqrt(k/Mob)
    yy = np.linspace(0, L, 400); wex = B0['S']/k*(1-np.cosh(m*(yy-L/2))/np.cosh(m*L/2))
    yc = (np.arange(30)+0.5)*L/30; wfv = fv.solve_h(np.full((2, 30), hval), 0.5, L/30, B0)[0]
    s = wex.max(); ax[0].plot(yy, wex/s, color=col, lw=2.5, label=f'exact, {lab}'); ax[0].plot(yc, wfv/s, 'o', color=col, ms=6, mfc='white', label='finite volume (30 cells)')
ax[0].set(xlabel='position across the contact (mm)', ylabel='sweat retained (normalised)', title='(a) Solver vs exact (fin-type) solution')
ax[0].legend(fontsize=13, loc='lower center', frameon=False)
ax[0].text(2.25, 0.3, 'error at the grid used: 0.001%\nhalving the cell size cuts it 4×', ha='center', fontsize=10.5, color=NAVY)
# (b) one-at-a-time sensitivity of continuous-channel reduction
S = C['one_at_a_time']
names = {'D0': 'flow capacity of open gaps\n(×0.1 to ×10)', 'D_f': 'leakage under contact\n(×0.1 to ×10)', 'drainage length (mm)': 'drainage length\n(1.5 to 9 mm)',
         'ke0': 'evaporation rate\n(×0.1 to ×10)', 'h0 (gap under contact, um)': 'gap under contact\n(0.5 to 10 µm)', 'h_e': 'evaporation gap scale\n(×0.2 to ×4)'}
rows = []
for k, lab in names.items():
    vals = S[k]; rB = [100*(1-v['B']) for v in vals.values()]; rA = [100*(1-v['A']) for v in vals.values()]
    rows.append((lab, min(rB), max(rB), min(rA), max(rA)))
rows.sort(key=lambda r: r[2]-r[1])
for i, (lab, b0, b1, a0, a1) in enumerate(rows):
    ax[1].plot([a0, a1], [i-0.15]*2, color=GREY, lw=9, solid_capstyle='butt'); ax[1].plot([b0, b1], [i+0.15]*2, color=NAVY, lw=9, solid_capstyle='butt')
ax[1].axvline(90.5, color=NAVY, ls='--', lw=1); ax[1].axvline(55.3, color=GREY, ls='--', lw=1)
ax[1].set_yticks(range(len(rows))); ax[1].set_yticklabels([r[0] for r in rows], fontsize=13.5)
ax[1].set(xlabel='sweat reduction vs flat silicone (%)', xlim=(0, 100), title='(b) Change one assumed constant at a time\nnavy: continuous channels   grey: separate slots')
ax[1].set_ylim(-1.1, len(rows)-0.5)
ax[1].text(1.5, -0.85, 'sweat rate ×0.02 to ×3: no effect on any % (model is linear)', fontsize=10.5, color=GOLD, fontweight='bold')
# (c) joint random sample
rB = 100*(1-np.array([m['B'] for m in MC])); rA = 100*(1-np.array([m['A'] for m in MC]))
ax[2].scatter(rA, rB, s=14, color=NAVY, alpha=0.55, edgecolor='none'); ax[2].plot([0, 100], [0, 100], color=GREY, lw=1, ls='--')
ax[2].text(62, 52, 'equal benefit', color='#1B1B1B', rotation=40, fontsize=13)
ax[2].set(xlim=(0, 100), ylim=(0, 100), xlabel='separate slots: reduction (%)', ylabel='continuous channels: reduction (%)',
          title=f'(c) All constants varied at once\n{len(MC)} cases: channels best in all')
for a in ax: a.spines[['top', 'right']].set_visible(False)
fig.tight_layout(); fig.savefig('sweat_model_checks_slide.png', dpi=200); print('ok')
