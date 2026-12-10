import sys, json, numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
src, dst = sys.argv[1], sys.argv[2]
R = {m: dict(np.load(f'{src}/{m}_fields.npz')) for m in ['bumps', 'flat']}
J = {m: json.load(open(f'{src}/{m}_metrics.json')) for m in ['bumps', 'flat']}
def extent(r): return [0, r['gx'][-1], 0, r['gy'][-1]]
def im(ax, r, key, title, cmap, scale=1.0, cb='', **kw):
    h = ax.imshow(r[key].T * scale, origin='lower', extent=extent(r), cmap=cmap, aspect='equal', **kw)
    ax.set_title(title, fontsize=9); ax.set_xlabel('x (mm)'); ax.set_ylabel('y (mm)')
    plt.colorbar(h, ax=ax, shrink=0.8, label=cb)
# maps
fig, axs = plt.subplots(2, 5, figsize=(22, 9))
for i, m in enumerate(['bumps', 'flat']):
    r = R[m]
    im(axs[i, 0], r, 'p', f'{m}: contact pressure', 'inferno', 1000, 'kPa')
    im(axs[i, 1], r, 'tx', f'{m}: shear traction (x)', 'viridis', 1000, 'kPa')
    im(axs[i, 2], r, 'gap', f'{m}: gap', 'cividis', 1.0, 'mm', vmin=-0.005, vmax=0.16)
    im(axs[i, 3], r, 'w', f'{m}: sweat film (t=15 min)', 'Blues', 1000, 'um')
    im(axs[i, 4], r, 'mu', f'{m}: local friction coeff.', 'RdYlGn', 1.0, '-', vmin=0, vmax=0.5)
fig.tight_layout(); fig.savefig(f'{dst}/maps_contact_shear_moisture.png', dpi=130); plt.close(fig)
# deformation / stress slices
for m in ['bumps', 'flat']:
    r = R[m]
    fig, axs = plt.subplots(2, 3, figsize=(17, 9))
    for i, sl in enumerate(['y0', 'yhalf']):
        for j, (key, cmap, lab, sc) in enumerate([('vm', 'magma', 'von Mises (kPa)', 1000), ('W', 'viridis', 'strain energy density (kJ/m3 = kPa)', 1e3), ('u2', 'coolwarm', '|u| (um)', 1000)]):
            ax = axs[i, j]
            for body in ['si', 'sk']:
                X, Z = r[f'sl_{sl}_{body}_X'], r[f'sl_{sl}_{body}_Z']; u = r[f'sl_{sl}_{body}_u']
                f = np.linalg.norm(u, axis=-1) if key == 'u2' else r[f'sl_{sl}_{body}_{key}']
                Xd, Zd = X + u[..., 0], Z + u[..., 2]
                pc = ax.pcolormesh(Xd, Zd, f * sc, cmap=cmap, shading='gouraud',
                                   vmin=0, vmax=np.percentile(np.concatenate([r[f'sl_{sl}_si_vm' if key=='vm' else f'sl_{sl}_si_{key}'].ravel() if key!='u2' else np.linalg.norm(r[f'sl_{sl}_si_u'],axis=-1).ravel(), (r[f'sl_{sl}_sk_vm' if key=='vm' else f'sl_{sl}_sk_{key}'].ravel() if key!='u2' else np.linalg.norm(r[f'sl_{sl}_sk_u'],axis=-1).ravel())])*sc, 99.5))
            plt.colorbar(pc, ax=ax, label=lab); ax.set_title(f'{m} slice {sl} (true scale, no exaggeration)', fontsize=9); ax.set_xlabel('x (mm)'); ax.set_ylabel('z (mm)')
            ax.set_ylim(-0.3, 0.6)
    fig.tight_layout(); fig.savefig(f'{dst}/deformation_stress_{m}.png', dpi=120); plt.close(fig)
# losses
J1 = {m: json.load(open(f'{src}/../w_in/{m}_metrics.json')) for m in ['bumps', 'flat']}   # stage-1 training logs
fig, axs = plt.subplots(1, 4, figsize=(23, 4.5))
for m, c in [('bumps', 'C0'), ('flat', 'C1')]:
    off = 0
    for st in ['S1_frictionless', 'S2_dry_friction', 'S2b_dry_friction', 'S3_wet_friction']:
        d = [l for l in J1[m]['log'] if l['stage'] == st]
        axs[0].plot([off + l['it'] for l in d], [l['loss'] * 1e3 for l in d], c, lw=1, label=m if st == 'S1_frictionless' else None); off += d[-1]['it']
    d = [l for l in J[m]['log'] if 'lbfgs' in l['stage']]
    axs[1].plot([l['force_balance'] for l in d], c + 'o-', label=m)
    d1 = [l for l in J1[m]['log'] if l['stage'] == 'moisture']; d2 = [l for l in J[m]['log'] if l['stage'] == 'moisture']
    axs[2].semilogy(range(len(d1) + len(d2)), [l['loss'] for l in d1 + d2], c, label=m)
    h = R[m]['moist_hist']; axs[3].plot(h[:, 0] / 60, h[:, 1] * 100, c, label=f'{m} PINN')
    mh = R[m]['fd_mean_hist']; axs[3].plot(np.linspace(0, 15, len(mh)), mh * 100, c + ':', label=f'{m} FD ref')
axs[0].set_title('stage 1: potential energy (mN.mm, stochastic batches => noisy)', fontsize=9); axs[0].set_xlabel('Adam iteration (cumulative)'); axs[0].legend()
axs[1].axhline(1, color='k', lw=0.5); axs[1].set_title('refinement: contact force / applied force after each Adam round (1 = balanced)', fontsize=9); axs[1].set_xlabel('refinement round'); axs[1].legend()
axs[2].set_title('moisture PDE residual loss (normalised by source)', fontsize=9); axs[2].set_xlabel('logged step (stage 1 then refinement)'); axs[2].legend()
axs[3].set_title('mean sweat film (uL/cm2) vs time (min)', fontsize=9); axs[3].legend(); axs[3].set_xlabel('min')
fig.tight_layout(); fig.savefig(f'{dst}/loss_curves.png', dpi=130); plt.close(fig)
# residual maps (moisture PINN vs FD) + force balance
fig, axs = plt.subplots(2, 3, figsize=(15, 8))
for i, m in enumerate(['bumps', 'flat']):
    r = R[m]; ext = [0, r['gx'][-1], 0, r['gy'][-1]]
    for j, (k, t) in enumerate([('w_fd', 'FD ref film'), ('w_pinn_on_fd', 'PINN film'), ('diff', 'PINN - FD')]):
        a = r['w_pinn_on_fd'] - r['w_fd'] if k == 'diff' else r[k]
        h = axs[i, j].imshow(a.T * 1000, origin='lower', extent=ext, cmap='RdBu_r' if k == 'diff' else 'Blues'); axs[i, j].set_title(f'{m}: {t} (um)', fontsize=9); plt.colorbar(h, ax=axs[i, j], shrink=0.8)
fig.tight_layout(); fig.savefig(f'{dst}/residual_maps_moisture.png', dpi=120); plt.close(fig)
# metrics table
rows = ['design', 'friction_coeff_eff', 'peak_pressure_kPa', 'contact_fraction', 'moisture_accum_uL_cm2']
extra = [k for k in J['bumps']['metrics'] if k not in rows]
import csv
with open(f'{dst}/metrics_table.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(rows + extra)
    for m in ['bumps', 'flat']:
        mt = J[m]['metrics']; w.writerow([mt[k] for k in rows + extra])
json.dump({m: J[m]['metrics'] for m in J}, open(f'{dst}/metrics_table.json', 'w'), indent=1)
print(open(f'{dst}/metrics_table.csv').read())
