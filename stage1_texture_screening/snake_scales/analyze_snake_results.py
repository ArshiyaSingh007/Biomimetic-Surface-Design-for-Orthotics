import sys, json, csv, numpy as np, torch
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from snake_scales_pinn_core import *
torch.set_num_threads(2)
R = '/mnt/project-files/textures/snakeskin'; RS = f'{R}/results'; FG = f'{R}/figures'
import os; os.makedirs(FG, exist_ok=True)
P = dict(DEF); n = 48
ld = lambda f: json.load(open(f))
def stepsel(rec, k0=5): return [r for r in rec if r['step'] >= k0]
S = {}
for tag in ('tex', 'texwet', 'flat'):
    for d in ('against', 'with'):
        f = f'{RS}/{tag}_{d}_slide.json'
        if os.path.exists(f): S[(tag, d)] = ld(f)

# ---------- 1 geometry ----------
xs = np.linspace(0, 2 * P['Lx'], 241); ys = np.linspace(0, 2 * P['Ly'], 241)
X, Y = np.meshgrid(xs, ys, indexing='ij')
Z = zb_fn(torch.tensor(X), torch.tensor(Y), P).numpy()
fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
c = ax[0].pcolormesh(X, Y, 1e3 * (P['h'] - Z), cmap='viridis', shading='auto'); plt.colorbar(c, ax=ax[0], label='scale height above valley [um]')
ax[0].set_title('Snake-skin scale patch (2x2 cells), +x = against-scale'); ax[0].set_xlabel('x [mm]'); ax[0].set_ylabel('y [mm]'); ax[0].set_aspect('equal')
for yy in (0.0, 0.5 * P['Ly']):
    ax[1].plot(xs, 1e3 * (P['h'] - zb_fn(torch.tensor(xs), torch.full((241,), yy), P).numpy()), label=f'y={yy:.2f} mm')
ax[1].set_xlabel('x [mm]'); ax[1].set_ylabel('height [um]'); ax[1].legend(); ax[1].set_title('x-profile (shallow ramp 11.8 deg, steep face)')
ax[2].plot(ys, 1e3 * (P['h'] - zb_fn(torch.full((241,), 0.2), torch.tensor(ys), P).numpy())); ax[2].set_xlabel('y [mm]'); ax[2].set_title('y-profile (scale keel/stagger)')
plt.tight_layout(); plt.savefig(f'{FG}/01_geometry.png', dpi=130); plt.close()

# ---------- fields from preload and last sliding states ----------
def fields(ckfile, U, tag):
    m = Model(P); st = torch.load(ckfile); m.load_state_dict(st['model'])
    U = torch.tensor(U); out = {}
    # xz slice at y = Ly/2, 120 x 60 points per body
    nx, nz = 120, 50
    xx = (torch.arange(nx) + .5) / nx * P['Lx']; yy = torch.full((1,), 0.5 * P['Ly'])
    # silicone
    zeta = (torch.arange(nz) + .5) / nz
    Xg, Zt = torch.meshgrid(xx, zeta, indexing='ij'); zbv = zb_fn(Xg.reshape(-1), yy.expand(nx * nz).clone() if False else torch.full((nx * nz,), 0.5 * P['Ly']), P)
    zs = zbv + Zt.reshape(-1) * (m.ztop - zbv)
    XS = torch.stack([Xg.reshape(-1), torch.full((nx * nz,), 0.5 * P['Ly']), zs], -1)
    Xr, u, F = grad_u(lambda X_: m.u_sil(X_, U), XS)
    vm, _ = cauchy_vm(F, P['mu_sil'], P['nu_sil']); W, J = nh_energy(F, P['mu_sil'], P['nu_sil'])
    Pk, _ = nh_pk1(F, P['mu_sil'], P['nu_sil'])
    div = torch.stack([sum(torch.autograd.grad(Pk[:, i, j].sum(), Xr, retain_graph=True)[0][:, j] for j in range(3)) for i in range(3)], -1)
    out['sil'] = dict(x=XS[:, 0].numpy().reshape(nx, nz), z=zs.numpy().reshape(nx, nz), vm=vm.detach().numpy().reshape(nx, nz),
                      W=W.detach().numpy().reshape(nx, nz), ux=u[:, 0].detach().numpy().reshape(nx, nz), uz=u[:, 2].detach().numpy().reshape(nx, nz),
                      res=div.norm(dim=1).detach().numpy().reshape(nx, nz), Wint=float((W.detach() * (m.ztop - zbv)).mean() * P['Lx'] * P['Ly']))
    zk = -P['Hs'] * (1 - zeta)[None, :].expand(nx, nz) ** 2 * 0 - P['Hs'] * ((1 - zeta) ** 1.0)[None, :].expand(nx, nz)
    XK = torch.stack([Xg[:, :1].expand(nx, nz).reshape(-1), torch.full((nx * nz,), 0.5 * P['Ly']), zk.reshape(-1)], -1)
    Xr, u, F = grad_u(m.u_skin, XK)
    vm, _ = cauchy_vm(F, P['mu_skin'], P['nu_skin']); W, J = nh_energy(F, P['mu_skin'], P['nu_skin'])
    Pk, _ = nh_pk1(F, P['mu_skin'], P['nu_skin'])
    div = torch.stack([sum(torch.autograd.grad(Pk[:, i, j].sum(), Xr, retain_graph=True)[0][:, j] for j in range(3)) for i in range(3)], -1)
    out['skin'] = dict(x=XK[:, 0].numpy().reshape(nx, nz), z=zk.numpy(), vm=vm.detach().numpy().reshape(nx, nz), W=W.detach().numpy().reshape(nx, nz),
                       ux=u[:, 0].detach().numpy().reshape(nx, nz), uz=u[:, 2].detach().numpy().reshape(nx, nz),
                       res=div.norm(dim=1).detach().numpy().reshape(nx, nz), Wint=float(W.detach().mean() * P['Lx'] * P['Ly'] * P['Hs']))
    # skin surface fields on the grid
    gx, gy = contact_grid(P, n)
    us = m.u_skin(torch.stack([gx, gy, torch.zeros_like(gx)], -1)).detach().numpy()
    out['surf'] = dict(ux=us[:, 0].reshape(n, n), uy=us[:, 1].reshape(n, n), uz=us[:, 2].reshape(n, n))
    return out
fp = fields(f'{RS}/tex_preload.pt', 0.0, 'pre')
fa = fields(f'{RS}/tex_against_last.pt', 0.45, 'a'); fw = fields(f'{RS}/tex_with_last.pt', -0.45, 'w')
np.savez(f'{RS}/fields_tex.npz', **{f'{k}_{b}_{q}': v for k, F_ in (('pre', fp), ('against', fa), ('with', fw)) for b, d in F_.items() for q, v in d.items() if isinstance(v, np.ndarray)})

def slice_fig(F_, name, title):
    fig, ax = plt.subplots(3, 3, figsize=(16, 10))
    for r, (b, lab) in enumerate((('sil', 'silicone'), ('skin', 'skin'))):
        d = F_[b]
        for c_, (q, lbl, cm, sc) in enumerate((('vm', 'von Mises Cauchy [kPa]', 'magma', 1e3), ('W', 'strain-energy density [kPa]', 'viridis', 1e3), ('uz', 'u_z [um]', 'coolwarm', 1e3))):
            im = ax[r, c_].pcolormesh(d['x'], d['z'], sc * d[q], shading='auto', cmap=cm); plt.colorbar(im, ax=ax[r, c_], label=lbl)
            ax[r, c_].set_title(f'{lab}: {lbl}'); ax[r, c_].set_xlabel('x [mm]'); ax[r, c_].set_ylabel('z [mm]')
    for c_, b in enumerate(('sil', 'skin')):
        d = F_[b]; im = ax[2, c_].pcolormesh(d['x'], d['z'], np.log10(d['res'] + 1e-12), shading='auto', cmap='cividis'); plt.colorbar(im, ax=ax[2, c_], label='log10 |div P| [MPa/mm]')
        ax[2, c_].set_title(f'{b}: momentum-balance residual |div P|'); ax[2, c_].set_xlabel('x [mm]')
    ax[2, 2].axis('off'); ax[2, 2].text(0, .5, f"Strain energy / cell [uJ... MPa mm^3]\nsilicone {F_['sil']['Wint']:.3e}\nskin {F_['skin']['Wint']:.3e}", fontsize=11)
    fig.suptitle(title); plt.tight_layout(); plt.savefig(f'{FG}/{name}', dpi=120); plt.close()
slice_fig(fp, '02_fields_preload.png', 'Preload 20 kPa, section y = Ly/2')
slice_fig(fa, '03_fields_shear_against.png', 'Shear U=+0.45 mm (against-scale), section y = Ly/2')
slice_fig(fw, '04_fields_shear_with.png', 'Shear U=-0.45 mm (with-scale), section y = Ly/2')

# ---------- contact maps ----------
st = {}
dp = np.load(f'{RS}/tex_moisture.npz')
pre = torch.load(f'{RS}/tex_preload.pt'); pn_pre = pre['lam'].reshape(n, n).numpy()
gap_pre = dp['gap']
fig, ax = plt.subplots(2, 3, figsize=(16, 9))
ext = [0, P['Lx'], 0, P['Ly']]
im = ax[0, 0].imshow(1e3 * pn_pre.T, origin='lower', extent=ext, cmap='inferno'); plt.colorbar(im, ax=ax[0, 0], label='contact pressure [kPa]'); ax[0, 0].set_title('Preload contact pressure (20 kPa mean)')
im = ax[0, 1].imshow(1e3 * gap_pre.T, origin='lower', extent=ext, cmap='viridis', vmax=60); plt.colorbar(im, ax=ax[0, 1], label='normal gap [um]'); ax[0, 1].set_title('Preload gap field (<0.5 um = real contact)')
ax[0, 2].contourf(np.linspace(0, P['Lx'], n), np.linspace(0, P['Ly'], n), (gap_pre < 5e-4).T.astype(float), levels=[0.5, 1.5], colors=['k']); ax[0, 2].set_xlim(0, P['Lx']); ax[0, 2].set_ylim(0, P['Ly']); ax[0, 2].set_title('Real contact patches'); ax[0, 2].set_aspect('equal')
for j, d in enumerate(('against', 'with')):
    s = np.load(f'{RS}/tex_slide_{d}_step9.npz')
    im = ax[1, j].imshow(1e3 * s['tx'].reshape(n, n).T, origin='lower', extent=ext, cmap='RdBu_r', vmin=-300, vmax=300); plt.colorbar(im, ax=ax[1, j], label='friction traction t_x [kPa]'); ax[1, j].set_title(f'Sliding shear traction, {d}-scale (step 9)')
s = np.load(f'{RS}/tex_slide_against_step9.npz')
im = ax[1, 2].imshow(1e3 * s['pn'].reshape(n, n).T, origin='lower', extent=ext, cmap='inferno'); plt.colorbar(im, ax=ax[1, 2], label='kPa'); ax[1, 2].set_title('Contact pressure during against-scale sliding')
for a_ in ax.flat: a_.set_xlabel('x [mm]')
plt.tight_layout(); plt.savefig(f'{FG}/05_contact_maps.png', dpi=120); plt.close()

# ---------- friction curves ----------
fig, ax = plt.subplots(1, 3, figsize=(16, 4.3))
for (tag, d), v in S.items():
    r = v['rec']; ls = '-' if d == 'against' else '--'; col = {'tex': 'C0', 'texwet': 'C1', 'flat': 'k'}[tag]
    ax[0].plot([x['U_mm'] * (1 if d == 'against' else -1) for x in r], [x['mu_eff'] for x in r], ls, color=col, marker='o', label=f'{tag} {d}')
    ax[1].plot([abs(x['U_mm']) for x in r], [x['contact_frac'] for x in r], ls, color=col, marker='o', label=f'{tag} {d}')
ax[0].set_xlabel('|U| platen displacement [mm]'); ax[0].set_ylabel('effective friction coeff (tau/p0)'); ax[0].legend(fontsize=7); ax[0].set_title('Friction vs slip (dry/wet/flat control)')
ax[1].set_xlabel('|U| [mm]'); ax[1].set_ylabel('real contact fraction'); ax[1].set_title('Contact fraction during sliding')
ax[2].plot(pre['losses']); ax[2].set_xlabel('L-BFGS iteration (preload, all load steps)'); ax[2].set_yscale('symlog', linthresh=1); ax[2].set_ylabel('loss (x1e3 energy/area)'); ax[2].set_title('Loss curve (preload)')
plt.tight_layout(); plt.savefig(f'{FG}/06_friction_curves.png', dpi=120); plt.close()
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
for d in ('against', 'with'):
    L = S[('tex', d)]['losses']; ax[0].plot(L, label=d)
ax[0].set_yscale('symlog', linthresh=1); ax[0].set_xlabel('L-BFGS iteration (all shear steps)'); ax[0].set_ylabel('loss (x1e3 energy/area, symlog)'); ax[0].set_title('Shear loss curves (jumps = new load step / AL update)'); ax[0].legend()
for d in ('against', 'with'): ax[1].plot(np.cumsum([1] * len(S[('tex', d)]['losses'])), S[('tex', d)]['losses'], alpha=0)
ax[1].plot(dp['loss_m'], label='moisture'); ax[1].plot(dp['loss_cell_x'], label='cell-x'); ax[1].plot(dp['loss_cell_y'], label='cell-y'); ax[1].set_yscale('symlog', linthresh=1e-3); ax[1].legend(); ax[1].set_title('Moisture / drainage PINN losses')
plt.tight_layout(); plt.savefig(f'{FG}/07_loss_curves.png', dpi=120); plt.close()

# ---------- moisture ----------
mj = ld(f'{RS}/tex_moisture.json')
fig, ax = plt.subplots(2, 3, figsize=(16, 9))
for a_, (A, t, cm, sc) in zip(ax.flat, ((dp['heff'], 'effective film gap h_eff [um]', 'viridis', 1e3), (dp['m'], 'steady sweat film m, PINN [um]', 'Blues', 1e3), (dp['m_fd'], 'finite-volume reference m [um]', 'Blues', 1e3),
                                        (dp['m'] - dp['m_fd'], 'PINN - FD [um]', 'RdBu_r', 1e3), (dp['resid'], 'strong-form residual [mm/s]', 'RdBu_r', 1)), ):
    im = a_.imshow(sc * A.T, origin='lower', extent=ext, cmap=cm); plt.colorbar(im, ax=a_); a_.set_title(t); a_.set_xlabel('x [mm]')
ax.flat[5].axis('off'); ax.flat[5].text(0, 0.5, '\n'.join(f'{k}: {v:.3g}' for k, v in mj.items() if isinstance(v, float)), fontsize=8, va='center')
plt.tight_layout(); plt.savefig(f'{FG}/08_moisture.png', dpi=120); plt.close()

# ---------- metrics table ----------
rows = []
def agg(tag, d, k0=5):
    r = stepsel(S[(tag, d)]['rec'], k0); mu = np.array([x['mu_eff'] for x in r])
    return mu.mean(), mu.std(ddof=1), np.mean([x['contact_frac'] for x in r]), np.mean([x['peak_p_kPa'] for x in r])
sp = np.sort(pn_pre.ravel() * 1e3); p99 = float(np.percentile(sp, 99))
for tag, label, mfile in (('tex', 'snakeskin_dry', f'{RS}/tex_moisture.json'), ('texwet', 'snakeskin_wet', f'{RS}/tex_moisture.json'), ('flat', 'flat_silicone_control', None)):
    for d in ('against', 'with'):
        if (tag, d) not in S: continue
        mu, sd, cf, pk = agg(tag, d, 5 if tag != 'flat' else 3)
        rows.append(dict(design='snakeskin', case=label, direction=('against_scale(+x)' if d == 'against' else 'with_scale(-x)'),
            friction_coeff=round(mu, 4), friction_coeff_sd=round(sd, 4), peak_pressure_kPa_p99=round(p99 if tag != 'flat' else float(np.percentile(np.load(f'{RS}/flat_slide_against_step6.npz')['pn'] * 1e3, 99)), 1),
            peak_pressure_kPa_max_sliding=round(pk, 1), contact_fraction=round(cf, 4),
            moisture_accum_um=(round(json.load(open(mfile))['m_mean_um'], 4) if mfile else ''),
            drain_gain_axis_x=(round(json.load(open(mfile))['drain_gain_x_axis'], 2) if mfile else ''),
            drain_gain_circ_y=(round(json.load(open(mfile))['drain_gain_y_circ'], 2) if mfile else '')))
with open(f'{R}/metrics.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
print(open(f'{R}/metrics.csv').read())
