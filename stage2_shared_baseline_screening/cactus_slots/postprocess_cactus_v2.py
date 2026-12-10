"""Post-process v2: stress / residual checks, figures, metrics table.  usage: post.py <resultsdir>"""
import sys, os, json, csv, numpy as np, torch
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cactus_slots_pinn_v2 as C, sweat_film_fv as FV
from cactus_slots_pinn_v2 import P, lam_of, mfac
torch.set_num_threads(int(os.environ.get('NT', 4)))
out = sys.argv[1]; p = dict(P); Lm = p['n_tiles']*p['Ly']
NU = dict(sil=p['nu_sil'], skin=p['nu_skin'])

def cauchy_vm(fun, x, y, z, mu, nu):
    X = torch.stack([x, y, z], 1).requires_grad_(True); u = fun(X[:,0], X[:,1], X[:,2])
    G = torch.stack([torch.autograd.grad(u[:,i].sum(), X, retain_graph=True)[0] for i in range(3)], 1)
    F = (G + torch.eye(3)).detach(); J = torch.det(F); lam = lam_of(mu, nu); I = torch.eye(3)
    B = F @ F.transpose(1, 2)
    s = (mu/J)[:,None,None]*(B-I) + (lam*torch.log(J)/J)[:,None,None]*I
    dev = s - (s.diagonal(dim1=1, dim2=2).sum(1)/3)[:,None,None]*I
    I1 = (F*F).sum((1,2)); psi = mu/2*(I1-3) - mu*torch.log(J) + lam/2*torch.log(J)**2
    return torch.sqrt(1.5*(dev**2).sum((1,2))).detach(), psi.detach(), u.detach()

def equil_residual(fun, x, y, z, mu, nu):
    X = torch.stack([x, y, z], 1).requires_grad_(True); u = fun(X[:,0], X[:,1], X[:,2])
    G = torch.stack([torch.autograd.grad(u[:,i].sum(), X, create_graph=True)[0] for i in range(3)], 1)
    F = G + torch.eye(3); J = torch.det(F); lam = lam_of(mu, nu); FiT = torch.linalg.inv(F).transpose(1, 2)
    Pk = mu*(F - FiT) + (lam*torch.log(J))[:,None,None]*FiT
    rv = [sum(torch.autograd.grad(Pk[:,i,j].sum(), X, retain_graph=True)[0][:, j] for j in range(3)) for i in range(3)]
    return torch.sqrt(sum(a**2 for a in rv)).detach()

def load(design, tag):
    M = C.Mech(p, p['slot_d'] if design == 'slots' else 0.0); W = torch.load(f"{out}/{design}_weights_{tag}.pt")
    M.ns.load_state_dict(W['ns']); M.nk.load_state_dict(W['nk']); return M

designs = [d for d in ['flat', 'slots'] if os.path.exists(f"{out}/{d}_metrics.json")]
nx, ny = 100, 150
xs = torch.linspace(0, p['Lx'], nx); ys = torch.linspace(0, p['Ly'], ny)
X, Y = torch.meshgrid(xs, ys, indexing='ij'); xf, yf = X.reshape(-1), Y.reshape(-1); shp = (nx, ny)
R = lambda t: t.reshape(shp).numpy()
def im(ax, A, title, cmap='viridis', cb='', ext=(0, p['Lx'], 0, p['Ly']), clip=None):
    h_ = ax.imshow(A.T, origin='lower', extent=ext, cmap=cmap, aspect='equal'); ax.set_title(title, fontsize=8)
    ax.set_xlabel('x (sliding) mm', fontsize=7); ax.set_ylabel('y (slot axis) mm', fontsize=7); plt.colorbar(h_, ax=ax, shrink=.8, label=cb)
    if clip: h_.set_clim(0, float(np.quantile(A, clip)))
allmet = {}
for dsg in designs:
    met = json.load(open(f"{out}/{dsg}_metrics.json")); hist = json.load(open(f"{out}/{dsg}_loss_history.json"))
    Md = load(dsg, 'dry'); vol = {}
    # ---- volume / stress / residual metrics on the dry-state (and falling/rising are evaluated at the interface only)
    n = 30000; (xs_, ys_, zs, ws), (xk, yk, zk, wk) = Md.sample(n)
    vk, psk, _ = cauchy_vm(Md.uk, xk, yk, zk, p['mu_skin'], NU['skin']); vs, pss, _ = cauchy_vm(Md.us, xs_, ys_, zs, p['mu_sil'], NU['sil'])
    vol.update(Wstrain_skin=float((psk*wk).sum()), Wstrain_sil=float((pss*ws).sum()),
               vm_skin_p99=float(torch.quantile(vk, .99)), vm_skin_max=float(vk.max()), vm_sil_p99=float(torch.quantile(vs, .99)), vm_sil_max=float(vs.max()))
    nr = 40; xr = torch.linspace(0.01, p['Lx']-0.01, nr); yr = torch.linspace(0.01, p['Ly']-0.01, nr); Xr, Yr = torch.meshgrid(xr, yr, indexing='ij')
    rs = equil_residual(Md.us, Xr.reshape(-1), Yr.reshape(-1), torch.full((nr*nr,), -0.5), p['mu_sil'], NU['sil'])/(p['mu_sil']/p['Lx'])
    rk = equil_residual(Md.uk, Xr.reshape(-1), Yr.reshape(-1), torch.full((nr*nr,), 0.5), p['mu_skin'], NU['skin'])/(p['mu_skin']/p['Lx'])
    vol.update(equil_res_sil_median=float(rs.median()), equil_res_skin_median=float(rk.median()),
               equil_res_sil_p95=float(torch.quantile(rs, .95)), equil_res_skin_p95=float(torch.quantile(rk, .95)))
    met['volume'] = vol; allmet[dsg] = met; json.dump(met, open(f"{out}/{dsg}_metrics.json", 'w'), indent=1)
    # ---- fields
    fields = {}
    mfall = {b: load(dsg, b) for b in ['falling', 'rising']}
    mg = {b: np.load(f"{out}/{dsg}_moisture_{b}.npz") for b in ['dry', 'falling', 'rising']}
    thfn = {b: FV.theta_fn_from(mg[b]['w'], p) for b in mg}
    with torch.no_grad():
        gap, pr, dut = Md.pc(xf, yf); H = Md.g.H(xf, yf)
        uzk = Md.uk(xf, yf, torch.zeros_like(xf))[:,2]; uzs = Md.us(xf, yf, H)[:,2]
        prb, taub = {}, {}
        for b in ['falling', 'rising']:
            _, prb[b], dutb = mfall[b].pc(xf, yf)
            taub[b] = p['mu_c']*mfac(thfn[b](xf, yf), b, p)*prb[b]*dutb[:,0]/torch.sqrt((dutb**2).sum(1)+4e-6)
        th = thfn['falling'](xf, yf); cc = (pr > 0.05*p['p0']).float()
    vmk, psk2, _ = cauchy_vm(Md.uk, xf, yf, torch.full_like(xf, 0.05), p['mu_skin'], NU['skin'])
    vms, pss2, _ = cauchy_vm(Md.us, xf, yf, H-0.04, p['mu_sil'], NU['sil'])
    fig, ax = plt.subplots(2, 4, figsize=(18, 8))
    im(ax[0,0], R(uzk*1e3), 'skin underside u_z (µm), dry', 'RdBu_r', 'µm'); im(ax[0,1], R(uzs*1e3), 'silicone surface u_z (µm), dry', 'RdBu_r', 'µm')
    im(ax[0,2], R(pr*1e3), 'contact pressure (kPa), dry (clip 99.5th pct)', 'magma', 'kPa', clip=.995)
    im(ax[0,3], R(prb['falling']*1e3), 'contact pressure (kPa), falling-μ state', 'magma', 'kPa', clip=.995)
    im(ax[1,0], R(th), 'sweat saturation θ (FV, falling state)', 'Blues', '')
    im(ax[1,1], R(cc), 'real-contact indicator (dry)', 'gray', '')
    im(ax[1,2], R(taub['falling']*1e3), 'shear traction τ_x (kPa), falling μ(θ)', 'magma', 'kPa', clip=.995)
    im(ax[1,3], R(taub['rising']*1e3), 'shear traction τ_x (kPa), rising μ(θ)', 'magma', 'kPa', clip=.995)
    plt.suptitle(f'{dsg}: interface fields', fontsize=10); plt.tight_layout(); plt.savefig(f"{out}/{dsg}_contact_fields.png", dpi=105); plt.close()
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.3))
    im(ax[0], R(vmk*1e3), 'von Mises, skin z=0.05 mm (kPa)', 'inferno', 'kPa', clip=.995); im(ax[1], R(vms*1e3), 'von Mises, silicone 40 µm below surface (kPa)', 'inferno', 'kPa', clip=.995)
    im(ax[2], R((psk2+pss2)*1e3), 'strain-energy density, skin+silicone (kPa)', 'cividis', 'kPa', clip=.995)
    plt.tight_layout(); plt.savefig(f"{out}/{dsg}_stress_energy.png", dpi=105); plt.close()
    ncs = 6000; xc = torch.rand(ncs)*p['Lx']; yc = torch.full((ncs,), p['Ly']/2); Hc = Md.g.H(xc, yc)
    zsc = -p['Hb'] + torch.rand(ncs)*(Hc+p['Hb']); zkc = torch.rand(ncs)*p['Hs']
    vsc, _, usc = cauchy_vm(Md.us, xc, yc, zsc, p['mu_sil'], NU['sil']); vkc, _, ukc = cauchy_vm(Md.uk, xc, yc, zkc, p['mu_skin'], NU['skin'])
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for a, sc, ttl in [(ax[0], 0, 'reference (y = Ly/2 section)'), (ax[1], 1, f'deformed ×1, skin x-shift (slide {p["slide"]} mm) removed')]:
        s1 = a.scatter(xc+sc*usc[:,0], zsc+sc*usc[:,2], c=vsc*1e3, s=2, cmap='inferno', vmin=0, vmax=float(vsc.max()*1e3))
        a.scatter(xc+sc*(ukc[:,0]-p['slide']), zkc+sc*ukc[:,2], c=vkc*1e3, s=2, cmap='inferno', vmin=0, vmax=float(vsc.max()*1e3))
        a.set_title(ttl, fontsize=9); a.set_xlabel('x mm'); a.set_ylabel('z mm'); a.set_aspect('equal')
    plt.colorbar(s1, ax=ax, label='von Mises (kPa)', shrink=.8); plt.savefig(f"{out}/{dsg}_cross_section_deformation.png", dpi=105); plt.close()
    fig, ax = plt.subplots(1, 4, figsize=(18, 5.2)); ext = (0, p['Lx'], 0, Lm)
    for a, A, t, cm in [(ax[0], mg['falling']['h'], 'gap h (mm, floor 2 µm), falling state', 'viridis'), (ax[1], mg['dry']['w']*1e3, 'FV sweat film w (µm), dry-gap', 'Blues'),
                        (ax[2], mg['falling']['w']*1e3, 'FV w (µm), falling state', 'Blues'), (ax[3], mg['rising']['w']*1e3, 'FV w (µm), rising state', 'Blues')]:
        hh = a.imshow(A.T, origin='lower', extent=ext, cmap=cm, aspect='equal'); a.set_title(t, fontsize=9); plt.colorbar(hh, ax=a, shrink=.7)
    plt.tight_layout(); plt.savefig(f"{out}/{dsg}_moisture_fields.png", dpi=105); plt.close()
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].imshow(rs.reshape(nr, nr).numpy().T, origin='lower', extent=(0, p['Lx'], 0, p['Ly']), cmap='magma'); ax[0].set_title('|div P|/(μ/L), silicone z=-0.5', fontsize=8)
    ax[1].imshow(rk.reshape(nr, nr).numpy().T, origin='lower', extent=(0, p['Lx'], 0, p['Ly']), cmap='magma'); ax[1].set_title('|div P|/(μ/L), skin z=0.5', fontsize=8)
    plt.tight_layout(); plt.savefig(f"{out}/{dsg}_residual_maps.png", dpi=105); plt.close()
    fig, ax = plt.subplots(1, 3, figsize=(15, 3.8))
    for k in ['dry', 'falling', 'rising']: ax[0].plot([h_['loss'] for h_ in hist[k]], label=k)
    ax[0].set_title('total potential (×100 steps)'); ax[0].legend(); ax[0].set_yscale('symlog', linthresh=1e-3)
    for k in ['Es', 'Ek', 'Ec', 'Ef']: ax[1].plot([h_[k] for h_ in hist['dry']], label=k)
    ax[1].set_title('energy parts, dry stage'); ax[1].legend(); ax[1].set_yscale('log')
    for k in ['falling', 'rising']: ax[2].plot([h_['Ef'] for h_ in hist[k]], label='Ef '+k)
    ax[2].set_title('friction dissipation, wet stages'); ax[2].legend()
    plt.tight_layout(); plt.savefig(f"{out}/{dsg}_loss_curves.png", dpi=105); plt.close()

# ---- table: one row per (design, branch)
rows = []
for dsg in allmet:
    m = allmet[dsg]; v = m['volume']
    for br in ['dry', 'falling', 'rising']:
        mech = m['dry'] if br == 'dry' else m[br]['mech']; mo = m['moisture_dry_gap'] if br == 'dry' else m[br]['moisture']
        rows.append(dict(design=dsg, branch=br, mu_eff=mech['mu_eff'], mu_local_mean=mech['mu_local_mean'], slip_frac_of_contact=mech['slip_frac_of_contact'],
                         peak_p_kPa=mech['peak_p_kPa'], p99_p_kPa=mech['p99_p_kPa'], mean_p_kPa=mech['mean_p_kPa'], contact_frac=mech['contact_frac'], load_balance=mech['load_balance'],
                         sweat_film_um_FV=mo['w_mean_um'], sweat_under_contact_um=mo['w_under_contact_um'], drainage_fraction=mo['drainage_fraction'],
                         vm_skin_p99_kPa_dry=v['vm_skin_p99']*1e3, vm_sil_p99_kPa_dry=v['vm_sil_p99']*1e3,
                         equil_res_skin_median=v['equil_res_skin_median'], equil_res_sil_median=v['equil_res_sil_median']))
json.dump(rows, open(f"{out}/metrics_table.json", 'w'), indent=1)
with open(f"{out}/metrics_table.csv", 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
# comparison figure
if len(designs) == 2:
    g = lambda d, b, k: [r for r in rows if r['design'] == d and r['branch'] == b][0][k]
    fig, ax = plt.subplots(1, 3, figsize=(14, 4))
    for i, b in enumerate(['dry', 'falling', 'rising']):
        ax[0].bar(i-.2, g('flat', b, 'mu_eff'), .4, color='gray', label='flat' if i == 0 else None); ax[0].bar(i+.2, g('slots', b, 'mu_eff'), .4, color='tab:blue', label='slots' if i == 0 else None)
    ax[0].set_xticks(range(3)); ax[0].set_xticklabels(['dry', 'wet: falling μ(θ)', 'wet: rising μ(θ)']); ax[0].set_title('effective friction coefficient'); ax[0].legend()
    ax[1].bar(['flat', 'slots'], [g('flat', 'falling', 'sweat_film_um_FV'), g('slots', 'falling', 'sweat_film_um_FV')], color=['gray', 'tab:blue']); ax[1].set_title('mean sweat film (µm), FV')
    ax[2].bar(['flat p99', 'slots p99', 'flat peak', 'slots peak'], [g('flat', 'dry', 'p99_p_kPa'), g('slots', 'dry', 'p99_p_kPa'), g('flat', 'dry', 'peak_p_kPa'), g('slots', 'dry', 'peak_p_kPa')],
              color=['gray', 'tab:blue', 'lightgray', 'lightsteelblue']); ax[2].set_title('contact pressure (kPa), dry'); plt.setp(ax[2].get_xticklabels(), rotation=20)
    plt.tight_layout(); plt.savefig(f"{out}/comparison.png", dpi=105); plt.close()
print(open(f"{out}/metrics_table.csv").read())
