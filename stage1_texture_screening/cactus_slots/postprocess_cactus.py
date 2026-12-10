"""Post-process: fields, plots, residual maps, metrics table.  usage: post.py <outdir>"""
import sys, os, json, math, numpy as np, torch
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(__file__))
import cactus_slots_pinn as C
from cactus_slots_pinn import P, lam_of
torch.set_num_threads(4)
out = sys.argv[1]; p = dict(P); Lm = p['n_tiles']*p['Ly']

# WNet / mobility definitions (same as run_design.py)
class WNet(torch.nn.Module):
    def __init__(s, K=4, W=64, D=4):
        super().__init__(); s.K = K
        s.L = torch.nn.ModuleList([torch.nn.Linear(2*K+2*K+1, W)] + [torch.nn.Linear(W, W) for _ in range(D-1)] + [torch.nn.Linear(W, 1)])
    def forward(s, x, y):
        k = torch.arange(1, s.K+1, dtype=C.dt)
        ax, ay = 2*math.pi*x[:,None]*k/p['Lx'], 2*math.pi*y[:,None]*k/p['Ly']
        f = torch.cat([ax.sin(), ax.cos(), ay.sin(), ay.cos(), (y/Lm)[:,None]], 1)
        for l in s.L[:-1]: f = torch.tanh(l(f))
        return 0.02*s.L[-1](f)[:,0]*4*y*(Lm-y)/Lm**2
Mob = lambda h: p['D0']*(h/p['h_ref'])**3 + p['D_f']
ke = lambda h: p['ke0']*h/(h+p['h_e'])

def cauchy_vm(fun, x, y, z, mu):
    X = torch.stack([x, y, z], 1).requires_grad_(True)
    u = fun(X[:,0], X[:,1], X[:,2])
    G = torch.stack([torch.autograd.grad(u[:,i].sum(), X, create_graph=False, retain_graph=True)[0] for i in range(3)], 1)
    F = (G + torch.eye(3)).detach(); J = torch.det(F); lam = lam_of(mu, p['nu'])
    B = F @ F.transpose(1, 2); I = torch.eye(3)
    sig = (mu/J)[:,None,None]*(B-I) + (lam*torch.log(J)/J)[:,None,None]*I
    s = sig; tr = s.diagonal(dim1=1, dim2=2).sum(1)/3; dev = s - tr[:,None,None]*I
    vm = torch.sqrt(1.5*(dev**2).sum((1,2)))
    I1 = (F*F).sum((1,2)); psi = mu/2*(I1-3) - mu*torch.log(J) + lam/2*torch.log(J)**2
    return vm.detach(), psi.detach(), u.detach()

def equil_residual(fun, x, y, z, mu):
    X = torch.stack([x, y, z], 1).requires_grad_(True)
    u = fun(X[:,0], X[:,1], X[:,2])
    G = torch.stack([torch.autograd.grad(u[:,i].sum(), X, create_graph=True)[0] for i in range(3)], 1)
    F = G + torch.eye(3); J = torch.det(F); lam = lam_of(mu, p['nu'])
    Finv_T = torch.linalg.inv(F).transpose(1, 2)
    Pk = mu*(F - Finv_T) + (lam*torch.log(J))[:,None,None]*Finv_T
    r = torch.zeros(len(x))
    rv = []
    for i in range(3):
        d = 0
        for j in range(3):
            d = d + torch.autograd.grad(Pk[:,i,j].sum(), X, retain_graph=True)[0][:, j]
        rv.append(d)
    return torch.sqrt(sum(a**2 for a in rv)).detach()

results = {}
for design in ['slots', 'smooth']:
    f = f"{out}/{design}_weights.pt"
    if not os.path.exists(f): continue
    d = p['slot_d'] if design == 'slots' else 0.0
    M = C.Mech(p, d); W = torch.load(f)
    M.ns.load_state_dict(W['ns']); M.nk.load_state_dict(W['nk']); wnet = WNet(); wnet.load_state_dict(W['wnet'])
    met = json.load(open(f"{out}/{design}_metrics.json")); hist = json.load(open(f"{out}/{design}_loss_history.json"))
    nx, ny = 100, 150
    xs = torch.linspace(0, p['Lx'], nx); ys = torch.linspace(0, p['Ly'], ny)
    X, Y = torch.meshgrid(xs, ys, indexing='ij'); xf, yf = X.reshape(-1), Y.reshape(-1)
    shp = (nx, ny)
    with torch.no_grad():
        gap, pr, dut = M.pc(xf, yf); H = M.g.H(xf, yf)
        _g = np.load(f"{out}/{design}_moisture_grid.npz"); _ny = len(_g['y']); _nt = p['n_tiles']
        _w = torch.tensor(_g['w_fv'][:, _ny//_nt:2*_ny//_nt], dtype=torch.float32)      # FV reference field, middle tile
        _ix = (xf/p['Lx']*_w.shape[0]).long().clamp(max=_w.shape[0]-1); _iy = (yf/p['Ly']*_w.shape[1]).long().clamp(max=_w.shape[1]-1)
        _wl = _w[_ix, _iy]; th = _wl/(_wl+p['w_half'])    # theta from FV moisture (PINN field not converged for slots)
        cc = torch.clamp(pr/(0.02*p['p0']), 0, 1)
        fmax = p['mu_c']*(1-p['alpha_mu']*th)*pr + p['tau_a']*(1-p['alpha_a']*th)*cc
        tau = fmax*dut[:,0]/torch.sqrt((dut**2).sum(1)+4e-6)
        uzk = M.uk(xf, yf, torch.zeros_like(xf))[:,2]; uzs = M.us(xf, yf, H)[:,2]
    vm_k, psi_k, _ = cauchy_vm(M.uk, xf, yf, torch.full_like(xf, 0.05), p['mu_skin'])
    zs_ = H - 0.04
    vm_s, psi_s, _ = cauchy_vm(M.us, xf, yf, zs_, p['mu_sil'])
    # volume metrics
    n = 30000; (xs_, ys_, zs, ws), (xk, yk, zk, wk) = M.sample(n)
    vm_ks, psi_kv, _ = cauchy_vm(M.uk, xk, yk, zk, p['mu_skin']); vm_ss, psi_sv, _ = cauchy_vm(M.us, xs_, ys_, zs, p['mu_sil'])
    vol_metrics = dict(Wstrain_skin=float((psi_kv*wk).sum()), Wstrain_sil=float((psi_sv*ws).sum()),
                       vm_skin_p99=float(torch.quantile(vm_ks, .99)), vm_skin_max=float(vm_ks.max()),
                       vm_sil_p99=float(torch.quantile(vm_ss, .99)), vm_sil_max=float(vm_ss.max()),
                       vm_skin_mean=float(vm_ks.mean()), vm_sil_mean=float(vm_ss.mean()))
    # equilibrium residual maps (mid planes), normalised by mu/Lx
    nr = 40; xr = torch.linspace(0.01, p['Lx']-0.01, nr); yr = torch.linspace(0.01, p['Ly']-0.01, nr)
    Xr, Yr = torch.meshgrid(xr, yr, indexing='ij')
    rs = equil_residual(M.us, Xr.reshape(-1), Yr.reshape(-1), torch.full((nr*nr,), -0.5), p['mu_sil'])/(p['mu_sil']/p['Lx'])
    rk = equil_residual(M.uk, Xr.reshape(-1), Yr.reshape(-1), torch.full((nr*nr,), 0.5), p['mu_skin'])/(p['mu_skin']/p['Lx'])
    vol_metrics.update(equil_res_sil_median=float(rs.median()), equil_res_skin_median=float(rk.median()),
                       equil_res_sil_p95=float(torch.quantile(rs, .95)), equil_res_skin_p95=float(torch.quantile(rk, .95)))
    # moisture residual
    mg = np.load(f"{out}/{design}_moisture_grid.npz")
    nxm, nym = 40, 90
    xm = torch.linspace(0.02, p['Lx']-0.02, nxm); ym = torch.linspace(0.05, Lm-0.05, nym)
    Xm, Ym = torch.meshgrid(xm, ym, indexing='ij'); xx, yy = Xm.reshape(-1).clone().requires_grad_(True), Ym.reshape(-1).clone().requires_grad_(True)
    gap_g, _ = M.iface_fields(xx, torch.remainder(yy, p['Ly'])); h = torch.clamp(gap_g, min=p['h0'])
    w = wnet(xx, yy); Mv = Mob(h)
    gx = torch.autograd.grad(w.sum(), xx, create_graph=True)[0]; gy = torch.autograd.grad(w.sum(), yy, create_graph=True)[0]
    div = torch.autograd.grad((Mv*gx).sum(), xx, retain_graph=True)[0] + torch.autograd.grad((Mv*gy).sum(), yy, retain_graph=True)[0]
    mres = (div - ke(h)*w + p['S']).detach().reshape(nxm, nym)/p['S']
    vol_metrics['moist_pde_res_median_over_S'] = float(mres.abs().median()); vol_metrics['moist_pde_res_p95_over_S'] = float(torch.quantile(mres.abs().reshape(-1), .95))
    met['volume'] = vol_metrics; json.dump(met, open(f"{out}/{design}_metrics.json", 'w'), indent=1)
    results[design] = met

    # ------------------------------------------------------------ plots
    def im(ax, A, title, cmap='viridis', ext=(0, p['Lx'], 0, p['Ly']), cb=''):
        h_ = ax.imshow(A.T, origin='lower', extent=ext, cmap=cmap, aspect='equal'); ax.set_title(title, fontsize=9); ax.set_xlabel('x (sliding) mm'); ax.set_ylabel('y (slot axis) mm')
        plt.colorbar(h_, ax=ax, shrink=.8, label=cb)
    R = lambda t: t.reshape(shp).numpy()
    fig, ax = plt.subplots(2, 3, figsize=(13, 8))
    im(ax[0,0], R(uzk*1e3), 'skin underside u_z (µm)', 'RdBu_r', cb='µm'); im(ax[0,1], R(uzs*1e3), 'silicone surface u_z (µm)', 'RdBu_r', cb='µm')
    im(ax[0,2], R(pr*1e3), 'contact pressure (kPa), colour clipped at 99.5th pct', 'magma', cb='kPa'); ax[0,2].images[0].set_clim(0, float(np.quantile(pr.numpy()*1e3, .995)))
    im(ax[1,0], R(tau*1e3), 'shear traction τ_x (kPa), clipped at 99.5th pct', 'magma', cb='kPa'); ax[1,0].images[0].set_clim(0, float(np.quantile(tau.numpy()*1e3, .995))); im(ax[1,1], R(cc), 'real-contact indicator', 'gray', cb='')
    im(ax[1,2], R(th), 'sweat saturation θ at interface (from FV moisture)', 'Blues', cb='')
    plt.tight_layout(); plt.savefig(f"{out}/{design}_contact_fields.png", dpi=110); plt.close()
    fig, ax = plt.subplots(1, 3, figsize=(13, 4.3))
    im(ax[0], R(vm_k*1e3), 'von Mises, skin z=0.05 mm (kPa)', 'inferno', cb='kPa'); im(ax[1], R(vm_s*1e3), 'von Mises, silicone 40 µm below surface (kPa)', 'inferno', cb='kPa')
    im(ax[2], R((psi_k+psi_s)*1e3), 'strain-energy density sum (kJ/m³ ≙ kPa)', 'cividis', cb='kPa')
    plt.tight_layout(); plt.savefig(f"{out}/{design}_stress_energy.png", dpi=110); plt.close()
    # deformed cross-section (y = Ly/2) with vm colouring
    ncs = 6000; xc = torch.rand(ncs)*p['Lx']; yc = torch.full((ncs,), p['Ly']/2)
    Hc = M.g.H(xc, yc); zsc = -p['Hb'] + torch.rand(ncs)*(Hc+p['Hb']); zkc = torch.rand(ncs)*p['Hs']
    vs, _, us = cauchy_vm(M.us, xc, yc, zsc, p['mu_sil']); vk, _, uk = cauchy_vm(M.uk, xc, yc, zkc, p['mu_skin'])
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for a, scale, ttl in [(ax[0], 0, 'reference'), (ax[1], 1, 'deformed (displacements ×1; skin top slid 0.5 mm; x-shift of skin removed)')]:
        sc1 = a.scatter(xc+scale*us[:,0], zsc+scale*us[:,2], c=vs*1e3, s=2, cmap='inferno', vmin=0, vmax=float(vs.max()*1e3)); 
        a.scatter(xc+scale*(uk[:,0]-p['slide']), zkc+scale*uk[:,2], c=vk*1e3, s=2, cmap='inferno', vmin=0, vmax=float(vs.max()*1e3))
        a.set_title(ttl, fontsize=9); a.set_xlabel('x mm'); a.set_ylabel('z mm'); a.set_aspect('equal')
    plt.colorbar(sc1, ax=ax, label='von Mises (kPa)', shrink=.8); plt.savefig(f"{out}/{design}_cross_section_deformation.png", dpi=110); plt.close()
    # moisture
    fig, ax = plt.subplots(1, 4, figsize=(17, 5.2))
    ext = (0, p['Lx'], 0, Lm)
    for a, A, t, cm in [(ax[0], mg['h'], 'gap h (mm, floor 2 µm)', 'viridis'), (ax[1], mg['w_pinn']*1e3, 'PINN sweat film w (µm)', 'Blues'),
                        (ax[2], (mg['w_pinn']-mg['w_fv'])*1e3, 'PINN − FV reference (µm)', 'RdBu_r')]:
        hh = a.imshow(A.T, origin='lower', extent=ext, cmap=cm, aspect='equal'); a.set_title(t, fontsize=9); plt.colorbar(hh, ax=a, shrink=.7)
    hh = ax[3].imshow(mres.numpy().T, origin='lower', extent=(0, p['Lx'], 0, Lm), cmap='RdBu_r', aspect='equal', vmin=-.3, vmax=.3); ax[3].set_title('moisture PDE residual / S', fontsize=9); plt.colorbar(hh, ax=ax[3], shrink=.7)
    plt.tight_layout(); plt.savefig(f"{out}/{design}_moisture_fields.png", dpi=110); plt.close()
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].imshow(rs.reshape(nr, nr).numpy().T, origin='lower', extent=(0, p['Lx'], 0, p['Ly']), cmap='magma'); ax[0].set_title('equilibrium residual |div P| / (μ/L), silicone z=-0.5', fontsize=8)
    ax[1].imshow(rk.reshape(nr, nr).numpy().T, origin='lower', extent=(0, p['Lx'], 0, p['Ly']), cmap='magma'); ax[1].set_title('same, skin z=0.5', fontsize=8)
    plt.tight_layout(); plt.savefig(f"{out}/{design}_residual_maps.png", dpi=110); plt.close()
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
    for key, lab in [('mech_stage1', 'dry'), ('mech_stage2', 'wet μ')]:
        it = np.array([h_['it'] for h_ in hist[key]]); ax[0].plot(it + (0 if key == 'mech_stage1' else len(hist['mech_stage1'])*100), [h_['loss'] for h_ in hist[key]], label=lab)
    ax[0].set_title('mechanics total potential'); ax[0].set_xlabel('Adam step'); ax[0].legend(); ax[0].set_yscale('symlog', linthresh=1e-3)
    for key in ['Es', 'Ek', 'Ef']:
        ax[1].plot([h_[key] for h_ in hist['mech_stage1']], label=key)
    ax[1].set_title('energy parts (dry stage, ×100 steps)'); ax[1].legend(); ax[1].set_yscale('log')
    ax[2].plot([h_['energy'] for h_ in hist['moist1']], label='round 1'); ax[2].plot([h_['energy'] for h_ in hist['moist2']], label='round 2'); ax[2].set_title('moisture energy (×100 steps)'); ax[2].legend()
    plt.tight_layout(); plt.savefig(f"{out}/{design}_loss_curves.png", dpi=110); plt.close()

# ---------------------------------------------------------------- common metrics table
rows = []
for dsg, name in [('smooth', 'plain silicone (same pipeline)'), ('slots', 'cactus slots')]:
    if dsg not in results: continue
    r = results[dsg]; m = r['wet_final']; mo = r['moisture']; v = r['volume']
    rows.append(dict(design=name, friction_coeff_dry=r['dry']['mu_eff'], friction_coeff_wet=m['mu_eff'], peak_pressure_kPa=m['peak_p']*1e3, p99_pressure_kPa=m['p99']*1e3,
                     contact_fraction=m['contact_frac'], moisture_accumulation_um=mo['w_mean']*1e3, moisture_under_contact_um=mo['w_under_contact']*1e3,
                     drainage_fraction=mo['drainage_fraction'], vm_skin_p99_kPa=v['vm_skin_p99']*1e3, vm_sil_p99_kPa=v['vm_sil_p99']*1e3,
                     strain_energy_uJ_per_cell=(v['Wstrain_skin']+v['Wstrain_sil'])*1e3, load_balance=m['load_balance'], moist_pinn_vs_fv_relL2=mo['pinn_vs_fv_rel_L2']))
import csv
with open(f"{out}/metrics_table.csv", 'w', newline='') as fh:
    wtr = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); wtr.writeheader(); wtr.writerows(rows)
json.dump(rows, open(f"{out}/metrics_table.json", 'w'), indent=1)
print(json.dumps(rows, indent=1))
