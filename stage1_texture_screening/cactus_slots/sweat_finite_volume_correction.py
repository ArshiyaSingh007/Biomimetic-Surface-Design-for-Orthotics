"""Slot moisture PINN did not converge vs the finite-volume reference (rel L2 0.86).  Recompute moisture metrics and the
wet friction coefficient from the FV field (mechanics weights unchanged, so wet mu is a post-hoc re-evaluation)."""
import sys, os, json, numpy as np, torch, csv
sys.path.insert(0, os.path.dirname(__file__)); import cactus_slots_pinn as C
from cactus_slots_pinn import P
out = sys.argv[1]; p = dict(P); rows = json.load(open(f"{out}/metrics_table.json"))
for dsg, row in zip(['smooth', 'slots'], rows):
    M = C.Mech(p, p['slot_d'] if dsg == 'slots' else 0.0); W = torch.load(f"{out}/{dsg}_weights.pt")
    M.ns.load_state_dict(W['ns']); M.nk.load_state_dict(W['nk'])
    g = np.load(f"{out}/{dsg}_moisture_grid.npz"); ny = len(g['y']); nt = p['n_tiles']; w = g['w_fv']; h = g['h']
    mid = slice(ny//nt, 2*ny//nt)                       # middle tile (away from open ends)
    n = 120000; x, y = torch.rand(n)*p['Lx'], torch.rand(n)*p['Ly']
    ix = (x/p['Lx']*len(g['x'])).long().clamp(max=len(g['x'])-1); iy = (y/p['Ly']*(ny//nt)).long().clamp(max=ny//nt-1)
    wl = torch.tensor(w[:, mid][ix.numpy(), iy.numpy()], dtype=torch.float32); th = wl/(wl+p['w_half'])
    with torch.no_grad():
        gap, pr, dut = M.pc(x, y); c = torch.clamp(pr/(0.02*p['p0']), 0, 1)
        f = p['mu_c']*(1-p['alpha_mu']*th)*pr + p['tau_a']*(1-p['alpha_a']*th)*c
        tau = f[:, None]*dut/torch.sqrt((dut**2).sum(1, keepdim=True)+4e-6)
    row['friction_coeff_wet_FVmoisture'] = float(tau[:, 0].mean()/pr.mean())
    row['moisture_accumulation_um_FV'] = float(w.mean()*1e3)
    row['moisture_under_contact_um_FV'] = float(w[h <= 2*p['h0']].mean()*1e3)
    row['moisture_in_slots_um_FV'] = float(w[h > 2*p['h0']].mean()*1e3) if (h > 2*p['h0']).any() else None
    # evaporation / drainage from FV
    ke = p['ke0']*h/(h+p['h_e']); row['drainage_fraction_FV'] = float(max(0, 1-(ke*w).mean()/p['S']))
    row['moisture_PINN_converged'] = bool(row['moist_pinn_vs_fv_relL2'] < 0.05)
json.dump(rows, open(f"{out}/metrics_table.json", 'w'), indent=1)
with open(f"{out}/metrics_table.csv", 'w', newline='') as fh:
    wr = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); wr.writeheader(); wr.writerows(rows)
print(json.dumps(rows, indent=1))
