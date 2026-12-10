"""Evaluate an Abaqus-matched PINN checkpoint the way the Abaqus reports were read.
usage: python post_abq.py <run_dir>   -> <run_dir>/post.json, <run_dir>/maps.npz"""
import sys, os, json, torch, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import abaqus_matched_pinn_model as M
torch.set_num_threads(2)
NY, NZ = 12, 9                                     # Abaqus skin-face node grid

def load(path):
    ck = torch.load(path)
    M.set_loft(ck['loft'])
    sep, skin = M.Net(), M.Net(); sep.load_state_dict(ck['sep']); skin.load_state_dict(ck['skin'])
    prev = None
    if ck['prev'] is not None:
        ps, pk = M.Net(), M.Net(); ps.load_state_dict(ck['prev']['sep']); pk.load_state_dict(ck['prev']['skin'])
        prev = (ps, pk, torch.tensor(ck['prev']['ubc']))
    return sep, skin, torch.tensor(ck['ubc'], dtype=torch.float64), prev, ck

def face_traction(skin, ubc, eta, xi, zeta):
    """traction exerted ON the skin across face zeta (0 inner, 1 outer), from the skin stress field.
    returns current-config traction vector * current area per unit param area (N / param-area)."""
    q = torch.stack([torch.full_like(eta, zeta), eta, xi], 1).requires_grad_(True)
    X, J = M.skin_map(q)
    F = M.F_skin(skin, q, J, ubc).detach()
    P = (2 * M.C10_K * (torch.det(F) ** (-2 / 3))[:, None, None]
         * (F - ((F * F).sum((-1, -2)) / 3)[:, None, None] * torch.linalg.inv(F).transpose(-1, -2))
         + (2 / M.D1_K) * ((torch.det(F) - 1) * torch.det(F))[:, None, None] * torch.linalg.inv(F).transpose(-1, -2))
    N0 = torch.linalg.cross(J[:, :, 1], J[:, :, 2])          # reference area normal * dA per param area (points +x)
    sgn = -1.0 if zeta == 0 else 1.0                         # outward normal of the skin body
    return (P @ (sgn * N0)[:, :, None])[:, :, 0], N0.norm(dim=1), sgn * N0 / N0.norm(dim=1, keepdim=True)

def grid(ny, nz, cell=False):
    if cell:
        e = (torch.arange(ny) + .5) / ny * 2 - 1; x = (torch.arange(nz) + .5) / nz * 2 - 1
    else:
        e = torch.linspace(-1, 1, ny); x = torch.linspace(-1, 1, nz)
    E, X = torch.meshgrid(e, x, indexing='ij')
    return E.reshape(-1), X.reshape(-1)

def trap_w(ny, nz):
    wy = np.ones(ny); wy[[0, -1]] = .5; wz = np.ones(nz); wz[[0, -1]] = .5
    return np.outer(wy, wz) * (2 / (ny - 1)) * (2 / (nz - 1))   # param-area weights

def evaluate(path):
    sep, skin, ubc, prev, ck = load(path)
    out = dict(stage=os.path.basename(path), ubc=ubc.tolist(), loft=ck['loft'], seed=ck['seed'])
    # ---- penalty contact pressure on node grid and fine grid ----
    def penalty(eta, xi):
        q, X, dA = M.surf_samples(eta, xi)
        gap, n, rel = M.contact_state(sep, skin, ubc, q, X)
        return (M.KN * torch.relu(-gap)).detach(), dA, gap.detach()
    e, x = grid(NY, NZ)
    p_node, dA_node, gap_node = penalty(e, x)
    P = 1e3 * p_node.reshape(NY, NZ).numpy()
    ef, xf = grid(120, 90, cell=True)
    p_f, dA_f, _ = penalty(ef, xf)
    wf = 4.0 / ef.numel()
    Fn_pen = (p_f * dA_f).sum().item() * wf
    contact_f = (p_f > 1e-4)
    # ---- stress-based traction on inner face (pressure and shear, like CPRESS/CSHEAR) ----
    t_in, a0, n_in = face_traction(skin, ubc, e, x, 0.0)
    tn = -(t_in * n_in).sum(1) / a0                            # compressive normal traction, MPa (ref area)
    tt = (t_in - (t_in * n_in).sum(1, keepdim=True) * n_in).norm(dim=1) / a0
    Pstress = 1e3 * tn.reshape(NY, NZ).numpy(); Shear = 1e3 * tt.reshape(NY, NZ).numpy()
    # ---- reaction force on the outer face (toe -> skin) ----
    t_out, _, _ = face_traction(skin, ubc, ef, xf, 1.0)
    R = (t_out.sum(0) * wf).tolist()
    t_inf, _, _ = face_traction(skin, ubc, ef, xf, 0.0)
    Cin = (t_inf.sum(0) * wf).tolist()                         # force from separator on skin (stress-based)
    inc = P > 0.5
    out['node_grid'] = dict(contact_nodes=int(inc.sum()), contact_node_fraction=float(inc.mean()),
                            cpress_mean_contact_kPa=float(P[inc].mean()) if inc.any() else 0.,
                            cpress_max_kPa=float(P.max()), cpress_mean_all_kPa=float(P.mean()),
                            stress_traction_mean_contact_kPa=float(Pstress[inc].mean()) if inc.any() else 0.,
                            shear_mean_contact_kPa=float(Shear[inc].mean()) if inc.any() else 0.,
                            Fn_nodal_trapezoid_N=float((P * 1e-3 * trap_w(NY, NZ) * dA_node.reshape(NY, NZ).numpy()).sum()))
    incs = Pstress > 0.5
    out['node_grid_stress'] = dict(contact_nodes=int(incs.sum()), contact_node_fraction=float(incs.mean()),
                                   cpress_mean_contact_kPa=float(Pstress[incs].mean()), cpress_max_kPa=float(Pstress.max()),
                                   shear_mean_contact_kPa=float(Shear[incs].mean()),
                                   Fn_nodal_trapezoid_N=float((np.clip(Pstress, 0, None) * 1e-3 * trap_w(NY, NZ) * dA_node.reshape(NY, NZ).numpy()).sum()))
    out['forces'] = dict(Fn_penalty_integral_N=Fn_pen, contact_area_fraction_fine=contact_f.double().mean().item(),
                         reaction_outer_face_N=R, separator_on_skin_stress_N=Cin,
                         skin_equilibrium_residual_N=[R[i] + Cin[i] for i in range(3)])
    # ---- skin stresses at Abaqus element-node layout (12 x 9 x 3), with element multiplicity ----
    zs = torch.tensor([0.0, 0.5, 1.0])
    Q = torch.stack(torch.meshgrid(zs, torch.linspace(-1, 1, NY), torch.linspace(-1, 1, NZ), indexing='ij'), -1).reshape(-1, 3)
    mult = torch.stack(torch.meshgrid(torch.tensor([1., 2, 1]), torch.tensor([1.] + [2.] * (NY - 2) + [1.]),
                                      torch.tensor([1.] + [2.] * (NZ - 2) + [1.]), indexing='ij'), -1).prod(-1).reshape(-1)
    Qg = Q.clone().requires_grad_(True); _, Jq = M.skin_map(Q)
    Fk = M.F_skin(skin, Qg, Jq, ubc).detach()
    sk = M.cauchy_abq(Fk, M.C10_K, M.D1_K)
    mis = 1e3 * M.mises(sk).numpy(); prs = -1e3 * sk.diagonal(dim1=-2, dim2=-1).sum(-1).numpy() / 3
    w = mult.numpy()
    rep = np.repeat(mis, w.astype(int)); repp = np.repeat(prs, w.astype(int))
    out['skin_stress_kPa'] = dict(n=int(w.sum()), mises_mean=float(rep.mean()), mises_p50=float(np.percentile(rep, 50)),
                                  mises_p99=float(np.percentile(rep, 99)), mises_max=float(rep.max()),
                                  pressure_mean=float(repp.mean()), J_min=float(torch.det(Fk).min()))
    # ---- separator stresses (volume samples) and deflection ----
    Xs, ws = M.sep_points(20000, 4242)
    Fs = (torch.eye(3) + M.grad_u(M.u_sep(sep, Xs), Xs)).detach()
    ms = 1e3 * M.mises(M.cauchy_abq(Fs, M.C10_S, M.D1_S)).numpy(); wv = ws.detach().numpy() if torch.is_tensor(ws) else np.full(len(ms), ws)
    order = np.argsort(ms); cw = np.cumsum(wv[order]) / wv.sum()
    out['sep_stress_kPa'] = dict(mises_mean=float((ms * wv).sum() / wv.sum()), mises_p50=float(ms[order][np.searchsorted(cw, .5)]),
                                 mises_p99=float(ms[order][np.searchsorted(cw, .99)]), mises_max=float(ms.max()))
    with torch.no_grad():
        pts = {'top_centre(0,0,10)': [0, 0, 10], 'waist_face(7.5,0,0)': [7.5, 0, 0],
               'face_z-6': [M.x_sep(torch.tensor([0.]), torch.tensor([-6.])).item(), 0, -6],
               'face_z+6': [M.x_sep(torch.tensor([0.]), torch.tensor([6.])).item(), 0, 6]}
        out['sep_disp_mm'] = {k: M.u_sep(sep, torch.tensor([v], dtype=torch.float64))[0].tolist() for k, v in pts.items()}
    maps = dict(P=P, Pstress=Pstress, Shear=Shear, gap0=(M.x_inner(8.5 * e, 6 * x) - M.x_sep(8.5 * e, 6 * x)).reshape(NY, NZ).numpy())
    pf = 1e3 * p_f.reshape(120, 90).numpy()
    return out, maps, pf

if __name__ == '__main__':
    run = sys.argv[1]
    res, allmaps = {}, {}
    for st in ['sq050', 'sq100', 'sl0675', 'sl050', 'sl100']:
        f = f'{run}/{st}.pt'
        if not os.path.exists(f): continue
        o, m, pf = evaluate(f)
        res[st] = o
        for k, v in m.items(): allmaps[f'{st}_{k}'] = v
        allmaps[f'{st}_Pfine'] = pf
        print(st, json.dumps(dict(o['node_grid'], **{k: o['forces'][k] for k in ('Fn_penalty_integral_N', 'reaction_outer_face_N')}), default=float))
    json.dump(res, open(f'{run}/post.json', 'w'), indent=1, default=float)
    np.savez(f'{run}/maps.npz', **allmaps)
