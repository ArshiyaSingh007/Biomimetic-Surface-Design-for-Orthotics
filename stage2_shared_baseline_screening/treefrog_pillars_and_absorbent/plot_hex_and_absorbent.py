"""Figures + metrics table for v2/new_ideas. Usage: python plots.py <rundir> <figdir>"""
import sys, pickle, json, os, math
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
RUN, FIG = sys.argv[1], sys.argv[2]; os.makedirs(FIG, exist_ok=True)
G = [g for g in ("smooth", "hex", "hyb") if os.path.exists(f"{RUN}/raw_{g}.pkl")]
D = {g: pickle.load(open(f"{RUN}/raw_{g}.pkl", "rb")) for g in G}
NAME = dict(smooth="flat silicone", hex="hex pillars", hyb="hex + absorbent")
COL = dict(smooth="#555", hex="#1b7f79", hyb="#c25b1a")
P = D[G[0]]["R"]["params"]; Lx = D[G[0]]["R"]["cell_mm"][0]; Ly = D[G[0]]["R"]["cell_mm"][1]
ext = [0, Lx, 0, Ly]
BR = ("dry", "wet_fall", "wet_rise")

# ---- metrics table
rows = []
for g in G:
    R = D[g]["R"]
    for b in BR:
        f = R["stageB"][b]
        rows.append(dict(design=g, branch=b, mu_eff=f["mu_eff"], gross_slip=R["gross_slip"][b], slip_frac=f["slip_fraction_of_contact"], load_ratio=f["load_ratio"],
                         peak_p_kPa=f["peak_pressure_kPa"], p99_p_kPa=f["p99_pressure_kPa"], mean_contact_p_kPa=f["mean_contact_pressure_kPa"], contact_fraction=f["contact_fraction"],
                         skin_vm_p99_kPa=f["skin_vm_p99_kPa"], skin_vm_max_kPa=f["skin_vm_max_kPa"],
                         moisture_rel_flat=R["moisture"]["accumulation_rel_smooth"], moisture_pinn_vs_fd_L2=R["moisture"]["pinn_vs_fd_rel_L2"], mean_s_for_mu=R["moisture"]["mean_s_for_mu"]))
import csv
with open(f"{RUN}/metrics_table.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
json.dump(rows, open(f"{RUN}/metrics_table.json", "w"), indent=1, default=float)

def im(ax, A, title, cmap="viridis", vmin=None, vmax=None, cb="", mask=None):
    A = np.where(mask, A, np.nan) if mask is not None else A
    h = ax.imshow(A.T, origin="lower", extent=ext, cmap=cmap, vmin=vmin, vmax=vmax, aspect="equal"); ax.set_title(title, fontsize=8)
    ax.set_xlabel("x (mm)", fontsize=7); ax.set_ylabel("y (mm)", fontsize=7); ax.tick_params(labelsize=6)
    c = plt.colorbar(h, ax=ax, fraction=0.05); c.ax.tick_params(labelsize=6); c.set_label(cb, fontsize=6)

# ---- 1 geometry
fig, ax = plt.subplots(1, len(G), figsize=(3.6 * len(G), 4.2))
ax = np.atleast_1d(ax)
for a, g in zip(ax, G):
    im(a, D[g]["M"]["c"], f"{NAME[g]}: skin-contact map (1 = silicone top)", "Greys_r", 0, 1)
fig.suptitle("Plan view of the periodic cell (0.6 x 1.04 mm). hex: pillars R_in=0.25, gap 0.1, height 0.3 mm. hyb: channels filled with absorbent.", fontsize=8)
plt.tight_layout(); plt.savefig(f"{FIG}/geometry.png", dpi=130); plt.close()

# ---- 2 contact / shear maps (wet_fall final and dry)
for br in ("dry", "wet_fall"):
    fig, ax = plt.subplots(3, len(G), figsize=(3.6 * len(G), 10))
    ax = np.array(ax).reshape(3, len(G))
    for j, g in enumerate(G):
        B = D[g]["B"][br]; ms = D[g]["cA"]["mask"] > .5 if g == "hex" else None
        im(ax[0, j], B["p"] * 1e3, f"{NAME[g]}: contact pressure", "viridis", 0, None, "kPa", ms)
        im(ax[1, j], np.linalg.norm(B["tau"], axis=-1) * 1e3, "shear traction |tau|", "magma", 0, None, "kPa", ms)
        im(ax[2, j], B["mu"], "local mu used", "cividis", None, None, "mu", None)
    fig.suptitle(f"Contact fields at gross slip, friction case '{br}'", fontsize=9)
    plt.tight_layout(); plt.savefig(f"{FIG}/contact_shear_maps_{br}.png", dpi=120); plt.close()

# ---- 3 deformation / stress slices (wet_fall final)
for g in G:
    S = D[g]["B"]["wet_fall"]["slices"]["ycentre"]; F, xs, zs = S
    fig, ax = plt.subplots(1, 4, figsize=(15, 4))
    for a, (k, t, cm) in zip(ax, (("ux", "u_x (mm), shear", "RdBu_r"), ("uz", "u_z (mm), normal", "RdBu_r"), ("vm", "von Mises (MPa)", "inferno"), ("W", "strain energy density (MPa)", "viridis"))):
        h = a.imshow(F[k].T, origin="lower", extent=[xs[0], xs[-1], zs[0], zs[-1]], aspect="auto", cmap=cm, vmax=np.nanpercentile(F[k], 99.5) if k in ("vm", "W") else None)
        a.set_title(f"{NAME[g]}: {t}", fontsize=8); a.set_xlabel("x (mm)"); a.set_ylabel("z (mm); skin above z=0.3"); plt.colorbar(h, ax=a, fraction=0.05)
    plt.tight_layout(); plt.savefig(f"{FIG}/deformation_stress_slices_{g}.png", dpi=120); plt.close()

# ---- 4 normal-load slices + residual (stage A)
fig, ax = plt.subplots(len(G), 3, figsize=(12, 3.6 * len(G))); ax = np.array(ax).reshape(len(G), 3)
for i, g in enumerate(G):
    F, xs, zs = D[g]["slA"]["ycentre"]
    for a, (k, t, cm) in zip(ax[i], (("uz", "u_z (mm)", "RdBu_r"), ("vm", "von Mises (MPa)", "inferno"), ("res", "equilibrium residual |div P| (MPa/mm)", "magma"))):
        h = a.imshow(F[k].T, origin="lower", extent=[xs[0], xs[-1], zs[0], zs[-1]], aspect="auto", cmap=cm, vmax=np.nanpercentile(F[k], 99.5) if k != "uz" else None)
        a.set_title(f"{NAME[g]} normal load: {t}", fontsize=8); plt.colorbar(h, ax=a, fraction=0.05)
plt.tight_layout(); plt.savefig(f"{FIG}/normal_load_slices_and_residual.png", dpi=120); plt.close()

# ---- 5 moisture
fig, ax = plt.subplots(2, len(G) + 1, figsize=(3.6 * (len(G) + 1), 7.5))
for j, g in enumerate(G):
    M = D[g]["M"]; mref = D[g]["R"]["moisture"]["m_ref_smooth"]
    im(ax[0, j], M["fd_T"] / mref, f"{NAME[g]}: m(T)/m_ref, finite volume", "Blues", 0, 1, "relative")
    im(ax[1, j], (M["mT"] - M["fd_T"]) / mref, "PINN - FV (relative)", "RdBu_r", -0.1, 0.1, "")
for g in G:
    M = D[g]["M"]; mref = D[g]["R"]["moisture"]["m_ref_smooth"]
    ax[0, -1].plot(M["times"], M["fd_mean"] / mref, color=COL[g], label=f"{NAME[g]} FV"); ax[0, -1].plot(M["times"], M["mean_t"] / mref, "--", color=COL[g])
ax[0, -1].set_title("cell-mean moisture vs time (solid FV, dashed PINN)", fontsize=8); ax[0, -1].legend(fontsize=6); ax[0, -1].set_xlabel("s")
for g in G: ax[1, -1].semilogy(D[g]["M"]["hist"], color=COL[g], label=NAME[g])
ax[1, -1].set_title("moisture PINN loss", fontsize=8); ax[1, -1].legend(fontsize=6)
plt.tight_layout(); plt.savefig(f"{FIG}/moisture.png", dpi=120); plt.close()

# ---- 6 loss curves
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
for g in G:
    ax[0].semilogy(np.abs(D[g]["histA"]) + 1e-6, color=COL[g], label=NAME[g])
    for b, ls in zip(BR, ("-", "--", ":")): ax[1].semilogy(np.abs(D[g]["B"][b]["hist"]) + 1e-6, ls, color=COL[g], lw=.8, label=f"{NAME[g]} {b}" if True else None)
ax[0].set_title("Stage A (normal load): |E/E0|", fontsize=8); ax[1].set_title("Stage B (shear ramp): |E/E0|; spikes = new displacement step", fontsize=8); ax[1].legend(fontsize=5, ncol=3)
plt.tight_layout(); plt.savefig(f"{FIG}/loss_curves.png", dpi=120); plt.close()

# ---- 7 comparison
fig, ax = plt.subplots(1, 4, figsize=(16, 3.8)); x = np.arange(3); wd = 0.8 / len(G)
for i, g in enumerate(G):
    R = D[g]["R"]
    ax[0].bar(x + i * wd, [R["stageB"][b]["mu_eff"] for b in BR], wd, color=COL[g], label=NAME[g])
    ax[1].bar(x + i * wd, [R["stageB"][b]["p99_pressure_kPa"] for b in BR], wd, color=COL[g])
    ax[2].bar(x + i * wd, [R["stageB"][b]["skin_vm_p99_kPa"] for b in BR], wd, color=COL[g])
    ax[3].bar([i], [R["moisture"]["accumulation_rel_smooth"]], 0.6, color=COL[g])
for a, t in zip(ax, ("effective mu at gross slip", "p99 contact pressure (kPa)", "p99 skin von Mises near interface (kPa)", "moisture accumulation / flat (FV)")):
    a.set_title(t, fontsize=8)
for a in ax[:3]: a.set_xticks(x + wd * (len(G) - 1) / 2); a.set_xticklabels(BR, fontsize=7)
ax[3].set_xticks(range(len(G))); ax[3].set_xticklabels([NAME[g] for g in G], fontsize=7, rotation=10); ax[0].legend(fontsize=6)
plt.tight_layout(); plt.savefig(f"{FIG}/design_vs_flat.png", dpi=130); plt.close()
print(open(f"{RUN}/metrics_table.csv").read())
