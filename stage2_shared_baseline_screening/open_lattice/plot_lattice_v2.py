"""Figures + metrics table for v2 lattice rerun.  Usage: python plots_v2.py <flat_rundir> <lattice_rundir> <figdir> <outdir>"""
import pickle, sys, json, csv, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
flat_dir, lat_dir, dst, out = sys.argv[1:5]
L = pickle.load(open(f"{lat_dir}/raw_lattice.pkl", "rb")); S = pickle.load(open(f"{flat_dir}/raw_smooth.pkl", "rb"))
P = L["R"]["params"]; p = P["pitch"]; w = P["strut"]; H = P["layers"] * p; tb = P["backing"]; ts = P["skin_t"]
ext = [0, p, 0, p]; CASES = ("dry", "wet_fall", "wet_rise"); COL = dict(dry="k", wet_fall="tab:blue", wet_rise="tab:red")
def save(name): plt.savefig(f"{dst}/{name}.png", dpi=140, bbox_inches="tight"); plt.close()
def img(ax, a, title, cmap="viridis", unit="", vmin=None, vmax=None):
    im = ax.imshow(a.T, origin="lower", extent=ext, cmap=cmap, vmin=vmin, vmax=vmax); ax.set_title(title, fontsize=9)
    ax.set_xlabel("x (mm)"); ax.set_ylabel("y (mm)"); plt.colorbar(im, ax=ax, label=unit, fraction=.046)
tm = lambda t: np.hypot(*np.moveaxis(t, -1, 0))

# 1 geometry
fig, ax = plt.subplots(1, 3, figsize=(13, 3.8)); G = 400; g = (np.arange(G) + .5) / G * p
X, Y = np.meshgrid(g, g, indexing="ij"); band = lambda c: (c % p) < w
ax[0].imshow((band(X) | band(Y)).T, origin="lower", extent=ext, cmap="Greys"); ax[0].set_title("top plane (contact lands on dark)\nunit cell p=%.2f mm, w=%.2f mm" % (p, w))
xz = np.linspace(0, p, 300); zz = np.linspace(-tb, H, 400)
for k, (y0, ttl) in enumerate(((w / 2, "x-z section through strut row"), ((w + p) / 2, "x-z section through pocket"))):
    XX, ZZ = np.meshgrid(xz, zz, indexing="ij"); n = band(XX).astype(int) + band(np.full_like(XX, y0)).astype(int) + band(H - ZZ).astype(int)
    ax[k + 1].imshow(((ZZ < 0) | (n >= 2)).T, origin="lower", extent=[0, p, -tb, H], cmap="Greys"); ax[k + 1].set_title(ttl); ax[k + 1].set_xlabel("x (mm)"); ax[k + 1].set_ylabel("z (mm)")
save("geometry")

# 2 friction curves (key figure)
fig, ax = plt.subplots(1, 3, figsize=(17, 4.6))
for gname, D, ls in (("lattice", L, "-"), ("flat control", S, "--")):
    for c in CASES:
        cu = D["R"]["curves"][c]; d = [m["d_skin_top_mm"] for m in cu]
        ax[0].plot(d, [m["mu_eff"] for m in cu], ls, marker="o", ms=3, color=COL[c], label=f"{gname}, {c}")
        ax[1].plot(d, [m["slip_fraction_of_contact"] for m in cu], ls, marker="o", ms=3, color=COL[c])
        ax[2].plot(d, [m["mean_slip_um"] for m in cu], ls, marker="o", ms=3, color=COL[c])
for v, c in ((0.6, "k"), (0.6 * P["fall_ratio"], "tab:blue"), (0.6 * P["rise_ratio"], "tab:red")): ax[0].axhline(v, color=c, lw=.5, ls=":")
ax[0].set_ylabel("mu_eff = shear force / normal load"); ax[1].set_ylabel("slip fraction (|tau| > 0.95 mu p)"); ax[2].set_ylabel("mean interface slip (um)"); ax[2].set_yscale("log")
for a in ax: a.set_xlabel("skin-top displacement (mm)")
ax[0].legend(fontsize=7); ax[0].set_title("friction curve to gross slip (dotted: local mu limits)", fontsize=9); ax[1].set_title("slip fraction", fontsize=9); ax[2].set_title("mean slip", fontsize=9)
save("friction_curves")

# 3 contact maps
B = L["B"]; cA = L["cA"]
fig, ax = plt.subplots(2, 4, figsize=(19, 8.5))
img(ax[0, 0], cA["p"] * 1e3, "contact pressure, normal load only (kPa)", "magma", "kPa")
img(ax[0, 1], (cA["p"] > L["tol"]).astype(float), "real contact (p > 5% of nominal)", "Greys")
img(ax[0, 2], B["dry"]["p"] * 1e3, "contact pressure at gross slip, dry (kPa)", "magma", "kPa")
img(ax[0, 3], B["dry"]["sat"], "sliding map, dry (1 = |tau| > 0.95 mu p)", "Greys", "", 0, 1)
img(ax[1, 0], tm(B["dry"]["tau"]) * 1e3, "shear traction |tau|, dry (kPa)", "viridis", "kPa")
img(ax[1, 1], tm(B["wet_fall"]["tau"]) * 1e3, "|tau|, falling mu(c) (kPa)", "viridis", "kPa")
img(ax[1, 2], tm(B["wet_rise"]["tau"]) * 1e3, "|tau|, rising mu(c) (kPa)", "viridis", "kPa")
img(ax[1, 3], B["wet_fall"]["mu"], "local mu, falling branch", "cividis", "mu")
save("contact_shear_maps")

# 4 slices at gross slip
fig, ax = plt.subplots(2, 4, figsize=(17, 8))
for r, case in enumerate(("ystrut", "ypocket")):
    sl, xs_, zs_ = B["dry"]["slices"][case]
    for c, (k, ttl, cm) in enumerate((("uz", "u_z (mm)", "RdBu_r"), ("ux", "u_x (mm), at gross slip", "RdBu_r"), ("vm", "von Mises (MPa)", "inferno"), ("W", "strain energy density (MJ/m3)", "plasma"))):
        a = ax[r, c]; im = a.imshow(sl[k].T, origin="lower", extent=[0, p, zs_[0], zs_[-1]], cmap=cm, aspect="equal"); plt.colorbar(im, ax=a, fraction=.046)
        a.set_title(f"{ttl}\n{'strut row y=w/2' if r == 0 else 'pocket y=(w+p)/2'}", fontsize=9); a.set_xlabel("x (mm)"); a.set_ylabel("z (mm)")
save("deformation_stress_slices")
fig, ax = plt.subplots(2, 4, figsize=(17, 8))
for r, case in enumerate(("ystrut", "ypocket")):
    sl, xs_, zs_ = L["slA"][case]
    for c, (k, ttl, cm) in enumerate((("uz", "u_z (mm), normal load only", "RdBu_r"), ("ux", "u_x (mm)", "RdBu_r"), ("vm", "von Mises (MPa)", "inferno"), ("res", "|div P| residual (MPa/mm)", "gray_r"))):
        a = ax[r, c]; im = a.imshow(sl[k].T, origin="lower", extent=[0, p, zs_[0], zs_[-1]], cmap=cm, aspect="equal"); plt.colorbar(im, ax=a, fraction=.046)
        a.set_title(f"{ttl}\n{'strut row' if r == 0 else 'pocket'}", fontsize=9); a.set_xlabel("x (mm)"); a.set_ylabel("z (mm)")
save("normal_load_slices_and_residual")

# 5 moisture
M = L["M"]
fig, ax = plt.subplots(2, 3, figsize=(14, 8))
img(ax[0, 0], M["mT"], "moisture m(T=600 s), PINN (a.u.)", "Blues", "m"); img(ax[0, 1], M["fd_T"], "m(T), finite-volume (used for mu(c))", "Blues", "m"); img(ax[0, 2], M["mT"] - M["fd_T"], "PINN - FV", "RdBu_r", "m")
ax[1, 0].plot(M["times"] / 60, M["mean_t"], "-o", ms=3, label="PINN"); ax[1, 0].plot(M["times"] / 60, M["fd_mean"], "--", label="finite volume")
t = M["times"]; k = P["k_evap_c"]; ax[1, 0].plot(t / 60, P["s0"] * (1 - np.exp(-k * t)) / k, ":", label="flat control (no drainage)")
ax[1, 0].set_xlabel("time (min)"); ax[1, 0].set_ylabel("mean moisture (a.u.)"); ax[1, 0].legend(fontsize=8); ax[1, 0].set_title("moisture accumulation")
img(ax[1, 1], L["sgrid"], "saturation s = m/m_flat in [0,1] (drives mu(c))", "Blues", "s", 0, 1); img(ax[1, 2], np.abs(M["res"]), "|PDE residual|/s0 at T", "gray_r")
save("moisture")

# 6 loss curves
fig, ax = plt.subplots(2, 3, figsize=(16, 8))
for i, (n, D) in enumerate((("lattice", L), ("flat", S))):
    ax[i, 0].semilogy(D["histA"] - D["histA"].min() + 1e-6); ax[i, 0].set_title(f"{n}: stage A energy gap"); ax[i, 0].set_xlabel("iteration")
    for c in CASES:
        h = D["B"][c]["hist"]; ax[i, 1].semilogy(h - h.min() + 1e-6, color=COL[c], label=c, lw=.7)
    ax[i, 1].set_title(f"{n}: stage B energy gap (all shear steps)"); ax[i, 1].legend(fontsize=8); ax[i, 1].set_xlabel("iteration")
ax[0, 2].semilogy(M["hist"]); ax[0, 2].set_title("moisture PINN residual loss"); ax[1, 2].axis("off")
save("loss_curves")

# 7 lattice vs flat
fig, ax = plt.subplots(1, 4, figsize=(19, 4.2)); x = np.arange(3)
for j, (n, D) in enumerate((("flat control", S), ("lattice", L))):
    ax[0].bar(x + j * .38, [D["R"]["stageB"][c]["mu_eff"] for c in CASES], .38, label=n)
ax[0].set_xticks(x + .19); ax[0].set_xticklabels(CASES); ax[0].set_ylabel("mu_eff at gross slip"); ax[0].legend(); ax[0].set_title("friction at gross slip")
ax[1].bar(["flat", "lattice"], [S["R"]["stageA"]["p99_pressure_kPa"], L["R"]["stageA"]["p99_pressure_kPa"]]); ax[1].set_title("p99 contact pressure (kPa), normal load")
ax[2].bar(["flat", "lattice"], [S["R"]["stageA"]["skin_vm_p99_kPa"], L["R"]["stageA"]["skin_vm_p99_kPa"]]); ax[2].set_title("skin von Mises p99 (kPa), normal load")
ax[3].bar(["flat", "lattice"], [1.0, L["R"]["moisture"]["accumulation_rel_smooth"]]); ax[3].set_title("moisture accumulation (rel. flat, FV)")
save("lattice_vs_smooth")

# metrics table
rows = []
for n, D in (("flat_control", S), ("lattice_SC_2layer", L)):
    R = D["R"]; r = dict(design=n)
    for c in CASES:
        f = R["stageB"][c]; r[f"mu_eff_{c}"] = f["mu_eff"]; r[f"gross_slip_{c}"] = R["gross_slip"][c]; r[f"slip_fraction_{c}"] = f["slip_fraction_of_contact"]
        r[f"d_gross_mm_{c}"] = f["d_skin_top_mm"]; r[f"load_ratio_{c}"] = f["load_ratio"]
    A = R["stageA"]; r.update(contact_fraction=A["contact_fraction"], peak_pressure_kPa=A["peak_pressure_kPa"], p99_pressure_kPa=A["p99_pressure_kPa"],
                              skin_vm_p99_kPa=A["skin_vm_p99_kPa"], skin_vm_max_kPa=A["skin_vm_max_kPa"], load_ratio_A=A["load_ratio"],
                              moisture_rel_flat_fv=R["moisture"]["accumulation_rel_smooth"], drain_fraction=R["moisture"]["drain_fraction_of_source"])
    rows.append(r)
r0, r1 = rows
for c in CASES: r1[f"ratio_lattice_over_flat_{c}"] = r1[f"mu_eff_{c}"] / r0[f"mu_eff_{c}"]
keys = list(dict.fromkeys(k for r in rows for k in r))
with open(f"{out}/metrics.csv", "w", newline="") as fh:
    wr = csv.DictWriter(fh, keys); wr.writeheader(); [wr.writerow(r) for r in rows]
json.dump(dict(lattice=L["R"], flat=S["R"]), open(f"{out}/results_full.json", "w"), indent=1, default=float)
print(json.dumps(rows, indent=1, default=float))
