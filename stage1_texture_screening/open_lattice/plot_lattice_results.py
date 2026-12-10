import pickle, sys, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
src, dst = sys.argv[1], sys.argv[2]
L = pickle.load(open(f"{src}/raw_lattice.pkl", "rb")); S = pickle.load(open(f"{src}/raw_smooth.pkl", "rb"))
P = L["R"]["params"]; p = P["pitch"]; w = P["strut"]; H = P["layers"] * p; tb = P["backing"]; ts = P["skin_t"]
ext = [0, p, 0, p]
def save(name): plt.savefig(f"{dst}/{name}.png", dpi=140, bbox_inches="tight"); plt.close()

# 1 geometry
fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
G = 400; g = (np.arange(G) + .5) / G * p
X, Y = np.meshgrid(g, g, indexing="ij")
band = lambda c: (c % p) < w
top = band(X) | band(Y)
ax[0].imshow(top.T, origin="lower", extent=ext, cmap="Greys"); ax[0].set_title("top plane (contact lands on dark)\nunit cell p=%.2f mm, w=%.2f mm" % (p, w))
nx = 300; xz = np.linspace(0, p, nx); zz = np.linspace(-tb, H, 400)
for k, (y0, ttl) in enumerate(((w / 2, "x-z section through strut row"), ((w + p) / 2, "x-z section through pocket"))):
    XX, ZZ = np.meshgrid(xz, zz, indexing="ij"); zeta = H - ZZ
    n = band(XX).astype(int) + band(np.full_like(XX, y0)).astype(int) + band(zeta).astype(int)
    sol = (ZZ < 0) | (n >= 2)
    ax[k + 1].imshow(sol.T, origin="lower", extent=[0, p, -tb, H], cmap="Greys", aspect="equal"); ax[k + 1].set_title(ttl)
    ax[k + 1].set_xlabel("x (mm)"); ax[k + 1].set_ylabel("z (mm)")
save("geometry")

def img(ax, a, title, cmap="viridis", unit="", vmin=None, vmax=None):
    im = ax.imshow(a.T, origin="lower", extent=ext, cmap=cmap, vmin=vmin, vmax=vmax); ax.set_title(title, fontsize=9)
    ax.set_xlabel("x (mm)"); ax.set_ylabel("y (mm)"); plt.colorbar(im, ax=ax, label=unit, fraction=.046)

# 2 contact maps
B = L["B"]; cA = L["cA"]
fig, ax = plt.subplots(2, 3, figsize=(14, 8))
img(ax[0, 0], cA["p"] * 1e3, "contact pressure, normal load (kPa)", "magma", "kPa")
img(ax[0, 1], (cA["p"] > L["tol"]).astype(float), "real contact (p > 1 kPa)", "Greys")
img(ax[0, 2], B["dry"]["p"] * 1e3, "contact pressure after shear (kPa)", "magma", "kPa")
img(ax[1, 0], np.hypot(*np.moveaxis(B["dry"]["tau"], -1, 0)) * 1e3, "shear traction |tau|, dry (kPa)", "viridis", "kPa")
img(ax[1, 1], np.hypot(*np.moveaxis(B["wet"]["tau"], -1, 0)) * 1e3, "shear traction |tau|, sweat-reduced mu (kPa)", "viridis", "kPa")
img(ax[1, 2], B["wet"]["mu"], "local friction coefficient (moisture-dependent)", "cividis", "mu")
save("contact_shear_maps")

# 3 field slices
fig, ax = plt.subplots(2, 4, figsize=(17, 8))
for r, case in enumerate(("ystrut", "ypocket")):
    sl, xs_, zs_ = B["dry"]["slices"][case]
    for c, (k, ttl, cm) in enumerate((("uz", "u_z (mm)", "RdBu_r"), ("ux", "u_x (mm), after shear", "RdBu_r"), ("vm", "von Mises (MPa)", "inferno"), ("W", "strain energy density (MJ/m3)", "plasma"))):
        a = ax[r, c]; im = a.imshow(sl[k].T, origin="lower", extent=[0, p, zs_[0], zs_[-1]], cmap=cm, aspect="equal"); plt.colorbar(im, ax=a, fraction=.046)
        a.set_title(f"{ttl}\n{'strut row y=w/2' if r == 0 else 'pocket y=(w+p)/2'}", fontsize=9); a.set_xlabel("x (mm)"); a.set_ylabel("z (mm)")
save("deformation_stress_slices")

# 3b normal-load only
fig, ax = plt.subplots(2, 4, figsize=(17, 8))
for r, case in enumerate(("ystrut", "ypocket")):
    sl, xs_, zs_ = L["slA"][case]
    for c, (k, ttl, cm) in enumerate((("uz", "u_z (mm), normal load only", "RdBu_r"), ("ux", "u_x (mm)", "RdBu_r"), ("vm", "von Mises (MPa)", "inferno"), ("res", "|div P| equilibrium residual (MPa/mm)", "gray_r"))):
        a = ax[r, c]; im = a.imshow(sl[k].T, origin="lower", extent=[0, p, zs_[0], zs_[-1]], cmap=cm, aspect="equal"); plt.colorbar(im, ax=a, fraction=.046)
        a.set_title(f"{ttl}\n{'strut row' if r == 0 else 'pocket'}", fontsize=9); a.set_xlabel("x (mm)"); a.set_ylabel("z (mm)")
save("normal_load_slices_and_residual")

# 4 moisture
M = L["M"]
fig, ax = plt.subplots(2, 3, figsize=(14, 8))
img(ax[0, 0], M["mT"], "moisture m(T=600 s), PINN (a.u.)", "Blues", "m")
img(ax[0, 1], M["fd_T"], "moisture m(T), finite-volume check", "Blues", "m")
img(ax[0, 2], M["mT"] - M["fd_T"], "PINN - FV", "RdBu_r", "m")
ax[1, 0].plot(M["times"] / 60, M["mean_t"], "-o", ms=3, label="PINN"); ax[1, 0].plot(M["times"] / 60, M["fd_mean"], "--", label="finite volume")
t = M["times"]; k = P["k_evap_c"]; ax[1, 0].plot(t / 60, P["s0"] * (1 - np.exp(-k * t)) / k, ":", label="smooth silicone (no drainage)")
ax[1, 0].set_xlabel("time (min)"); ax[1, 0].set_ylabel("mean moisture (a.u.)"); ax[1, 0].legend(fontsize=8); ax[1, 0].set_title("moisture accumulation")
img(ax[1, 1], M["c_smooth"], "contact mask used (smoothed)", "Greys")
img(ax[1, 2], np.abs(M["res"]), "|PDE residual|/s0 at T", "gray_r")
save("moisture")

# 5 loss curves
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
ax[0].semilogy(L["histA"] - L["histA"].min() + 1e-6); ax[0].set_title("lattice: stage A energy gap (E-E_min)/E0"); ax[0].set_xlabel("iteration (Adam then L-BFGS)")
for c in ("dry", "wet"):
    h = B[c]["hist"]; ax[1].semilogy(h - h.min() + 1e-6, label=c)
ax[1].set_title("lattice: stage B (shear) energy gap"); ax[1].legend(); ax[1].set_xlabel("iteration")
ax[2].semilogy(M["hist"]); ax[2].set_title("moisture PINN residual loss"); ax[2].set_xlabel("iteration")
save("loss_curves")

# 6 lattice vs smooth comparison
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
names = ["smooth", "lattice"]; sets = [S, L]
for i, c in enumerate(("dry", "wet")):
    ax[0].bar(np.arange(2) + i * .35, [s["R"]["stageB"][c]["mu_eff"] for s in sets], .35, label=c)
ax[0].set_xticks(np.arange(2) + .175); ax[0].set_xticklabels(names); ax[0].set_ylabel("effective friction coefficient"); ax[0].legend()
ax[1].bar(names, [1.0, L["R"]["moisture"]["accumulation_rel_smooth"]]); ax[1].set_ylabel("moisture accumulation (rel. to smooth)")
save("lattice_vs_smooth")
print("done")
