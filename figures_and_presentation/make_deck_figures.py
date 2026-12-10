"""Figures for the toe-separator deck (Calibri-metric Carlito font, deck palette)."""
import json, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch, Polygon, RegularPolygon, Rectangle, FancyBboxPatch, Circle, Ellipse
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image

for f in font_manager.findSystemFonts():
    if 'Carlito' in f: font_manager.fontManager.addfont(f)
plt.rcParams.update({'font.family': 'Carlito', 'font.size': 13, 'axes.spines.top': False, 'axes.spines.right': False})
NAVY, GOLD, ORANGE, GREY, INK, LIGHT = '#2A528B', '#A8790E', '#E8871E', '#8C8C8C', '#1B1B1B', '#E1E6EC'
SEQ = LinearSegmentedColormap.from_list('seq', ['#ffffff', '#cce3fd', '#9dc8f7', '#6aabf1', '#338ced', '#2370cd', '#1757ac', '#0e3d7e'])
OUT = '/home/claude/deck/img/'

def arrow(ax, p0, p1, color=NAVY, lw=3.5, ms=26, style='-|>', ls='-'):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle=style, mutation_scale=ms, lw=lw, color=color, linestyle=ls, shrinkA=0, shrinkB=0))

# ---------------- 1. loading illustration: (a) render, (b) section ----------------
sep = np.array(Image.open(OUT + 'separator_clean.png'))
fig = plt.figure(figsize=(12.4, 5.6), dpi=200)
axA = fig.add_axes([0.0, 0.0, 0.46, 1.0]); axB = fig.add_axes([0.52, 0.06, 0.46, 0.88])
H, W = sep.shape[:2]
axA.imshow(sep, extent=[0, W, H, 0]); axA.set_xlim(-330, W + 330); axA.set_ylim(H + 90, -60); axA.axis('off')
# contact patch on the front face, centred on the waist (tilted like the body)
patch = FancyBboxPatch((-115, -95), 230, 190, boxstyle='round,pad=0,rounding_size=30', fc=ORANGE, ec='#B35F00', lw=2, alpha=0.55)
tr = matplotlib.transforms.Affine2D().rotate_deg(14).translate(380, 515) + axA.transData
patch.set_transform(tr); axA.add_patch(patch)
axA.text(380, 515, 'contact\npatch', ha='center', va='center', fontsize=15, color='#5A2E00', fontweight='bold', rotation=14)
arrow(axA, (-250, 760), (255, 585), lw=5, ms=34)
axA.text(-300, 830, 'Toe pushes in\n(squeeze 1 mm)', fontsize=16, color=NAVY, fontweight='bold', ha='left', va='top')
arrow(axA, (560, 690), (585, 360), color=GOLD, lw=5, ms=34)
axA.text(745, 520, 'Toe slides\nalong height\n(1 mm)', fontsize=16, color=GOLD, fontweight='bold', va='center')
axA.plot([140, 640], [835, 835], color=INK, lw=3)
for x in np.arange(150, 640, 30): axA.plot([x, x - 22], [835, 870], color=INK, lw=1.5)
axA.text(390, 905, 'Base end held fixed', ha='center', va='top', fontsize=15, color=INK)
axA.text(380, -40, 'Top end free', ha='center', va='bottom', fontsize=15, color=INK)

# (b) section through the separator and one skin pad (exact CAD profile)
z = np.linspace(-10, 10, 200); a = 7.5 + 2.5 * (z / 10) ** 2
axB.fill_betweenx(z, -a, a, color='#DCDCDC', ec='#9A9A9A', lw=1.5)
# bent separator (leans away from the pad): exaggerated outline
lean = 0.9 * ((z + 10) / 20) ** 1.6 * 2.2
axB.plot(a - lean, z, color=NAVY, lw=2, ls='--'); axB.plot(-a - lean, z, color=NAVY, lw=2, ls='--')
axB.text(-17.5, 3.0, 'separator\nleans away\nfrom the pad\n(dashed,\nexaggerated)', fontsize=12.5, color=NAVY, ha='left', va='center')
# skin slab (stylised) on the +x side, inner face following the separator where it touches
zs = np.linspace(-6, 6, 50); xin = np.maximum(7.5, 7.5 + 2.5 * (zs / 10) ** 2)
axB.fill(np.r_[xin, np.full(50, 11.0)[::-1]], np.r_[zs, zs[::-1]], color='#F3C9A0', ec='#B35F00', lw=1.5)
axB.text(9.3, 0, 'skin', rotation=90, ha='center', va='center', fontsize=14, color='#6B3A00', fontweight='bold')
# pressure bars along the face: higher near the base (from the matched model)
zp = np.linspace(-5.5, 5.5, 8); pp = np.interp(zp, [-6, -4.5, -1.5, 0, 3, 6], [150, 60, 47, 37, 27, 19])
for zz, p in zip(zp, pp):
    xs = 7.5 + 2.5 * (zz / 10) ** 2
    axB.add_patch(FancyArrowPatch((xs + 0.02 + p / 45, zz), (xs + 0.02, zz), arrowstyle='-|>', mutation_scale=10, lw=1.6, color=ORANGE))
arrow(axB, (14.6, 2.5), (11.2, 2.5), lw=3.5, ms=24); axB.text(14.8, 2.5, 'Fn: squeeze\n(normal force)', fontsize=13, color=NAVY, va='center', fontweight='bold')
arrow(axB, (12.0, -4.5), (12.0, -0.8), color=GOLD, lw=3.5, ms=24); axB.text(12.7, -2.8, 'Ft: slide\n(friction force)', fontsize=13, color=GOLD, va='center', fontweight='bold')
axB.text(14.0, -7.6, 'orange arrows:\ncontact pressure,\nlargest near the base', fontsize=12, color='#B35F00', va='center')
axB.plot([-11, 11], [-10, -10], color=INK, lw=3)
for x in np.arange(-10.5, 11, 1.0): axB.plot([x, x - 0.6], [-10, -10.9], color=INK, lw=1.2)
axB.text(0, -11.4, 'fixed base', ha='center', va='top', fontsize=13)
axB.set_xlim(-18, 24.5); axB.set_ylim(-12.8, 11.5); axB.set_aspect('equal'); axB.axis('off')
fig.savefig(OUT + 'loading.png', transparent=True, bbox_inches='tight', pad_inches=0.05); plt.close(fig)

# ---------------- 2. texture tiles (top view schematics, same style) ----------------
def tile(name, draw):
    fig, ax = plt.subplots(figsize=(2.6, 2.6), dpi=200)
    ax.add_patch(Rectangle((0, 0), 10, 10, fc='#ECECEC', ec='none'))
    draw(ax); ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.set_aspect('equal'); ax.axis('off')
    fig.savefig(OUT + f'tile_{name}.png', bbox_inches='tight', pad_inches=0.02); plt.close(fig)

def cactus(ax):   # rounded slots, staggered, running to the edge (drainage direction = vertical)
    for i, x in enumerate(np.arange(1.0, 10, 2.0)):
        off = 0 if i % 2 == 0 else 1.6
        for y in np.arange(-1 + off, 11, 3.2):
            ax.add_patch(FancyBboxPatch((x - 0.35, y), 0.7, 2.4, boxstyle='round,pad=0,rounding_size=0.35', fc=NAVY, ec='none'))
def hexes(ax, fill=None):
    if fill: ax.add_patch(Rectangle((0, 0), 10, 10, fc=fill, ec='none'))
    r = 1.35; dx = r * np.sqrt(3)
    for j, y in enumerate(np.arange(0, 11.5, 1.5 * r)):
        for x in np.arange(-dx, 11.5, dx):
            ax.add_patch(RegularPolygon((x + (dx / 2 if j % 2 else 0), y), 6, radius=r * 0.78, fc='#9AA7B8' if not fill else '#C9D2DE', ec='none'))
def hybrid(ax): hexes(ax, fill=ORANGE)
def lattice(ax):
    for v in np.arange(0.5, 10, 1.6):
        ax.add_patch(Rectangle((v, 0), 0.45, 10, fc='#9AA7B8', ec='none')); ax.add_patch(Rectangle((0, v), 10, 0.45, fc='#9AA7B8', ec='none'))
def snake(ax):
    for j, y in enumerate(np.arange(-1, 11, 1.6)):
        for x in np.arange(-1, 11, 2.2):
            xo = x + (1.1 if j % 2 else 0)
            ax.add_patch(Polygon([[xo, y], [xo + 1.1, y + 1.5], [xo + 2.2, y]], closed=True, fc='#B9A06A', ec='#7A6634', lw=1))
def beetle(ax):
    for j, y in enumerate(np.arange(0.8, 10, 1.9)):
        for x in np.arange(0.8 + (0.95 if j % 2 else 0), 10, 1.9):
            ax.add_patch(Circle((x, y), 0.5, fc='#6B6B6B', ec='none'))
for n, f in [('cactus', cactus), ('hybrid', hybrid), ('hex', lambda ax: hexes(ax)), ('lattice', lattice), ('snake', snake), ('beetle', beetle)]:
    tile(n, f)

# ---------------- 3. sweat film: flat vs cactus slots (shared scale) ----------------
F = np.load('/home/claude/archive/v2/cactus/results/flat_moisture_dry.npz'); S = np.load('/home/claude/archive/v2/cactus/results/slots_moisture_dry.npz')
ref = F['w'].mean(); vmax = 100 * max(F['w'].max(), S['w'].max()) / ref
fig, axs = plt.subplots(1, 2, figsize=(6.4, 5.4), dpi=200, constrained_layout=True)
for ax, D, t in [(axs[0], F, 'Flat silicone\nmean 100%'), (axs[1], S, f'Cactus slots\nmean {100*S["w"].mean()/ref:.0f}%')]:
    im = ax.pcolormesh(D['x'], D['y'], 100 * D['w'].T / ref, cmap=SEQ, vmin=0, vmax=vmax, shading='auto')
    if D is S: ax.contour(D['x'], D['y'], D['h'].T, levels=[0.05], colors=[ORANGE], linewidths=2)
    ax.set_title(t, fontsize=15, loc='left'); ax.set_aspect('equal'); ax.set_xlabel('across (mm)', fontsize=12)
    ax.tick_params(labelsize=11)
axs[0].set_ylabel('along the slots, towards the edge (mm)', fontsize=12)
cb = fig.colorbar(im, ax=axs, shrink=0.85); cb.set_label('sweat held (% of flat-silicone mean)', fontsize=12); cb.ax.tick_params(labelsize=11)
fig.savefig(OUT + 'sweat_maps.png', bbox_inches='tight', pad_inches=0.05, transparent=True); plt.close(fig)
print('mean films', F['w'].mean(), S['w'].mean())

# ---------------- 4. Abaqus vs matched PINN pressure maps ----------------
A = np.load('/home/claude/match/abq/abaqus_maps.npz'); M = np.load('/home/claude/match/runs/parab_s0/maps.npz')
Pa = A['P_sq'][:, ::-1]; Pp = np.clip(M['sq100_Pstress'], 0, None)
vmax = max(Pa.max(), Pp.max())
y = np.linspace(-8.5, 8.5, 12); zz = np.linspace(-6, 6, 9)
fig, axs = plt.subplots(1, 2, figsize=(7.6, 4.6), dpi=200, constrained_layout=True)
for ax, m, t in [(axs[0], Pa, 'Abaqus'), (axs[1], Pp, 'Matched PINN')]:
    im = ax.pcolormesh(y, zz, m.T, cmap=SEQ, vmin=0, vmax=vmax, shading='nearest', edgecolors='white', linewidth=1)
    ax.set_title(f'{t}: {m[m > 0.5].mean():.0f} kPa average', fontsize=15, loc='left'); ax.set_aspect('equal')
    ax.set_xlabel('across the pad (mm)', fontsize=12); ax.tick_params(labelsize=11)
axs[0].set_ylabel('height (mm), base end at bottom', fontsize=12)
cb = fig.colorbar(im, ax=axs, shrink=0.8); cb.set_label('contact pressure (kPa)', fontsize=12); cb.ax.tick_params(labelsize=11)
fig.savefig(OUT + 'abq_maps.png', bbox_inches='tight', pad_inches=0.05); plt.close(fig)
print('done')
