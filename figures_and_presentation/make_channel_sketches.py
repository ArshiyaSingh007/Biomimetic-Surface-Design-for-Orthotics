"""Top-view sketches for the three slot designs: slots (navy), toe slide (gold), sweat path (blue), open edge (top)."""
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
for f in font_manager.findSystemFonts():
    if 'Carlito' in f: font_manager.fontManager.addfont(f)
plt.rcParams.update({'font.family': 'Carlito'})
NAVY, GOLD, BLUE, INK = '#2A528B', '#A8790E', '#2F9BE0', '#1B1B1B'
OUT = '/home/claude/deck/img/'

def arrow(ax, p0, p1, c, lw=3, ms=18, ls='-'):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle='-|>', mutation_scale=ms, lw=lw, color=c, linestyle=ls, shrinkA=0, shrinkB=0, zorder=5))

def base(ax):
    ax.add_patch(Rectangle((0, 0), 10, 10, fc='#ECECEC', ec='none'))
    ax.plot([0, 10], [10, 10], color=INK, lw=3, solid_capstyle='butt')
    ax.text(5, 10.35, 'open edge', ha='center', va='bottom', fontsize=21, color=INK, fontweight='bold')

def seg_slots(ax):
    for x in (2.5, 7.5):
        for y in (0.6, 3.9, 7.2):
            ax.add_patch(FancyBboxPatch((x - 0.45, y), 0.9, 2.4, boxstyle='round,pad=0,rounding_size=0.4', fc=NAVY, ec='none'))
        for y in (0.6, 3.9, 7.2):
            arrow(ax, (x, y + 0.35), (x, y + 2.05), BLUE, lw=2.2, ms=12)
        for yb in (3.0, 6.3):                       # solid strip between slots: sweat creeps slowly across it
            ax.plot([x, x], [yb + 0.05, yb + 0.85], color=BLUE, lw=2.2, ls=(0, (1.2, 1.6)), zorder=4)
            ax.text(x + 0.55, yb + 0.45, 'slow', fontsize=19, color='#4A4A4A', va='center', fontweight='bold')

def cont(ax):
    for x in (2.5, 7.5):
        ax.add_patch(Rectangle((x - 0.36, 0), 0.72, 10, fc=NAVY, ec='none'))
        arrow(ax, (x, 0.8), (x, 9.6), BLUE, lw=2.6, ms=16)

def tile(name, draw, slide):
    fig, ax = plt.subplots(figsize=(3.2, 3.55), dpi=220)
    base(ax); draw(ax)
    if slide == 'across': arrow(ax, (0.8, -0.9), (9.2, -0.9), GOLD, lw=3.5, ms=20)
    else: arrow(ax, (-0.9, 1.0), (-0.9, 9.0), GOLD, lw=3.5, ms=20)
    ax.set_xlim(-1.6, 10.6); ax.set_ylim(-1.7, 11.4); ax.set_aspect('equal'); ax.axis('off')
    fig.savefig(OUT + f'stage4_{name}.png', bbox_inches='tight', pad_inches=0.02, transparent=True); plt.close(fig)

tile('A', seg_slots, 'across'); tile('B', cont, 'across'); tile('C', seg_slots, 'along')
print('ok')
