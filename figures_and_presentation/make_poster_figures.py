"""Poster versions of the figures: same content as the deck figures, labels ~1.5x larger."""
import re, sys
from PIL import Image, ImageDraw, ImageFont
import glob
SRC = open('/home/claude/deck/make_figs.py').read()
OUT = '/home/claude/poster/figs2/'
head = SRC[:SRC.index('# ---------------- 1. loading')]
load = SRC[SRC.index('# ---------------- 1. loading'):SRC.index("fig.savefig(OUT + 'loading.png'")]
abq = SRC[SRC.index('# ---------------- 4. Abaqus'):SRC.index("fig.savefig(OUT + 'abq_maps.png'")]
def scale(code, k):
    code = re.sub(r'fontsize=(\d+\.?\d*)', lambda m: f'fontsize={float(m.group(1))*k:.1f}', code)
    return re.sub(r'labelsize=(\d+\.?\d*)', lambda m: f'labelsize={float(m.group(1))*k:.1f}', code)
# loading: bigger labels, nudged so they don't collide
L = scale(load, 1.55)
L = L.replace("axA.text(-300, 830, 'Toe pushes in\\n(squeeze 1 mm)'", "axA.text(-330, 800, 'Toe pushes in\\n(squeeze 1 mm)'")
L = L.replace("axA.text(390, 905, 'Base end held fixed', ha='center', va='top'", "axA.text(660, 852, 'Base held\\nfixed', ha='left', va='center'")
L = L.replace("axA.plot([140, 640], [835, 835]", "axA.plot([240, 640], [835, 835]")
L = L.replace("for x in np.arange(150, 640, 30)", "for x in np.arange(250, 640, 30)")
L = L.replace("axA.text(745, 520, 'Toe slides\\nalong height\\n(1 mm)'", "axA.text(745, 470, 'Toe slides\\nupward\\n(1 mm)'")
L = L.replace("'separator\\nleans away\\nfrom the pad\\n(dashed,\\nexaggerated)'", "'separator\\nleans away\\n(dashed)'")
L = L.replace("axB.text(-17.5, 3.0,", "axB.text(-22.5, 3.0,")
L = L.replace("'orange arrows:\\ncontact pressure,\\nlargest near the base'", "'orange arrows:\\ncontact pressure,\\nhighest at the base'")
L = L.replace("axB.text(14.0, -7.6,", "axB.text(12.6, -10.0,")
L = re.sub(r"'skin', rotation=90, ha='center', va='center', fontsize=[\d.]+", "'skin', rotation=90, ha='center', va='center', fontsize=17", L)
L = L.replace("axB.set_xlim(-18, 24.5)", "axB.set_xlim(-23, 27.5)")
L = L.replace("axB.text(9.3, 0, 'skin'", "axB.text(9.25, 0, 'skin'")
# --- clean panel (b): drop the lean outline, pressure arrows and their notes; short force labels ---
Lb = L.split('\n'); keep = []
skip_block = False
for ln in Lb:
    if 'lean = 0.9' in ln or 'axB.plot(a - lean' in ln or "'separator\\nleans away" in ln or 'orange arrows' in ln or 'separator\nleans' in ln: continue
    if ln.startswith('zp = np.linspace(-5.5'): skip_block = True; continue
    if skip_block:
        if ln.startswith('for zz, p') or ln.startswith('    '): continue
        skip_block = False
    keep.append(ln)
L = '\n'.join(keep)
import re as _re
L = _re.sub(r"axB\.text\(14\.8, 2\.5, 'Fn: squeeze\\n\(normal force\)'", "axB.text(14.9, 2.5, 'Fn'", L)
L = _re.sub(r"axB\.text\(12\.7, -2\.8, 'Ft: slide\\n\(friction force\)'", "axB.text(12.8, -2.6, 'Ft'", L)
L = L.replace("axB.set_xlim(-23, 27.5)", "axB.text(0, 1.0, 'silicone\\nseparator', ha='center', va='center', fontsize=24, color='#1B1B1B')\naxB.set_xlim(-13, 19)")
L = L.replace("'Fn', fontsize=20.2", "'Fn', fontsize=34").replace("'Ft', fontsize=20.2", "'Ft', fontsize=34")
L = L.replace("arrow(axB, (14.6, 2.5), (11.2, 2.5), lw=3.5, ms=24)", "arrow(axB, (14.8, 2.5), (11.2, 2.5), lw=5, ms=34)").replace("arrow(axB, (12.0, -4.5), (12.0, -0.8), color=GOLD, lw=3.5, ms=24)", "arrow(axB, (12.2, -5.0), (12.2, -0.4), color=GOLD, lw=5, ms=34)")
L = L.replace("'skin', rotation=90, ha='center', va='center', fontsize=17", "'skin', rotation=90, ha='center', va='center', fontsize=22")
L = L.replace("'fixed base', ha='center', va='top', fontsize=20.2", "'fixed base', ha='center', va='top', fontsize=26")
A = scale(abq, 1.5).replace("f'{t}: {m[m > 0.5].mean():.0f} kPa average'", "f'{t}\\n{m[m > 0.5].mean():.0f} kPa mean'").replace("'height (mm), base end at bottom'", "'height (mm), base at bottom'").replace("cb.set_label('contact pressure (kPa)'", "cb.set_label('pressure (kPa)'").replace("figsize=(7.6, 4.6)", "figsize=(8.2, 5.0)")
exec(compile(head.replace("OUT = '/home/claude/deck/img/'", "OUT = '/home/claude/deck/img/'"), 'h', 'exec'))
exec(compile(L, 'load', 'exec'))
fig.savefig(OUT2 + 'loading.png' if False else '/home/claude/poster/figs2/loading.png', transparent=True, bbox_inches='tight', pad_inches=0.05); plt.close(fig)
exec(compile(A, 'abq', 'exec'))
fig.savefig('/home/claude/poster/figs2/abq_maps.png', bbox_inches='tight', pad_inches=0.05); plt.close(fig)

# render strips: bold titles only (no grey subtitles)
fb = glob.glob('/usr/share/fonts/**/Carlito-Bold.ttf', recursive=True)[0]
Bf = lambda n: ImageFont.truetype(fb, n)
NV, GD, GR, INKc = (44, 74, 99), (168, 121, 14), (110, 110, 110), (27, 27, 27)
def strip(items, cw, ch, lab, badge, path, center=True):
    capH = int(lab * 1.3) + 12
    S = Image.new('RGB', (len(items) * cw, ch + capH), 'white'); d = ImageDraw.Draw(S)
    top = int(badge * 1.6) + 16
    for k, (name, label, b) in enumerate(items):
        x = k * cw
        im = Image.open(f'/home/claude/poster/final/separator_{name}.png'); im.thumbnail((cw - 40, ch - top - 10))
        S.paste(im, (x + (cw - im.width) // 2, top + (ch - top - im.height) // 2), im)
        tw = d.textlength(label, font=Bf(lab)); assert tw < cw - 20, label
        d.text((x + (cw - tw) / 2, ch + 4), label, font=Bf(lab), fill=NV if b in ('WINNER', 'BEST') else INKc)
        col = {'WINNER': NV, 'BEST': NV, 'RUNNER-UP': GD}.get(b, GR); w = d.textlength(b, font=Bf(badge)) + badge * 1.3
        bx = x + (cw - w) / 2
        d.rounded_rectangle((bx, 6, bx + w, 6 + badge * 1.6), radius=badge * 0.8, fill=col); d.text((bx + badge * 0.65, 6 + badge * 0.25), b, font=Bf(badge), fill='white')
    S.save(path); print(path, S.size)
strip([('cactus_A', 'Cactus slots', 'WINNER'), ('hybrid', 'Absorbent channels', 'RUNNER-UP'), ('hex', 'Tree-frog pillars', 'LIMITATION'),
       ('lattice', 'Open lattice', 'LIMITATION'), ('snake', 'Snake scales', 'LIMITATION'), ('beetle', 'Beetle bumps', 'LIMITATION')],
      1155, 660, 96, 54, '/home/claude/poster/figs2/six_strip_wide.png')
strip([('cactus_B', 'Continuous channels', 'BEST'), ('cactus_A', 'Separate slots', 'FIRST DESIGN'), ('cactus_C', 'Slots turned', 'NO GAIN')],
      900, 640, 100, 54, '/home/claude/poster/figs2/cactus_family.png')
