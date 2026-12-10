"""Render the toe separator (exact SilicomeTrial2 CAD shape) with each texture on the waist band.
Textures use their simulated dimensions, all enlarged by the same factor K for visibility.
usage: python render_textures.py <out_dir> [names...] [--res N]"""
import sys, numpy as np, pyvista as pv
pv.OFF_SCREEN = True
OUT = sys.argv[1]
argv = sys.argv[2:]
if '--res' in argv: i = argv.index('--res'); argv = argv[:i] + argv[i + 2:]
args = argv
RES = int(sys.argv[sys.argv.index('--res') + 1]) if '--res' in sys.argv else 1600
K = 2.5                                    # texture enlargement factor (same for every texture)
H = 20.0; Z0, Z1, FADE = 3.0, 17.0, 0.6    # textured band on the waist
NPHI, NZ = 2400, 900
RF = 1.5                                   # end-rim fillet radius, as in Silicone_Plain_ToeSeparator.step

# ---------- base surface (CAD: ellipse 15 x 10 mm at the ends, scale 0.75 + 0.25 u^2) ----------
phi = np.linspace(0, 2 * np.pi, NPHI, endpoint=False)
z = np.linspace(0, H, NZ)
PHI, Z = np.meshgrid(phi, z, indexing='ij')
U = (Z - H / 2) / (H / 2); S = 0.75 + 0.25 * U ** 2
A, B = 15 * S, 10 * S
X0, Y0 = A * np.cos(PHI), B * np.sin(PHI)
# arc length around each ring, measured from the front of the +y face (phi = pi/2)
dX = np.diff(np.concatenate([X0, X0[:1]], 0), axis=0); dY = np.diff(np.concatenate([Y0, Y0[:1]], 0), axis=0)
ds = np.sqrt(dX ** 2 + dY ** 2); SARC = np.cumsum(ds, 0) - ds
i0 = np.argmin(np.abs(phi - np.pi / 2)); SARC = SARC - SARC[i0:i0 + 1]
NX, NY = X0 / A ** 2, Y0 / B ** 2; nn = np.sqrt(NX ** 2 + NY ** 2); NX, NY = NX / nn, NY / nn
band = np.clip((Z - Z0) / FADE, 0, 1) * np.clip((Z1 - Z) / FADE, 0, 1)
zc = Z - H / 2                              # height measured from the waist

def rrect(s, t, ls, lt, r):                # signed distance to a rounded rectangle centred at 0
    qs, qt = np.abs(s) - ls / 2 + r, np.abs(t) - lt / 2 + r
    return np.hypot(np.maximum(qs, 0), np.maximum(qt, 0)) + np.minimum(np.maximum(qs, qt), 0) - r

def wrap(v, p): return (v + p / 2) % p - p / 2
def soft(d, w=0.06): return 1 / (1 + np.exp(d / w))       # 1 inside (d<0), 0 outside

def hexgrid(s, t, pitch):                   # distance-to-nearest-centre in a hex lattice (rows along s)
    a = pitch; h = a * np.sqrt(3) / 2
    best = np.full(s.shape, np.inf); bs = np.zeros_like(s); bt = np.zeros_like(s)
    for off in (0.0, 0.5):
        tt = wrap(t - off * 2 * h, 2 * h); ss = wrap(s - off * a, a)
        d = np.hypot(ss, tt); m = d < best; best[m] = d[m]; bs[m] = ss[m]; bt[m] = tt[m]
    return bs, bt

def hexdist(ls, lt, R):                     # hex (pointy along t) signed distance, inradius R
    q = np.abs(np.stack([ls, lt]))
    d = np.maximum(q[0], q[0] * 0.5 + q[1] * np.sqrt(3) / 2)
    return d - R

s, t = SARC, zc
def tex(name):
    """returns radial offset (mm, + outward) and a 0..1 'absorbent' colour mask"""
    off = np.zeros_like(s); col = np.zeros_like(s)
    if name == 'cactus_A':                  # separate slots, long axis around the waist
        d = rrect(wrap(s, 1.5 * K), wrap(t, 1.0 * K), 1.2 * K, 0.30 * K, 0.10 * K); off = -0.25 * K * soft(d)
    elif name == 'cactus_B':                # continuous channels around the waist, same open area
        d = np.abs(wrap(t, 1.0 * K)) - 0.234 * K / 2; off = -0.25 * K * soft(d)
    elif name == 'cactus_C':                # separate slots, long axis along the height (slide direction)
        d = rrect(wrap(s, 1.0 * K), wrap(t, 1.5 * K), 0.30 * K, 1.2 * K, 0.10 * K); off = -0.25 * K * soft(d)
    elif name == 'snake':                   # overlapping scales with curved free edges, tips pointing down
        p = 0.30 * K * 1.5                  # scale pitch
        row = np.floor(t / p); ss = wrap(s - 0.5 * p * (row % 2), p)
        tt = t - row * p                    # 0..p from the bottom of the row
        edge = 0.45 * p * (ss / (p / 2)) ** 2          # U-shaped lower edge of each scale
        u = np.where(tt >= edge, tt - edge, tt - edge + p)   # height position within the scale above the edge
        off = 0.05 * K * 3.0 * (1 - np.clip(u / (1.2 * p), 0, 1))  # thick at the free edge, thinning upwards
    elif name == 'beetle':                  # hex array of rounded bumps
        bs, bt = hexgrid(s, t, 0.60 * K); r = np.hypot(bs, bt); Rb = 0.20 * K
        off = 0.15 * K * np.clip(1 - (r / Rb) ** 2, 0, 1) ** 2
    elif name in ('hex', 'hybrid'):         # tree-frog hex pillars separated by narrow channels
        bs, bt = hexgrid(s, t, 0.60 * K); d = hexdist(bs, bt, 0.25 * K)
        chan = 1 - soft(d, 0.03)
        if name == 'hex': off = -0.30 * K * chan
        else: col = chan                    # channels filled flush with absorbent
    elif name == 'lattice':                 # square strut grid over open cells
        cell = 0.60 * K; strut = 0.20 * K
        hole = np.maximum(np.abs(wrap(s, cell)), np.abs(wrap(t, cell))) - (cell - strut) / 2
        off = -0.45 * K * soft(-hole * -1, 0.04) * 0 - 0.45 * K * soft(hole, 0.04)
    return off * band, col * band

def render(name, path):
    off, col = tex(name)
    rim = RF - np.sqrt(np.clip(RF ** 2 - (RF - np.minimum(Z, H - Z)) ** 2, 0, None)) * (np.minimum(Z, H - Z) < RF) - RF * (np.minimum(Z, H - Z) >= RF)
    X = X0 + (off - rim) * NX; Y = Y0 + (off - rim) * NY      # rim: inward pull of the 1.5 mm end fillets
    grid = pv.StructuredGrid(np.concatenate([X, X[:1]], 0), np.concatenate([Y, Y[:1]], 0), np.concatenate([Z, Z[:1]], 0))
    c = np.concatenate([col, col[:1]], 0).ravel(order='F')
    dep = np.clip(-np.concatenate([off, off[:1]], 0).ravel(order='F') / (0.25 * K), 0, 1)
    sil, ab = np.array([236, 233, 226]) / 255, np.array([214, 150, 82]) / 255
    rgb = sil[None, :] * (1 - c[:, None]) + ab[None, :] * c[:, None]
    rgb = rgb * (1 - 0.38 * dep[:, None])
    grid.point_data['rgb'] = (rgb * 255).astype(np.uint8)
    surf = grid.extract_surface(algorithm='dataset_surface').triangulate()
    surf = surf.compute_normals(cell_normals=False, auto_orient_normals=False, consistent_normals=False)
    caps = []
    for zz in (0.0, H):                    # end faces
        th = np.linspace(0, 2 * np.pi, 400)
        disc = pv.Polygon(center=(0, 0, zz), radius=1, n_sides=400)
        k = 0 if zz == 0.0 else -1
        pts = np.c_[X[:, k], Y[:, k], np.full(X.shape[0], zz)]
        caps.append(pv.PolyData(pts, faces=np.r_[X.shape[0], np.arange(X.shape[0])]).triangulate())
    p = pv.Plotter(off_screen=True, window_size=(RES, RES), lighting='none')
    p.set_background('white')
    p.add_mesh(surf, scalars='rgb', rgb=True, smooth_shading=True, specular=0.25, specular_power=30, diffuse=0.8, ambient=0.22)
    for cp in caps: p.add_mesh(cp, color=(0.80, 0.79, 0.76), specular=0.2, diffuse=0.8, ambient=0.2)
    p.add_light(pv.Light(position=(30, 80, 95), focal_point=(0, 0, 10), intensity=0.75))
    p.add_light(pv.Light(position=(-80, 50, 40), focal_point=(0, 0, 10), intensity=0.35))
    p.add_light(pv.Light(position=(60, 20, 10), focal_point=(0, 0, 10), intensity=0.15))
    p.add_light(pv.Light(position=(0, -60, 90), focal_point=(0, 0, 10), intensity=0.2))
    p.camera.focal_point = (0, 0, 10); p.camera.position = (22, 62, 34); p.camera.up = (0, 0, 1)
    p.camera.view_angle = 30
    p.enable_anti_aliasing('ssaa')
    p.screenshot(path, transparent_background=True); p.close()

ALL = ['plain', 'cactus_A', 'cactus_B', 'cactus_C', 'snake', 'beetle', 'hex', 'hybrid', 'lattice']
for n in (args or ALL):
    render(n, f'{OUT}/separator_{n}.png'); print('rendered', n, flush=True)
