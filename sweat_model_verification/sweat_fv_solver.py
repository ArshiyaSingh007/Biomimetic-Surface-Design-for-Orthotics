"""Same discretisation as slots/code/moisture_fv.py, but takes the gap field h directly (saved runs) so it can be re-solved
with other constants, grids and patch lengths.  div(Mob(h) grad w) - ke(h) w + S = 0, periodic in x, w=0 at y=0 and y=L."""
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sl
BASE = dict(S=1.7e-4, D0=2.0, h_ref=0.25, D_f=0.005, ke0=0.002, h_e=0.05, h0=0.002)

def solve_h(h, dx, dy, p, return_parts=False):
    nx, ny = h.shape
    Mob = p['D0']*(h/p['h_ref'])**3 + p['D_f']; ke = p['ke0']*h/(h+p['h_e'])
    idx = np.arange(nx*ny).reshape(nx, ny); rows, cols, vals = [], [], []
    def link(a, b, m):
        a, b, m = a.ravel(), b.ravel(), m.ravel(); rows.extend([a, b, a, b]); cols.extend([a, b, b, a]); vals.extend([m, m, -m, -m])
    hm = lambda a, b: 2*a*b/(a+b)
    I = np.repeat(np.arange(nx)[:, None], ny, 1); J = np.repeat(np.arange(ny)[None, :], nx, 0); ie = (I+1) % nx
    if nx > 1: link(idx[I, J], idx[ie, J], hm(Mob, Mob[ie, J])*dy/dx)
    link(idx[:, :-1], idx[:, 1:], hm(Mob[:, :-1], Mob[:, 1:])*dx/dy)
    bnd = np.zeros_like(Mob); bnd[:, 0] += 2*Mob[:, 0]*dx/dy; bnd[:, -1] += 2*Mob[:, -1]*dx/dy
    rows.append(idx.ravel()); cols.append(idx.ravel()); vals.append((ke*dx*dy + bnd).ravel())
    A = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(nx*ny, nx*ny))
    w = sl.spsolve(A.tocsc(), np.full(nx*ny, p['S']*dx*dy)).reshape(nx, ny)
    if not return_parts: return w
    evap = float((ke*w).sum()*dx*dy); edge = float((bnd*w).sum()); src = p['S']*nx*ny*dx*dy
    return w, dict(source=src, evaporation=evap, edge_outflow=edge)

def load(name, path=__import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)), '..', 'stage4_cactus_channel_family', 'runs')):
    d = np.load(f'{path}/{name}_moisture.npz'); return d['h'], d['x'], d['y'], d['w']
