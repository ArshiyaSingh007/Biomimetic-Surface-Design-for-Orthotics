"""Steady thin-film sweat model, finite volume (the moisture PINN of v1 did not converge for slots and is not used).
 div(Mob(h) grad w) - ke(h) w + S = 0 ; periodic in x, w = 0 at the open ends y=0 and y=Lm (n_tiles tiles of the unit cell).
h = max(gap, h0) from the mechanics (gap between skin and silicone surface; ~h0 under contact)."""
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sl, torch

def solve(M, p, nx=64, ny_per=100):
    nt = p['n_tiles']; Lm = nt*p['Ly']; ny = ny_per*nt
    dx, dy = p['Lx']/nx, Lm/ny
    xs = (torch.arange(nx)+0.5)*dx; ys = (torch.arange(ny)+0.5)*dy
    X, Y = torch.meshgrid(xs, ys, indexing='ij')
    gap, _, _ = M.pc(X.reshape(-1), torch.remainder(Y.reshape(-1), p['Ly']))
    h = torch.clamp(gap, min=p['h0']).reshape(nx, ny).double().numpy()
    Mob = p['D0']*(h/p['h_ref'])**3 + p['D_f']; ke = p['ke0']*h/(h+p['h_e'])
    idx = np.arange(nx*ny).reshape(nx, ny)
    rows, cols, vals = [], [], []
    diag = ke*dx*dy
    def link(i0, j0, i1, j1, m):                       # symmetric conductance m between cells
        nonlocal diag
        a, b = idx[i0, j0].ravel(), idx[i1, j1].ravel(); mv = m.ravel()
        rows.extend([a, b, a, b]); cols.extend([a, b, b, a]); vals.extend([mv, mv, -mv, -mv])
    I = np.arange(nx)[:, None]*np.ones((1, ny), int); J = np.ones((nx, 1), int)*np.arange(ny)[None, :]
    ie = (I+1) % nx                                        # x neighbour (periodic)
    hm = lambda a, b: 2*a*b/(a+b)
    link(I, J, ie, J, hm(Mob, Mob[ie, J])*dy/dx)
    link(I[:, :-1], J[:, :-1], I[:, :-1], J[:, :-1]+1, hm(Mob[:, :-1], Mob[:, 1:])*dx/dy)
    bnd = np.zeros_like(Mob); bnd[:, 0] += 2*Mob[:, 0]*dx/dy; bnd[:, -1] += 2*Mob[:, -1]*dx/dy   # Dirichlet w=0 half-cell
    rows.append(idx.ravel()); cols.append(idx.ravel()); vals.append((diag+bnd).ravel())
    A = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(nx*ny, nx*ny))
    w = sl.spsolve(A.tocsc(), np.full(nx*ny, p['S']*dx*dy)).reshape(nx, ny)
    return xs.numpy(), ys.numpy(), w, h

def summary(w, h, p):
    ke = p['ke0']*h/(h+p['h_e']); cm = h <= 2*p['h0']
    return dict(w_mean_um=float(w.mean()*1e3), w_max_um=float(w.max()*1e3),
                w_under_contact_um=float(w[cm].mean()*1e3) if cm.any() else None,
                w_in_slots_um=float(w[~cm].mean()*1e3) if (~cm).any() else None,
                drainage_fraction=float(max(0, 1-(ke*w).mean()/p['S'])), contact_area_frac_grid=float(cm.mean()))

def theta_fn_from(w, p):
    """theta(x,y) look-up from the middle tile of the FV field (away from the open ends)."""
    nt = p['n_tiles']; ny = w.shape[1]; mid = torch.tensor(w[:, ny//nt:2*ny//nt], dtype=torch.float32)
    th = mid/(mid+p['w_half'])
    def f(x, y):
        ix = (x/p['Lx']*th.shape[0]).long().clamp(0, th.shape[0]-1); iy = (torch.remainder(y, p['Ly'])/p['Ly']*th.shape[1]).long().clamp(0, th.shape[1]-1)
        return th[ix, iy]
    return f
