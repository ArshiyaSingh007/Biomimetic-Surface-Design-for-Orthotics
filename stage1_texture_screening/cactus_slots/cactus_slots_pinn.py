"""3D deep-energy PINN: periodic patch of cactus-inspired slots on a silicone separator pressed/sliding on skin.
Units: mm, MPa, s.  Both bodies Neo-Hookean (compressible).  Moisture: simplified thin-film energy PINN.
"""
import math, json, sys, time, numpy as np, torch
torch.set_num_threads(4); torch.manual_seed(0); np.random.seed(0)
dt = torch.float32

# ------------------------------------------------------------------ parameters
P = dict(Lx=1.0, Ly=1.5,                 # unit cell; x = sliding dir, y = slot axis / drainage dir
         slot_w=0.30, slot_l=1.20, slot_d=0.25, plan_fillet=0.05, edge_fillet=0.04,
         Hs=1.0, Hb=1.0,                 # skin / silicone slab thickness (patch-scale proxy)
         mu_sil=1.0, mu_skin=0.1, nu=0.47,
         p0=0.05, slide=0.5,             # nominal pressure (MPa=50 kPa), imposed top slide (mm)
         mu_c=0.40, tau_a=0.005, alpha_mu=0.5, alpha_a=0.5,  # Coulomb coeff, adhesive shear (MPa), wet reductions
         kn=500.0,                        # normal penalty MPa/mm
         # moisture
         S=1.7e-4, D0=2.0, h_ref=0.25, D_f=0.005, ke0=0.002, h_e=0.05, h0=0.002, w_half=0.005, n_tiles=3)

def lam_of(mu, nu): return 2*mu*nu/(1-2*nu)

class Geo:
    def __init__(s, p, d):
        s.p, s.d = p, d
    def sdf(s, x, y):
        p = s.p; cx, cy = p['Lx']/2, p['Ly']/2
        hx, hy, r = p['slot_w']/2, p['slot_l']/2, p['plan_fillet']
        yy = torch.remainder(y, p['Ly'])
        qx, qy = (x-cx).abs()-(hx-r), (yy-cy).abs()-(hy-r)
        return torch.sqrt(torch.clamp(qx,min=0)**2+torch.clamp(qy,min=0)**2+1e-12) + torch.clamp(torch.maximum(qx,qy),max=0) - r
    def H(s, x, y):                      # silicone top-surface height (0 on land, -d in slot floor)
        if s.d == 0: return torch.zeros_like(x)
        t = torch.clamp(-s.sdf(x,y)/s.p['edge_fillet'], 0, 1)
        return -s.d*t*t*(3-2*t)

class Net(torch.nn.Module):
    def __init__(s, p, zscale, K=6, W=96, D=4, yper=None):
        super().__init__(); s.p, s.K, s.zs = p, K, zscale; s.yper = yper or p['Ly']
        L = [torch.nn.Linear(4*K+1, W)] + [torch.nn.Linear(W, W) for _ in range(D-1)] + [torch.nn.Linear(W, 3)]
        s.L = torch.nn.ModuleList(L)
    def forward(s, x, y, z):
        k = torch.arange(1, s.K+1, dtype=dt)
        ax, ay = 2*math.pi*x[:,None]*k/s.p['Lx'], 2*math.pi*y[:,None]*k/s.p['Ly']
        f = torch.cat([ax.sin(), ax.cos(), ay.sin(), ay.cos(), (z/s.zs)[:,None]], 1)
        for l in s.L[:-1]: f = torch.tanh(l(f))
        return s.L[-1](f)

class Mech:
    def __init__(s, p, d):
        s.p, s.g = p, Geo(p, d); s.ns, s.nk = Net(p, p['Hb']), Net(p, p['Hs'])
        s.U = 0.05
    def us(s, x, y, z):                  # silicone displacement, fixed at z=-Hb
        return s.U*(z[:,None]+s.p['Hb'])/s.p['Hb']*s.ns(x,y,z)
    def uk(s, x, y, z):                  # skin displacement, u_x=slide at top z=Hs
        n = s.U*s.nk(x,y,z)
        fx = (s.p['Hs']-z)/s.p['Hs']     # u_x pinned to `slide` at the top, u_y/u_z free there (pressure load)
        return torch.stack([s.p['slide']+fx*n[:,0], n[:,1], n[:,2]], 1)
    def psi(s, fun, x, y, z, mu):
        X = torch.stack([x,y,z],1).requires_grad_(True)
        u = fun(X[:,0],X[:,1],X[:,2])
        G = torch.stack([torch.autograd.grad(u[:,i].sum(), X, create_graph=True)[0] for i in range(3)],1)
        F = G + torch.eye(3)
        J = torch.det(F); I1 = (F*F).sum((1,2)); lam = lam_of(mu, s.p['nu'])
        lnJ = torch.log(torch.clamp(J, min=1e-3))
        return mu/2*(I1-3) - mu*lnJ + lam/2*lnJ**2, J, F
    def sample(s, n):
        p = s.p
        x, y = torch.rand(n)*p['Lx'], torch.rand(n)*p['Ly']
        H = s.g.H(x,y)
        u = torch.rand(n); zs = -p['Hb'] + u*(H+p['Hb']); ws = (H+p['Hb'])*p['Lx']*p['Ly']/n
        zk = torch.rand(n)*p['Hs']; wk = torch.full((n,), p['Hs']*p['Lx']*p['Ly']/n)
        return (x,y,zs,ws), (x.flip(0),y.flip(0),zk,wk)
    def interface(s, n):
        x, y = torch.rand(n)*s.p['Lx'], torch.rand(n)*s.p['Ly']
        return x, y, s.p['Lx']*s.p['Ly']/n
    def iface_fields(s, x, y):
        H = s.g.H(x,y); z0 = torch.zeros_like(x)
        uk, us = s.uk(x,y,z0), s.us(x,y,H)
        gap = uk[:,2]-(H+us[:,2])      # skin bottom (z=0) minus silicone top (z=H); initial gap = -H >= 0
        dut = (uk[:,:2]-us[:,:2])
        return gap, dut
    def loss(s, x_s, x_k, xi, pbar, cbar, muloc, thetaloc):
        p = s.p
        ps, Js, _ = s.psi(s.us, x_s[0],x_s[1],x_s[2], p['mu_sil'])
        pk, Jk, _ = s.psi(s.uk, x_k[0],x_k[1],x_k[2], p['mu_skin'])
        Es, Ek = (ps*x_s[3]).sum(), (pk*x_k[3]).sum()
        gap, dut = s.iface_fields(xi[0], xi[1]); A = xi[2]
        pen = torch.relu(-gap)
        Ec = 0.5*p['kn']*(pen**2).sum()*A
        eps = 2e-3
        fmax = muloc*pbar + p['tau_a']*(1-p['alpha_a']*thetaloc)*cbar
        Ef = (fmax*torch.sqrt((dut**2).sum(1)+eps**2)).sum()*A
        # external work: pressure p0 on skin top (downward)
        xt, yt, At = xi[0], xi[1], xi[2]
        ukt = s.uk(xt, yt, torch.full_like(xt, p['Hs']))
        Wext = (-p['p0']*ukt[:,2]).sum()*At
        return Es+Ek+Ec+Ef-Wext, dict(Es=Es.item(), Ek=Ek.item(), Ec=Ec.item(), Ef=Ef.item(), W=Wext.item())
    def params(s): return list(s.ns.parameters())+list(s.nk.parameters())
    @torch.no_grad()
    def pc(s, x, y):
        gap, dut = s.iface_fields(x,y)
        pr = s.p['kn']*torch.relu(-gap)
        return gap, pr, dut

def train_mech(M, theta_fn, steps=4000, log=None, ema=0.995):
    """Adam on the incremental potential.  Friction/adhesion strengths use p, contact indicator evaluated on a
    slowly-moving EMA copy of the networks (lagged Coulomb iteration, damped)."""
    import copy
    p = M.p
    opt = torch.optim.Adam(M.params(), lr=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=5e-5)
    snap = copy.deepcopy(M)
    def lagged(x, y):
        gap, pr, _ = M.pc(x, y)                      # current net, detached (no grad) -> per-step Coulomb fixed point
        return pr, torch.clamp(pr/(0.02*p['p0']), 0, 1)
    def geom0(x, y):
        c0 = (M.g.H(x,y) > -1e-3).float()
        return p['p0']*c0/0.76 if M.g.d else p['p0']*c0, c0
    hist, t0 = [], time.time()
    for it in range(steps):
        xi = M.interface(4000)
        pbar, cbar = geom0(xi[0], xi[1]) if it < 200 else lagged(xi[0], xi[1])
        x_s, x_k = M.sample(4096)
        th = theta_fn(xi[0], xi[1]); mu = p['mu_c']*(1-p['alpha_mu']*th)
        L, parts = M.loss(x_s, x_k, xi, pbar, cbar, mu, th)
        opt.zero_grad(); (L*1e3).backward()
        torch.nn.utils.clip_grad_norm_(M.params(), 50.0)
        opt.step(); sched.step()
        with torch.no_grad():
            for a, b in zip(snap.params(), M.params()): a.mul_(ema).add_(b.detach(), alpha=1-ema)
        if it % 100 == 0:
            hist.append(dict(it=it, loss=L.item(), **parts))
            if log: print(f"  it {it} L={L.item():.5f} {parts} {time.time()-t0:.0f}s", file=log, flush=True)
    return hist
