"""v2: 3D deep-energy PINN, periodic patch of filleted cactus-inspired slots on silicone sliding on skin.
Units mm, MPa, s.  Both bodies compressible Neo-Hookean, baseline material set (pinn_baseline/README_baseline.md).
Friction: Coulomb, mu(theta) with two bounding branches (falling / rising).  Moisture: finite-volume (moisture_fv.py).
"""
import math, time, copy, numpy as np, torch
torch.manual_seed(0); np.random.seed(0)
dt = torch.float32

def lame_mu(E, nu): return E/(2*(1+nu))
P = dict(Lx=1.0, Ly=1.5,                       # unit cell; x = sliding dir, y = slot axis / drainage dir
         slot_w=0.30, slot_l=1.20, slot_d=0.25,
         plan_fillet=0.10, edge_fillet=0.10,   # v2: rims filleted (v1: 0.05 / 0.04, gave edge singularity)
         Hs=1.0, Hb=1.0,                       # skin / silicone slab thickness (patch-scale proxy)
         E_sil=1.0, nu_sil=0.47, E_skin=0.15, nu_skin=0.45,   # baseline materials
         p0=0.071, slide=1.0,                  # baseline mean contact pressure 71 kPa; baseline 1.0 mm slide
         mu_c=0.6, tau_a=0.0,                  # baseline Coulomb mu = 0.6; no adhesive term (baseline has none)
         a_fall=0.43, a_rise=1.0,              # mu(theta) = mu_c*(1 - a_fall*theta)  [0.6 -> 0.34, Gefen]   /  mu_c*(1 + a_rise*theta)
         kn=500.0,                             # normal penalty MPa/mm
         # moisture (same dimensional law as v1)
         S=1.7e-4, D0=2.0, h_ref=0.25, D_f=0.005, ke0=0.002, h_e=0.05, h0=0.002, w_half=0.005, n_tiles=3)
P['mu_sil'] = lame_mu(P['E_sil'], P['nu_sil']); P['mu_skin'] = lame_mu(P['E_skin'], P['nu_skin'])

def lam_of(mu, nu): return 2*mu*nu/(1-2*nu)
def mfac(th, branch, p=P):
    return 1 - p['a_fall']*th if branch == 'falling' else (1 + p['a_rise']*th if branch == 'rising' else torch.ones_like(th))

class Geo:
    def __init__(s, p, d): s.p, s.d = p, d
    def sdf(s, x, y):
        p = s.p; cx, cy = p['Lx']/2, p['Ly']/2
        if p.get('kind', 'seg') == 'cont':           # continuous groove along y (runs out to the open ends)
            return (x-cx).abs() - p['cont_w']/2
        hx, hy, r = p['slot_w']/2, p['slot_l']/2, p['plan_fillet']
        yy = torch.remainder(y, p['Ly'])
        qx, qy = (x-cx).abs()-(hx-r), (yy-cy).abs()-(hy-r)
        return torch.sqrt(torch.clamp(qx,min=0)**2+torch.clamp(qy,min=0)**2+1e-12) + torch.clamp(torch.maximum(qx,qy),max=0) - r
    def H(s, x, y):                      # silicone top-surface height (0 on land, -d in slot floor), smooth fillet over edge_fillet
        if s.d == 0: return torch.zeros_like(x)
        t = torch.clamp(-s.sdf(x,y)/s.p['edge_fillet'], 0, 1)
        return -s.d*t*t*(3-2*t)

class Net(torch.nn.Module):
    def __init__(s, p, zscale, K=6, W=96, D=4):
        super().__init__(); s.p, s.K, s.zs = p, K, zscale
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
        s.p, s.g = p, Geo(p, d); s.ns, s.nk = Net(p, p['Hb']), Net(p, p['Hs']); s.U = 0.05*p['slide']/0.5; s.slide = p['slide']
    def us(s, x, y, z): return s.U*(z[:,None]+s.p['Hb'])/s.p['Hb']*s.ns(x,y,z)
    def uk(s, x, y, z):
        n = s.U*s.nk(x,y,z); fx = (s.p['Hs']-z)/s.p['Hs']
        if s.p.get('slide_dir', 'x') == 'y':
            return torch.stack([fx*n[:,0], s.slide+fx*n[:,1], n[:,2]], 1)
        return torch.stack([s.slide+fx*n[:,0], n[:,1], n[:,2]], 1)
    def psi(s, fun, x, y, z, mu, nu):
        X = torch.stack([x,y,z],1).requires_grad_(True)
        u = fun(X[:,0],X[:,1],X[:,2])
        G = torch.stack([torch.autograd.grad(u[:,i].sum(), X, create_graph=True)[0] for i in range(3)],1)
        F = G + torch.eye(3); J = torch.det(F); I1 = (F*F).sum((1,2)); lam = lam_of(mu, nu)
        lnJ = torch.log(torch.clamp(J, min=1e-3))
        return mu/2*(I1-3) - mu*lnJ + lam/2*lnJ**2, J, F
    def sample(s, n):
        p = s.p
        x, y = torch.rand(n)*p['Lx'], torch.rand(n)*p['Ly']
        H = s.g.H(x,y); u = torch.rand(n)
        zs = -p['Hb'] + u*(H+p['Hb']); ws = (H+p['Hb'])*p['Lx']*p['Ly']/n
        zk = torch.rand(n)*p['Hs']; wk = torch.full((n,), p['Hs']*p['Lx']*p['Ly']/n)
        return (x,y,zs,ws), (x.flip(0),y.flip(0),zk,wk)
    def interface(s, n):
        return torch.rand(n)*s.p['Lx'], torch.rand(n)*s.p['Ly'], s.p['Lx']*s.p['Ly']/n
    def iface_fields(s, x, y):
        H = s.g.H(x,y); z0 = torch.zeros_like(x)
        uk, us = s.uk(x,y,z0), s.us(x,y,H)
        return uk[:,2]-(H+us[:,2]), (uk[:,:2]-us[:,:2])
    def loss(s, x_s, x_k, xi, pbar, cbar, muloc):
        p = s.p
        ps, _, _ = s.psi(s.us, x_s[0],x_s[1],x_s[2], p['mu_sil'], p['nu_sil'])
        pk, _, _ = s.psi(s.uk, x_k[0],x_k[1],x_k[2], p['mu_skin'], p['nu_skin'])
        Es, Ek = (ps*x_s[3]).sum(), (pk*x_k[3]).sum()
        gap, dut = s.iface_fields(xi[0], xi[1]); A = xi[2]
        Ec = 0.5*p['kn']*(torch.relu(-gap)**2).sum()*A
        eps = 2e-3
        fmax = muloc*pbar + p['tau_a']*cbar
        Ef = (fmax*torch.sqrt((dut**2).sum(1)+eps**2)).sum()*A
        ukt = s.uk(xi[0], xi[1], torch.full_like(xi[0], p['Hs']))
        Wext = (-p['p0']*ukt[:,2]).sum()*A
        return Es+Ek+Ec+Ef-Wext, dict(Es=Es.item(), Ek=Ek.item(), Ec=Ec.item(), Ef=Ef.item(), W=Wext.item())
    def params(s): return list(s.ns.parameters())+list(s.nk.parameters())
    @torch.no_grad()
    def pc(s, x, y):
        gap, dut = s.iface_fields(x, y)
        return gap, s.p['kn']*torch.relu(-gap), dut

def train_mech(M, theta_fn, branch, steps=3000, log=None, tag='', lr=2e-3, n_if=5000, n_vol=4096, squeeze=0, ramp=0, ema=0.98):
    """Adam on the incremental potential.  Load stepping like the baseline: first `squeeze` steps at slide=0, then the slide is
    ramped linearly to full over `ramp` steps, then held.  Coulomb strength uses the pressure of an EMA copy of the networks
    (damped lagged-Coulomb fixed point; the undamped version oscillated in/out of contact in a first attempt).
    theta_fn(x,y) -> sweat saturation; branch in {'none','falling','rising'} sets mu(theta)."""
    p = M.p; full = p['slide']
    opt = torch.optim.Adam(M.params(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=5e-5)
    snap = copy.deepcopy(M)
    def lagged(x, y):
        snap.slide = M.slide; _, pr, _ = snap.pc(x, y); return pr, torch.clamp(pr/(0.02*p['p0']), 0, 1)
    def geom0(x, y):
        c0 = (M.g.H(x,y) > -1e-3).float()
        return (p['p0']*c0/max(c0.mean().item(), 1e-3) if M.g.d else p['p0']*c0), c0
    hist, t0 = [], time.time()
    for it in range(steps):
        M.slide = full*min(1.0, max(0.0, (it-squeeze)/ramp)) if ramp else full
        xi = M.interface(n_if)
        pbar, cbar = geom0(xi[0], xi[1]) if (it < 200 and tag == 'dry') else lagged(xi[0], xi[1])
        x_s, x_k = M.sample(n_vol)
        th = theta_fn(xi[0], xi[1]); mu = p['mu_c']*mfac(th, branch, p)
        L, parts = M.loss(x_s, x_k, xi, pbar, cbar, mu)
        opt.zero_grad(); (L*1e3).backward()
        torch.nn.utils.clip_grad_norm_(M.params(), 50.0)
        opt.step(); sched.step()
        with torch.no_grad():
            for a_, b_ in zip(snap.params(), M.params()): a_.mul_(ema).add_(b_.detach(), alpha=1-ema)
        if it % 100 == 0:
            hist.append(dict(it=it, slide=M.slide, loss=L.item(), **parts))
            if log: print(f"  [{tag}] it {it} slide={M.slide:.2f} L={L.item():.5f} {parts} {time.time()-t0:.0f}s", file=log, flush=True)
    M.slide = full
    return hist
