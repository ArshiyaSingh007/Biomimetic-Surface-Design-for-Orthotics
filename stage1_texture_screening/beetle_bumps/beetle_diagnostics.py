import sys, numpy as np, json
for m in ['bumps','flat']:
    r=np.load(f'/mnt/project-files/textures/beetle/{m}_fields.npz'); J=json.load(open(f'/mnt/project-files/textures/beetle/{m}_metrics.json'))
    P=J['params']; Lx=P['pitch']; Ly=Lx*3**.5; A=Lx*Ly
    p=r['p']; g=r['gap']; tx=r['tx']; ty=r['ty']; mu=r['mu']; w=r['w']; sx=r['slipx']; sy=r['slipy']
    print('==',m)
    print('p min/max/mean kPa',p.min()*1e3,p.max()*1e3,p.mean()*1e3,' mean/applied',p.mean()/P['p_n'])
    print('gap min/max',g.min(),g.max(), ' valley gap (hs<0.01) min/mean', g[r['hs']<0.01].min(), g[r['hs']<0.01].mean())
    print('contact: pen max um', p.max()/P['kp']*1e3)
    print('tx max/min kPa',tx.max()*1e3,tx.min()*1e3,' ty max/min',ty.max()*1e3,ty.min()*1e3,' tau/(mu p) max', np.max(np.hypot(tx,ty)/np.maximum(mu*p,1e-9)))
    c=p>1e-3
    if c.any(): print('contact slip x mean/min/max mm', sx[c].mean(),sx[c].min(),sx[c].max(),' slip/imposed', sx[c].mean()/P['slip'], 'sy', sy[c].mean())
    print('mu min/max',mu.min(),mu.max(),' w min/max um',w.min()*1e3,w.max()*1e3)
    # symmetry: bump centres at (0,0),(Lx/2,Ly/2): pressure x-mirror about centre x=Lx/2 for 2nd bump
    nx,ny=p.shape
    i0=nx//2; 
    pm=p[::-1,:]; print('x-mirror asym of p (rel):', np.abs(p-pm).sum()/p.sum())
    pm=p[:,::-1]; print('y-mirror asym of p (rel):', np.abs(p-pm).sum()/p.sum())
    h=r['moist_hist']; print('moist last mean',h[-1,1]*100,'uL/cm2; rates evap,drain uL/cm2/min',h[-1,2]*6000,h[-1,3]*6000,' source',P['q']*6000)
    print('d(mean)/dt last 2 min PINN uL/cm2/min',(h[-1,1]-h[-5,1])*100/((h[-1,0]-h[-5,0])/60), ' budget src-evap-drain', P['q']*6000-h[-1,2]*6000-h[-1,3]*6000)
    fd=r['fd_mean_hist']; print('FD slope last 2 min', (fd[-1]-fd[-121])*100/2, ' FD mean',fd[-1]*100)
    # total contact area-weighted pressure
    pc=p[c]; print('mean contact pressure kPa',pc.mean()*1e3,' expected applied/frac', P['p_n']/c.mean()*1e3)
