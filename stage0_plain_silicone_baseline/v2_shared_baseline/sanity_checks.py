import sys; import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from postprocess_baseline import *
torch.set_num_threads(4)
sep,skin,sep1,skin1,ck=load(OUT+'/final_s0.pt')
r=fields(sep,skin,sep1,skin1,96,96); n=96
sh=(n,n); P=r['p2'].reshape(sh).numpy(); T=r['tau'].reshape(sh).numpy(); S=r['slip'].reshape(sh).numpy()
dA=(r['dA']*r['w']).reshape(sh).numpy()
print('min p2',P.min(),'| phi-symmetry rel diff p2', np.abs(P-P[::-1]).sum()/np.abs(P).sum(), 'tau', np.abs(T-T[::-1]).sum()/np.abs(T).sum())
print('edge strip z<-5 mean p',P[:,:8].mean()*1e3,'interior mean',P[:,16:80].mean()*1e3,'top strip z>5',P[:,-8:].mean()*1e3, 'kPa')
zc=r['z'].reshape(sh)[0].numpy(); print('mean p vs z (kPa):',[(round(float(zc[i]),1),round(float(P[:,i].mean()*1e3),0)) for i in range(0,96,12)])
print('mean slip vs z:',[(round(float(zc[i]),1),round(float(S[:,i].mean()),3)) for i in range(0,96,12)])
print('stick fraction (tau<0.5*mu*p, p>10kPa):',((T<0.5*MU_F*P)&(P>0.01)).sum()/(P>0.01).sum())
print('max tau/(mu p)', (T[P>0.01]/(MU_F*P[P>0.01])).max())
# mean gap/penetration
print('penetration max (mm)',-r['gap2'].min().item(),' mean pen at contact', (P[P>0]/KN).mean())
# skin pad equilibrium: outer-face force
ubc2=torch.tensor([-D_SQ,0.,S_SL])
m=200; s=sobol(m*m//1,2,5); phi=(s[:,0]*2-1)*PHI0; z=(s[:,1]*2-1)*Z0
q=torch.stack([torch.ones_like(phi),phi,z],1).requires_grad_(True)
u=u_skin(skin,q,ubc2); dudq=grad_u(u,q); Jm=skin_geom(q); F=torch.eye(3)+dudq@torch.linalg.inv(Jm)
Fit=torch.linalg.inv(F).transpose(1,2); lnJ=torch.log(torch.det(F))[:,None,None]
Pk=MU_K*(F-Fit)+LA_K*lnJ*Fit
dXphi,dXz=Jm[:,:,1],Jm[:,:,2]; Nvec=torch.linalg.cross(dXphi,dXz)   # |.|=dA, outward (rho increasing?) 
sgn=torch.sign((Nvec[:,0]*torch.cos(phi)).mean()); Nvec=Nvec*sgn
Fout=(Pk@Nvec[:,:,None])[:,:,0].detach().sum(0)*(2*PHI0*2*Z0)/q.shape[0]
Ff=(r['p2'][:,None]*r['n']*(r['dA']*r['w'])[:,None]).sum(0)    # pressure on skin from separator (+n)
Ft=-(r['tvec']*(r['dA']*r['w'])[:,None]).sum(0)
print('outer-face force on skin (toe->skin):',Fout.tolist())
print('contact force on skin (sep->skin): pressure',Ff.tolist(),'friction',Ft.tolist(),'sum',(Ff+Ft).tolist())
print('equilibrium residual |Fout+Fcontact|:',(Fout+Ff+Ft).tolist())
# separator base reaction
Xb=torch.zeros(20000,3); sb=sobol(20000,2,9); rr=sb[:,0].sqrt(); th=2*math.pi*sb[:,1]
Xb[:,0]=AE*rr*torch.cos(th); Xb[:,1]=BE*rr*torch.sin(th); Xb[:,2]=-H/2; Xb.requires_grad_(True)
u=u_sep(sep,Xb); F=torch.eye(3)+grad_u(u,Xb); Fit=torch.linalg.inv(F).transpose(1,2); lnJ=torch.log(torch.det(F))[:,None,None]
Ps=MU_S*(F-Fit)+LA_S*lnJ*Fit
Fbase=(Ps[:,:,2]*-1).detach().sum(0)*(math.pi*AE*BE)/20000     # traction of support on separator (outward normal -z)
Fc_on_sep=-2*0   # both pads: x cancels; z adds
Fz_contact_on_sep=2*(-Ft[2]) # friction on separator from both pads (z)
print('base support force on separator:',Fbase.tolist(),' expected z ~',(-(Ft[2]))*2,'(friction from 2 pads, opposite sign)')
print('peak |u| separator (mm) at sample', u.abs().max().item())
with torch.no_grad():
    Xs,_=sep_points(20000,3); us=u_sep(sep,Xs)
print('separator max |u|',us.norm(dim=1).max().item(),'mean |u|',us.norm(dim=1).mean().item())
# J check
Xs.requires_grad_(True); u=u_sep(sep,Xs); F=torch.eye(3)+grad_u(u,Xs); J=torch.det(F); print('J sep min/max',J.min().item(),J.max().item())
qs=skin_points(20000,4); u=u_skin(skin,qs,ubc2); F=torch.eye(3)+grad_u(u,qs)@torch.linalg.inv(skin_geom(qs)); J=torch.det(F); print('J skin min/max',J.min().item(),J.max().item())
