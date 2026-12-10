import sys; import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from postprocess_baseline import *
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
sep,skin,sep1,skin1,ck=load(OUT+'/final_s0.pt'); r=fields(sep,skin,sep1,skin1)
d=np.load(OUT+'/baseline_fields.npz')
n=48; sh=(n,n); ph=np.degrees(r['phi'].numpy().reshape(sh)); zz=r['z'].numpy().reshape(sh)
fig,ax=plt.subplots(2,3,figsize=(15,8.5))
def m(a,f,t,c,lab):
    im=a.pcolormesh(ph,zz,f.reshape(sh),shading='auto',cmap=c); a.set_title(t); a.set_xlabel('angle φ on separator (deg)'); a.set_ylabel('z along height (mm)'); plt.colorbar(im,ax=a,label=lab)
m(ax[0,0],r['p2'].numpy()*1e3,'Contact pressure after shear','viridis','kPa')
m(ax[0,1],r['tau'].numpy()*1e3,'Friction (shear) traction','magma','kPa')
m(ax[0,2],r['slip'].numpy(),'Interface slip during shear','cividis','mm')
pe,ze=d['pe'],d['ze']
a=ax[1,0]; im=a.pcolormesh(np.degrees(pe),ze,d['c_pinn'].T,shading='auto',cmap='YlGnBu'); a.set_title('Sweat film c (PINN), plain silicone'); a.set_xlabel('φ (deg)'); a.set_ylabel('z (mm)'); plt.colorbar(im,ax=a,label='normalised')
a=ax[1,1]; im=a.pcolormesh(np.degrees(pe),ze,(d['c_pinn']-d['c_fem']).T,shading='auto',cmap='RdBu_r'); a.set_title('PINN − FEM reference (moisture)'); a.set_xlabel('φ (deg)'); plt.colorbar(im,ax=a)
# z=0 cross-section deformed (scale x1)
a=ax[1,2]; th=torch.linspace(0,2*math.pi,200); X0=torch.stack([AW*torch.cos(th),BW*torch.sin(th),torch.zeros(200)],1)
ubc2=torch.tensor([-D_SQ,0.,S_SL])
with torch.no_grad():
    Xd=X0+u_sep(sep,X0)
    ph_=torch.linspace(-PHI0,PHI0,60); ze_=torch.linspace(0,1,12)
    P,Zt=torch.meshgrid(ph_,ze_,indexing='ij'); q=torch.stack([Zt.reshape(-1),P.reshape(-1),torch.zeros(P.numel())],1)
    us=u_skin(skin,q,ubc2); rho=1+q[:,0]*TAU; Xk=torch.stack([AW*rho*torch.cos(q[:,1]),BW*rho*torch.sin(q[:,1])],1)+us[:,:2]
a.plot(X0[:,0],X0[:,1],'k--',lw=.8,label='undeformed silicone'); a.plot(Xd[:,0],Xd[:,1],'C0',label='deformed silicone')
Xk=Xk.reshape(60,12,2).numpy()
for sgn in (1,-1):
    a.plot(sgn*Xk[:,0,0],Xk[:,0,1],'C3',lw=1.2); a.plot(sgn*Xk[:,-1,0],Xk[:,-1,1],'C3',lw=1.2); a.fill(np.r_[sgn*Xk[:,0,0],sgn*Xk[::-1,-1,0]],np.r_[Xk[:,0,1],Xk[::-1,-1,1]],'C3',alpha=.25)
a.set_aspect('equal'); a.set_title('Section at z=0: skin pads (red) squeeze + slide, true scale'); a.set_xlabel('x (mm)'); a.set_ylabel('y (mm)'); a.legend(loc='upper right',fontsize=7)
plt.tight_layout(); plt.savefig(OUT+'/baseline_plain_silicone.png',dpi=130)
