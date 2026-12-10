import sys; import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from postprocess_baseline import *
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
fig,ax=plt.subplots(1,3,figsize=(14,4))
for s,c in ((0,'C0'),(1,'C1')):
    r=fields(*load(f'{OUT}/final_s{s}.pt')[:4],64,64); z=r['z'].reshape(64,64)[0].numpy()
    f=lambda k: r[k].reshape(64,64).mean(0).numpy()
    ax[0].plot(z,f('p2')*1e3,c,label=f'after shear, seed {s}'); ax[0].plot(z,f('p1')*1e3,c+'--',label=f'after squeeze only, seed {s}')
    ax[1].plot(z,f('slip'),c,label=f'seed {s}'); ax[2].plot(z,f('tau')*1e3,c,label=f'seed {s}')
ax[0].set_title('Mean contact pressure vs height'); ax[0].set_ylabel('kPa'); ax[1].set_title('Mean slip vs height'); ax[1].set_ylabel('mm'); ax[2].set_title('Mean friction traction vs height'); ax[2].set_ylabel('kPa')
for a in ax: a.set_xlabel('z along pad (mm)'); a.legend(fontsize=7)
plt.tight_layout(); plt.savefig(OUT+'/sanity_profiles.png',dpi=120)
