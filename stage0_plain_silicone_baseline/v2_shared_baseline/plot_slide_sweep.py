import json, numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
W='/mnt/project-files/v2/baseline'
R=json.load(open(W+'/sweep/sweep_results.json'))
fig,ax=plt.subplots(1,2,figsize=(11,4.2))
S=np.array([r['slide_mm'] for r in R]); ratio=np.array([r['F_ratio_eff_mu'] for r in R]); Fn=np.array([r['F_normal_per_pad_N'] for r in R])
ax[0].scatter(S,ratio,c='C0',zorder=3,label='each training run')
us=sorted(set(S)); ax[0].plot(us,[np.mean(ratio[S==s]) for s in us],'C0-',alpha=.5,label='mean per slide')
ax[0].axhline(0.6,color='k',ls='--',label='mu = 0.6 (Coulomb limit)'); ax[0].set_xlabel('prescribed slide of outer skin face (mm)'); ax[0].set_ylabel('Ft / Fn per pad'); ax[0].set_ylim(0,0.7); ax[0].legend(fontsize=8); ax[0].set_title('Gross-slip sweep: effective friction ratio')
ax[1].scatter(S,Fn,c='C1'); ax[1].set_xlabel('slide (mm)'); ax[1].set_ylabel('normal force per pad (N)'); ax[1].set_ylim(0,20); ax[1].set_title('Normal force should stay ~15 N'); 
plt.tight_layout(); plt.savefig(W+'/sweep_friction_ratio.png',dpi=130)
