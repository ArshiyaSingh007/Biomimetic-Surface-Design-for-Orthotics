import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl

mpl.rcParams['font.family'] = 'serif'
mpl.rcParams['axes.linewidth'] = 0.6
NAVY, RUST, GREY = '#1A3A5C', '#C1440E', '#7A7A7A'

fr = np.load('friction_results.npz')
mo = np.load('moisture_results.npz')

# --- Friction: slip displacement fields ---
fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), dpi=200)
ax = axes[0]
ax.plot(fr['x'], fr['u_fwd_ref'], color=NAVY, lw=2.2, label='Reference (quadrature) \u2014 low-\u03bc direction')
ax.plot(fr['x'], fr['u_fwd'], color=NAVY, lw=1.3, ls=(0,(4,2)), label='PINN \u2014 low-\u03bc direction')
ax.plot(fr['x'], fr['u_bwd_ref'], color=RUST, lw=2.2, label='Reference (quadrature) \u2014 high-\u03bc direction')
ax.plot(fr['x'], fr['u_bwd'], color=RUST, lw=1.3, ls=(0,(4,2)), label='PINN \u2014 high-\u03bc direction')
ax.set_xlabel('Normalized position, x'); ax.set_ylabel('Relative slip displacement, u')
ax.set_title(f"Anisotropic friction: slip field\n(errors: {fr['err_fwd']*100:.2f}% / {fr['err_bwd']*100:.2f}%)", fontsize=11)
ax.legend(frameon=False, fontsize=8); ax.spines[['top','right']].set_visible(False); ax.grid(alpha=0.15)

ax = axes[1]
ax.plot(fr['x'], fr['tau_fwd'], color=NAVY, lw=2.0, label='Low-\u03bc direction (\u03bc=0.35)')
ax.plot(fr['x'], fr['tau_bwd'], color=RUST, lw=2.0, label='High-\u03bc direction (\u03bc=0.65)')
ax.fill_between(fr['x'], fr['tau_fwd'], fr['tau_bwd'], color=RUST, alpha=0.10)
ax.set_xlabel('Normalized position, x'); ax.set_ylabel('Interfacial traction, \u03c4(x)')
ax.set_title(f"Assumed two-contact-zone pressure profile\nanisotropy ratio = {float(fr['anis_ratio']):.2f}\u00d7", fontsize=11)
ax.legend(frameon=False, fontsize=9); ax.spines[['top','right']].set_visible(False); ax.grid(alpha=0.15)
plt.tight_layout()
plt.savefig('friction_results.png', dpi=200, facecolor='white')
plt.close()

# --- Moisture: patterned vs uniform ---
fig, ax = plt.subplots(figsize=(7.2, 5.0), dpi=200)
ax.plot(mo['x'], mo['c_uniform_ref'], color=NAVY, lw=2.2, label='Reference \u2014 uniform')
ax.plot(mo['x'], mo['c_uniform'], color=NAVY, lw=1.3, ls=(0,(4,2)), label='PINN \u2014 uniform')
ax.plot(mo['x'], mo['c_patterned_ref'], color=RUST, lw=2.2, label='Reference \u2014 patterned (beetle-inspired)')
ax.plot(mo['x'], mo['c_patterned'], color=RUST, lw=1.3, ls=(0,(4,2)), label='PINN \u2014 patterned (beetle-inspired)')
ax.fill_between(mo['x'], mo['c_uniform'], mo['c_patterned'], color=RUST, alpha=0.12)
ax.set_xlabel('Normalized position, x'); ax.set_ylabel('Normalized moisture concentration, c')
ax.set_title(f"Patterned-wettability transport\nerrors: {float(mo['err_uniform'])*100:.3f}% / {float(mo['err_patterned'])*100:.3f}%  \u2014  "
             f"{float(mo['pct_reduction']):.2f}% midpoint reduction", fontsize=11)
ax.legend(frameon=False, fontsize=8.5); ax.spines[['top','right']].set_visible(False); ax.grid(alpha=0.15)
plt.tight_layout()
plt.savefig('moisture_results.png', dpi=200, facecolor='white')
plt.close()
print('plots saved')
