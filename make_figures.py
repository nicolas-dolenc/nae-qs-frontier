import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from nae_qs import NearAxisQS

state = json.load(open('study_state.json'))
res = sorted(state['results'], key=lambda r: r['max_elongation'])
qb = NearAxisQS([1, 0.045], [0, -0.045], 3, -0.9, nphi=91)  # LS2019 5.1

# ---- Figure 1: the frontier ----------------------------------------------
e = [r['max_elongation'] for r in res]
io = [r['iota'] for r in res]
fig, ax = plt.subplots(figsize=(6.4, 4.4))
ax.plot(e, io, 'o-', color='#1f6fb2', lw=2, ms=6, label='optimized frontier (this work)')
ax.plot(qb.max_elongation, abs(qb.iota), '*', color='#c23b22', ms=16,
        label='Landreman-Sengupta 2019, sec. 5.1')
ax.annotate('same elongation,\n~3.3x the rotational transform',
            xy=(2.51, 1.368), xytext=(2.7, 0.75),
            arrowprops=dict(arrowstyle='->', color='gray'), fontsize=9)
ax.set_xlabel('maximum flux-surface elongation')
ax.set_ylabel('on-axis rotational transform  |iota|')
ax.set_title('First-order QA stellarators, nfp = 3:\nwhat shaping buys')
ax.grid(alpha=0.3)
ax.legend(loc='lower right', fontsize=9)
fig.tight_layout()
fig.savefig('frontier.png', dpi=160)
print('frontier.png')

# ---- Figure 2: baseline vs optimized configuration ------------------------
opt = [r for r in res if r['cap'] == 2.5][0]
qo = NearAxisQS(opt['rc'], opt['zs'], 3, opt['etabar'], nphi=91)

fig, axs = plt.subplots(1, 3, figsize=(12, 4))
phiF = np.linspace(0, 2*np.pi, 400)
for q, c, lbl in [(qb, '#c23b22', f'baseline  |iota|={abs(qb.iota):.3f}'),
                  (qo, '#1f6fb2', f'optimized |iota|={abs(qo.iota):.3f}')]:
    g = q.frames(phiF)
    axs[0].plot(g['r0'][:, 0], g['r0'][:, 1], color=c, lw=1.8, label=lbl)
    axs[1].plot(phiF, g['r0'][:, 2], color=c, lw=1.8)
axs[0].set_aspect('equal'); axs[0].set_title('magnetic axis, top view')
axs[0].set_xlabel('x'); axs[0].set_ylabel('y'); axs[0].legend(fontsize=8)
axs[1].set_title('axis height Z(phi)'); axs[1].set_xlabel('cylindrical angle phi')
axs[1].grid(alpha=0.3)

idx = [0, 22, 45, 68]  # phi = 0, T/4, T/2, 3T/4 on the 91-pt period grid
for k, i in enumerate(idx):
    for q, c in [(qb, '#c23b22'), (qo, '#1f6fb2')]:
        x, y = q.cross_section(i, r=0.08)
        axs[2].plot(x + 0.30*k, y, color=c, lw=1.5)
axs[2].set_aspect('equal')
axs[2].set_title('cross sections at phi = 0, T/4, T/2, 3T/4  (r = 0.08)')
axs[2].set_xticks([]); axs[2].set_yticks([])
fig.tight_layout()
fig.savefig('configs.png', dpi=160)
print('configs.png')

# ---- Figure 3: 3D surface of the optimized configuration ------------------
pos = qo.surface(r=0.08, ntheta=60)
fig = plt.figure(figsize=(7, 5.5))
ax = fig.add_subplot(111, projection='3d')
ax.plot_surface(pos[:, :, 0], pos[:, :, 1], pos[:, :, 2],
                rstride=2, cstride=2, color='#7fb3d5',
                edgecolor='#345d7e', linewidth=0.15, alpha=0.95)
ax.set_box_aspect((np.ptp(pos[:, :, 0]), np.ptp(pos[:, :, 1]), np.ptp(pos[:, :, 2])))
ax.set_title(f'Optimized nfp=3 QA surface (r=0.08):  |iota|={abs(qo.iota):.3f}, '
             f'max elong.={qo.max_elongation:.2f}')
ax.set_axis_off()
fig.tight_layout()
fig.savefig('surface3d.png', dpi=160)
print('surface3d.png')

# summary numbers for the report
print(json.dumps(dict(
    baseline=dict(iota=abs(qb.iota), e=qb.max_elongation),
    opt25=dict(iota=abs(qo.iota), e=qo.max_elongation,
               etabar=opt['etabar'], rc=opt['rc'], zs=opt['zs'],
               helicity=qo.helicity(), residual=qo.sigma_residual)), indent=1))
