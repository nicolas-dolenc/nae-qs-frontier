import json, sys
import numpy as np
from scipy.optimize import minimize
from nae_qs import NearAxisQS

NFP, NPHI_OPT, NPHI_FINAL = 3, 31, 91

def build(p, nphi=NPHI_OPT, iota_guess=0.5):
    return NearAxisQS([1.0, p[1], p[2], p[3]], [0.0, p[4], p[5], p[6]],
                      NFP, p[0], nphi=nphi, iota_guess=iota_guess)

def objective(p, cap):
    try:
        q = build(p)
    except Exception:
        return 1e3
    if not q.converged:
        return 1e3
    return (-abs(q.iota)
            + 50.0*max(0.0, q.max_elongation - cap)**2
            + 2e6*max(0.0, 0.05 - q.curvature.min())**2
            + 1e4*max(0.0, 0.30 - q.min_R)**2
            + 10.0*max(0.0, abs(p[0]) - 4.0)**2)

def vec(r):
    return np.array([r['etabar'], r['rc'][1], r['rc'][2],
                     r['rc'][3] if len(r['rc']) > 3 else 0.0,
                     r['zs'][1], r['zs'][2],
                     r['zs'][3] if len(r['zs']) > 3 else 0.0])

state = json.load(open('study_state.json'))
old = json.load(open('results.json'))['results']  # earlier 2-harmonic runs
pool = [vec(r) for r in state['results']] + [vec(r) for r in old]

caps = [float(c) for c in sys.argv[1:]]
by_cap = {r['cap']: r for r in state['results']}
for cap in caps:
    best_rec = by_cap[cap]
    best_val = -best_rec['iota'] + 50.0*max(0.0, best_rec['max_elongation']-cap)**2
    best_x = vec(best_rec)
    for s in pool:
        r = minimize(objective, s, args=(cap,), method='Nelder-Mead',
                     options=dict(maxiter=1200, maxfev=1200,
                                  xatol=1e-7, fatol=1e-9))
        if r.fun < best_val - 1e-6:
            best_val, best_x = r.fun, r.x.copy()
    qc = build(best_x)
    q = build(best_x, nphi=NPHI_FINAL, iota_guess=qc.iota)
    rec = dict(cap=cap, iota=float(abs(q.iota)),
               max_elongation=float(q.max_elongation),
               min_curvature=float(q.curvature.min()),
               helicity=int(q.helicity()), converged=bool(q.converged),
               sigma_residual=float(q.sigma_residual),
               etabar=float(best_x[0]),
               rc=[1.0]+[float(v) for v in best_x[1:4]],
               zs=[0.0]+[float(v) for v in best_x[4:7]])
    def val(r):
        return r['iota'] - 50.0*max(0.0, r['max_elongation']-cap)**2
    if val(rec) > val(by_cap[cap]) + 1e-6:
        by_cap[cap] = rec
    print(f"cap={cap:4.2f} -> iota={by_cap[cap]['iota']:.4f} "
          f"e_max={by_cap[cap]['max_elongation']:.3f} ok={by_cap[cap]['converged']}",
          flush=True)

state['results'] = [by_cap[c] for c in sorted(by_cap)]
json.dump(state, open('study_state.json', 'w'), indent=1)
