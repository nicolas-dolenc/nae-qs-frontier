import json, os, sys
import numpy as np
from scipy.optimize import minimize
from nae_qs import NearAxisQS

NFP, NPHI_OPT, NPHI_FINAL = 3, 31, 91
rng = np.random.default_rng(int(sys.argv[1]) + 7)
caps_all = [1.8, 2.0, 2.25, 2.5, 2.75, 3.0, 3.5, 4.0]
i0, i1 = int(sys.argv[1]), int(sys.argv[2])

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

seed = np.array([-0.9, 0.045, 0., 0., -0.045, 0., 0.])
scale = np.array([0.2, 0.03, 0.015, 0.008, 0.03, 0.015, 0.008])

state = {"results": [], "prev": seed.tolist()}
if os.path.exists("study_state.json"):
    state = json.load(open("study_state.json"))
prev = np.array(state["prev"])

for cap in caps_all[i0:i1]:
    starts = [prev.copy(), seed.copy()] + \
             [prev + rng.normal(0, scale) for _ in range(4)]
    best = None
    for s in starts:
        r = minimize(objective, s, args=(cap,), method='Nelder-Mead',
                     options=dict(maxiter=1500, maxfev=1500,
                                  xatol=1e-7, fatol=1e-9))
        if best is None or r.fun < best.fun:
            best = r
    prev = best.x.copy()
    qc = build(best.x)
    q = build(best.x, nphi=NPHI_FINAL, iota_guess=qc.iota)
    rec = dict(cap=cap, iota=float(abs(q.iota)),
               max_elongation=float(q.max_elongation),
               min_curvature=float(q.curvature.min()),
               helicity=int(q.helicity()), converged=bool(q.converged),
               sigma_residual=float(q.sigma_residual),
               etabar=float(best.x[0]),
               rc=[1.0]+[float(v) for v in best.x[1:4]],
               zs=[0.0]+[float(v) for v in best.x[4:7]])
    state["results"].append(rec)
    state["prev"] = prev.tolist()
    json.dump(state, open("study_state.json", "w"), indent=1)
    print(f"cap={cap:4.2f} -> iota={rec['iota']:.4f} e_max={rec['max_elongation']:.3f} "
          f"min_k={rec['min_curvature']:.3f} N={rec['helicity']} ok={rec['converged']}",
          flush=True)
