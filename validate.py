import numpy as np
from nae_qs import NearAxisQS

print("TEST 1: circular axis (kappa=1, tau=0) => iota must be 0, sigma=0")
q = NearAxisQS(rc=[1.0], zs=[0.0], nfp=1, etabar=0.7, nphi=31)
print(f"  iota = {q.iota:.3e}   max|sigma| = {np.max(np.abs(q.sigma)):.3e}"
      f"   residual = {q.sigma_residual:.2e}")
# analytic elongation for circular axis: ellipse axes etabar, 1/etabar
e_expect = max(0.7**2, 1/0.7**2)
print(f"  elongation = {q.max_elongation:.6f}   analytic = {e_expect:.6f}")

print("\nTEST 2: Landreman & Sengupta (2019) section 5.1 configuration")
print("  rc=[1, 0.045], zs=[0, -0.045], nfp=3, etabar=-0.9")
q = NearAxisQS(rc=[1, 0.045], zs=[0, -0.045], nfp=3, etabar=-0.9, nphi=61)
s = q.summary()
print(f"  iota           = {q.iota:.6f}   (published: |iota| ~ 0.4186)")
print(f"  max elongation = {q.max_elongation:.4f}")
print(f"  helicity       = {q.helicity()}  (0 => quasi-axisymmetric)")
print(f"  residual       = {q.sigma_residual:.2e}")

print("\nTEST 3: spectral convergence of iota with grid resolution")
prev = None
for nphi in [15, 31, 61, 121]:
    q = NearAxisQS(rc=[1, 0.045], zs=[0, -0.045], nfp=3, etabar=-0.9, nphi=nphi)
    d = '' if prev is None else f"   change = {abs(q.iota - prev):.2e}"
    print(f"  nphi={nphi:4d}  iota = {q.iota:.12f}{d}")
    prev = q.iota
