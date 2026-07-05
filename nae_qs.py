"""
nae_qs.py -- Minimal first-order near-axis quasisymmetry (QS) solver.

Implements the Garren-Boozer construction as formulated by
Landreman & Sengupta, J. Plasma Phys. 85, 905850103 (2019):
given a stellarator-symmetric magnetic axis shape

    R(phi) = sum_n rc[n] cos(n * nfp * phi)
    Z(phi) = sum_n zs[n] sin(n * nfp * phi)

and the QS shaping parameter etabar, solve the periodic Riccati
("sigma") equation

    d(sigma)/dvarphi + iota * (etabar^4/kappa^4 + 1 + sigma^2)
        - 2 (etabar^2/kappa^2) * (-tau) * G0/B0  =  0,   sigma(0)=0

for sigma(phi) and the on-axis rotational transform iota (a nonlinear
eigenvalue fixed by periodicity).  The resulting configuration is
exactly quasisymmetric to first order in distance from the axis, with
elliptical flux-surface cross sections

    X1 = (etabar/kappa) cos(theta),
    Y1 = (kappa/etabar) (sin(theta) + sigma cos(theta)).

Conventions: B0 = 1, sG = spsi = +1, I2 = 0 (vacuum), helicity N = 0
(quasi-axisymmetry; checked via the winding number of the Frenet normal).

Dependencies: numpy, scipy only.  Cost of one solve: ~milliseconds.
"""

import numpy as np
from scipy.optimize import fsolve


def spectral_diff_matrix(n, period=2 * np.pi):
    """Fourier spectral differentiation matrix on a uniform periodic grid.
    n must be odd."""
    assert n % 2 == 1, "use an odd number of grid points"
    D = np.zeros((n, n))
    for j in range(n):
        for k in range(n):
            if j != k:
                D[j, k] = 0.5 * (-1.0) ** (j - k) / np.sin((j - k) * np.pi / n)
    return D * (2 * np.pi / period)


class NearAxisQS:
    """First-order near-axis quasisymmetric configuration."""

    def __init__(self, rc, zs, nfp, etabar, nphi=61, iota_guess=0.4):
        self.rc = np.asarray(rc, dtype=float)
        self.zs = np.asarray(zs, dtype=float)
        self.nfp = int(nfp)
        self.etabar = float(etabar)
        self.nphi = int(nphi)
        self._geometry()
        self._solve_sigma(iota_guess)
        self._first_order()

    # ------------------------------------------------------------------
    # Axis geometry
    # ------------------------------------------------------------------
    def _axis_RZ(self, phi):
        """R, Z and their first three derivatives w.r.t. cylindrical angle."""
        m = np.arange(len(self.rc)) * self.nfp
        c = np.cos(np.outer(phi, m))
        s = np.sin(np.outer(phi, m))
        R = c @ self.rc
        Rp = -(s * m) @ self.rc
        Rpp = -(c * m ** 2) @ self.rc
        Rppp = (s * m ** 3) @ self.rc

        mz = np.arange(len(self.zs)) * self.nfp
        cz = np.cos(np.outer(phi, mz))
        sz = np.sin(np.outer(phi, mz))
        Z = sz @ self.zs
        Zp = (cz * mz) @ self.zs
        Zpp = -(sz * mz ** 2) @ self.zs
        Zppp = -(cz * mz ** 3) @ self.zs
        return R, Rp, Rpp, Rppp, Z, Zp, Zpp, Zppp

    def frames(self, phi):
        """Frenet frame, curvature, torsion at arbitrary cylindrical angles."""
        R, Rp, Rpp, Rppp, Z, Zp, Zpp, Zppp = self._axis_RZ(phi)
        cp, sp = np.cos(phi), np.sin(phi)
        r0 = np.stack([R * cp, R * sp, Z], axis=-1)
        d1 = np.stack([Rp * cp - R * sp, Rp * sp + R * cp, Zp], axis=-1)
        d2 = np.stack([Rpp * cp - 2 * Rp * sp - R * cp,
                       Rpp * sp + 2 * Rp * cp - R * sp, Zpp], axis=-1)
        d3 = np.stack([Rppp * cp - 3 * Rpp * sp - 3 * Rp * cp + R * sp,
                       Rppp * sp + 3 * Rpp * cp - 3 * Rp * sp - R * cp,
                       Zppp], axis=-1)
        dl = np.linalg.norm(d1, axis=-1)
        cr = np.cross(d1, d2)
        crn = np.linalg.norm(cr, axis=-1)
        curvature = crn / dl ** 3
        torsion = np.einsum('ij,ij->i', cr, d3) / crn ** 2
        t = d1 / dl[:, None]
        b = cr / crn[:, None]
        n = np.cross(b, t)
        return dict(r0=r0, t=t, n=n, b=b, dl=dl, R=R, Z=Z,
                    curvature=curvature, torsion=torsion)

    def _geometry(self):
        T = 2 * np.pi / self.nfp
        self.period = T
        self.phi = np.arange(self.nphi) * T / self.nphi
        g = self.frames(self.phi)
        self.curvature = g['curvature']
        self.torsion = g['torsion']
        self.dl = g['dl']
        self.min_R = g['R'].min()
        # axis length: nfp * integral over one period (uniform grid, periodic)
        self.axis_length = 2 * np.pi * np.mean(self.dl)
        self.G0_over_B0 = np.mean(self.dl)  # sG = +1, B0 = 1
        D = spectral_diff_matrix(self.nphi, period=T)
        dvarphi_dphi = self.dl / np.mean(self.dl)
        # d/dvarphi = (1 / dvarphi/dphi) d/dphi
        self.d_d_varphi = D / dvarphi_dphi[:, None]

    # ------------------------------------------------------------------
    # Sigma equation (nonlinear eigenproblem for iota)
    # ------------------------------------------------------------------
    def _solve_sigma(self, iota_guess):
        e2k2 = (self.etabar / self.curvature) ** 2
        rhs = 2.0 * e2k2 * (-self.torsion) * self.G0_over_B0

        def res(x):
            iota = x[0]
            sigma = np.concatenate(([0.0], x[1:]))
            return (self.d_d_varphi @ sigma
                    + iota * (e2k2 ** 2 + 1.0 + sigma ** 2) - rhs)

        def jac(x):
            iota = x[0]
            sigma = np.concatenate(([0.0], x[1:]))
            J = np.empty((self.nphi, self.nphi))
            J[:, 0] = e2k2 ** 2 + 1.0 + sigma ** 2          # d res / d iota
            J[:, 1:] = self.d_d_varphi[:, 1:]               # d res / d sigma_k
            J[np.arange(1, self.nphi), np.arange(1, self.nphi)] += \
                2.0 * iota * sigma[1:]
            return J

        best = None
        for ig in (iota_guess, -iota_guess):
            x0 = np.zeros(self.nphi)
            x0[0] = ig
            sol, info, ier, msg = fsolve(res, x0, fprime=jac,
                                         full_output=True, xtol=1e-13)
            r = np.max(np.abs(res(sol)))
            if ier == 1 and r < 1e-10:
                best = (sol, r)
                break
            if best is None or r < best[1]:
                best = (sol, r)
        sol, r = best
        self.iota = sol[0]
        self.sigma = np.concatenate(([0.0], sol[1:]))
        self.sigma_residual = r
        self.converged = r < 1e-7

    # ------------------------------------------------------------------
    # First-order surface shape
    # ------------------------------------------------------------------
    def _first_order(self):
        self.X1c = self.etabar / self.curvature
        self.Y1s = self.curvature / self.etabar
        self.Y1c = self.sigma * self.curvature / self.etabar
        p = self.X1c ** 2 + self.Y1s ** 2 + self.Y1c ** 2
        q = self.X1c * self.Y1s
        self.elongation = (p + np.sqrt(p ** 2 - 4 * q ** 2)) / (2 * np.abs(q))
        self.max_elongation = self.elongation.max()

    # ------------------------------------------------------------------
    # Diagnostics
    # ------------------------------------------------------------------
    def helicity(self, nfull=720):
        """Winding number of the Frenet normal about the axis over one
        toroidal transit (0 => quasi-axisymmetry, QA)."""
        phi = np.linspace(0.0, 2 * np.pi, nfull + 1)
        g = self.frames(phi)
        n = g['n']
        nR = n[:, 0] * np.cos(phi) + n[:, 1] * np.sin(phi)
        nZ = n[:, 2]
        ang = np.unwrap(np.arctan2(nZ, nR))
        return int(np.round((ang[-1] - ang[0]) / (2 * np.pi)))

    def cross_section(self, phi_index, r=0.08, ntheta=181):
        """First-order flux-surface ellipse in the plane normal to the axis
        at grid point phi_index, coordinates (along n, along b)."""
        th = np.linspace(0, 2 * np.pi, ntheta)
        x = r * self.X1c[phi_index] * np.cos(th)
        y = r * (self.Y1c[phi_index] * np.cos(th)
                 + self.Y1s[phi_index] * np.sin(th))
        return x, y

    def surface(self, r=0.08, ntheta=48, nphi_full=None):
        """Full 3D first-order flux surface, shape (nphi+1, ntheta+1, 3)."""
        if nphi_full is None:
            nphi_full = 4 * self.nfp * self.nphi
        phi = np.linspace(0, 2 * np.pi, nphi_full + 1)
        g = self.frames(phi)
        pm = np.mod(phi, self.period)
        xp = np.concatenate([self.phi, [self.period]])

        def per(f):
            return np.interp(pm, xp, np.concatenate([f, [f[0]]]))

        X1c, Y1s, Y1c = per(self.X1c), per(self.Y1s), per(self.Y1c)
        th = np.linspace(0, 2 * np.pi, ntheta + 1)
        ct, st = np.cos(th), np.sin(th)
        pos = (g['r0'][:, None, :]
               + (r * X1c[:, None] * ct[None, :])[:, :, None] * g['n'][:, None, :]
               + (r * (Y1c[:, None] * ct[None, :]
                       + Y1s[:, None] * st[None, :]))[:, :, None]
               * g['b'][:, None, :])
        return pos

    def summary(self):
        return dict(iota=float(self.iota),
                    max_elongation=float(self.max_elongation),
                    min_curvature=float(self.curvature.min()),
                    max_curvature=float(self.curvature.max()),
                    axis_length=float(self.axis_length),
                    sigma_residual=float(self.sigma_residual),
                    converged=bool(self.converged))
