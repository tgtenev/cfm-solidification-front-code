"""Shape-only chi-squared of an expansion history E(z) = H(z)/H0 against Pantheon+ and DESI DR2.

Every likelihood takes a callable E(z) (vectorized over numpy arrays) or a prebuilt Distances object and returns
chi^2; details=True also returns the profiled nuisance values.

Data, read from data/ (fetch them with `py -3 data/fetch_data.py`; data/README.md gives sources and checksums):

  Pantheon+ (Scolnic et al. 2022; Brout et al. 2022): pantheonplus.dat (Pantheon+SH0ES.dat) and
  pantheonplus_stat_sys.cov (first line 1701, then the 1701 x 1701 STAT+SYS covariance of m_b_corr). The selection
  is the paper's: zHD > 0.01 and IS_CALIBRATOR == 0, which leaves 1,580 light curves. The covariance is the full
  matrix restricted to the selected rows and columns.

  DESI DR2 BAO (Abdul Karim et al. 2025): desi_dr2_mean.txt (z, value, quantity in {DV_over_rs, DM_over_rs,
  DH_over_rs}; 13 rows over 7 redshifts) and desi_dr2_cov.txt (13 x 13).

Conventions:
  * Flat geometry: D_M = D_C = (c/H0) int_0^z dz'/E(z'); D_H = c/H(z) = (c/H0)/E; D_V = (z D_M^2 D_H)^(1/3).
    All theory distances are in units of c/H0. A curved space overrides DM (curvature_free_fit.py).
  * Supernovae: d_L = (1 + z_hel) D_M(z_HD) and mu = 5 log10(d_L/10 pc). The offset M + 5 log10(c/H0/10 pc) is one
    additive nuisance, profiled analytically with the full covariance, so H0 never enters: shape only.
  * BAO: theory = alpha u with u the distance in units of c/H0 and alpha = c/(H0 r_d), profiled analytically, so
    the ruler's size is free.
  * Numerics: 1/E is integrated by the cumulative trapezoid on a fixed grid (by default z = 0 plus 8,000
    log-spaced points from 1e-5 to 3); between nodes the integral is that of the piecewise-linear 1/E.

Degrees of freedom: N_data - N_nuisance - k, with one nuisance per data set and k free shape parameters.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

C_KMS = 299792.458  # speed of light [km/s]
DATA_DIR = Path(os.environ.get("CFM_DATA_DIR", str(Path(__file__).resolve().parent / "data")))

ZGRID_MIN, ZGRID_MAX, ZGRID_N = 1e-5, 3.0, 8000
Z_GRID = np.concatenate(([0.0], np.geomspace(ZGRID_MIN, ZGRID_MAX, ZGRID_N)))
# the grid the paper's fits use: dense below z = 0.1, where most supernovae lie
ZG = np.concatenate([np.linspace(0, 0.1, 2001), np.linspace(0.1, 3.0, 5801)[1:]])


def eval_E(E, z):
    """Evaluate E on an array; accepts vectorized or scalar-only callables."""
    z = np.asarray(z, dtype=float)
    try:
        with np.errstate(all="ignore"):
            v = np.asarray(E(z), dtype=float)
        if v.shape != z.shape:
            v = np.broadcast_to(v, z.shape).astype(float)
    except Exception:  # a scalar-only callable
        v = np.array([float(E(float(t))) for t in z.ravel()]).reshape(z.shape)
    return v


class Distances:
    """Comoving distance table D_C(z) in units of c/H0 for one E(z), flat by default.

    `valid` is False if E is non-finite or <= 0 anywhere on the grid; the likelihoods then return chi^2 = +inf.
    """

    def __init__(self, E, zgrid=None):
        zg = Z_GRID if zgrid is None else np.asarray(zgrid, dtype=float)
        Eg = eval_E(E, zg)
        self.valid = bool(np.all(np.isfinite(Eg)) and np.all(Eg > 0.0))
        with np.errstate(all="ignore"):
            f = 1.0 / Eg
        h = np.diff(zg)
        D = np.empty_like(zg)
        D[0] = 0.0
        np.cumsum(0.5 * (f[1:] + f[:-1]) * h, out=D[1:])
        self.E, self.zg, self.h, self.f, self.Dg = E, zg, h, f, D

    def DC(self, z):
        """Line-of-sight comoving distance [c/H0]."""
        z = np.asarray(z, dtype=float)
        if z.size and (z.min() < 0.0 or z.max() > self.zg[-1] * (1 + 1e-12)):
            raise ValueError(f"z outside the integration grid [0, {self.zg[-1]}]")
        k = np.clip(np.searchsorted(self.zg, z, side="right") - 1, 0, self.zg.size - 2)
        t = z - self.zg[k]
        f0, f1 = self.f[k], self.f[k + 1]
        return self.Dg[k] + f0 * t + (f1 - f0) * t * t / (2.0 * self.h[k])

    def DM(self, z):
        """Transverse comoving distance [c/H0]; equal to D_C in flat space."""
        return self.DC(z)

    def DH(self, z):
        """Hubble distance c/H(z) [c/H0] = 1/E(z)."""
        return 1.0 / eval_E(self.E, z)

    def DV(self, z):
        z = np.asarray(z, dtype=float)
        return np.cbrt(z * self.DM(z) ** 2 * self.DH(z))

    def DL(self, z_hd, z_hel=None):
        """Luminosity distance [c/H0]: (1 + z_hel) D_M(z_hd)."""
        z_hd = np.asarray(z_hd, dtype=float)
        z_hel = z_hd if z_hel is None else np.asarray(z_hel, dtype=float)
        return (1.0 + z_hel) * self.DM(z_hd)


def as_distances(E):
    return E if isinstance(E, Distances) else Distances(E)


def _inv_spd(C):
    """Inverse of a symmetric positive-definite matrix via Cholesky."""
    C = 0.5 * (C + C.T)
    L = np.linalg.cholesky(C)
    Linv = np.linalg.solve(L, np.eye(C.shape[0]))
    W = Linv.T @ Linv
    return 0.5 * (W + W.T)


class PantheonPlus:
    """Pantheon+ (zHD > 0.01, calibrators excluded): 1,580 light curves, the offset profiled."""

    COLS = ("zHD", "zHEL", "m_b_corr", "IS_CALIBRATOR")

    def __init__(self, data_dir=None, zmin=0.01):
        d = Path(data_dir) if data_dir else DATA_DIR
        with open(d / "pantheonplus.dat") as fh:
            header = fh.readline().split()
        idx = [header.index(c) for c in self.COLS]
        arr = np.loadtxt(d / "pantheonplus.dat", skiprows=1, usecols=idx)
        t = {c: arr[:, i] for i, c in enumerate(self.COLS)}
        mask = (t["zHD"] > zmin) & (t["IS_CALIBRATOR"] == 0)
        self.rows = np.flatnonzero(mask)
        self.zhd, self.zhel, self.mb = t["zHD"][mask], t["zHEL"][mask], t["m_b_corr"][mask]
        v = np.loadtxt(d / "pantheonplus_stat_sys.cov")
        n = int(round(v[0]))
        if v.size != 1 + n * n:
            raise ValueError("pantheonplus_stat_sys.cov dimension mismatch")
        self.C = v[1:].reshape(n, n)[np.ix_(self.rows, self.rows)]
        self.W = _inv_spd(self.C)
        self.N, self.n_nuisance = self.rows.size, 1
        self._W1 = self.W @ np.ones(self.N)
        self._A = float(np.ones(self.N) @ self._W1)
        self.name = f"Pantheon+ (zHD > {zmin}, calibrators excluded; N = {self.N})"

    def residuals(self, E):
        """m_b_corr - 5 log10[D_L/(c/H0)], before the offset."""
        dist = as_distances(E)
        return self.mb - 5.0 * np.log10(dist.DL(self.zhd, self.zhel))

    def chi2(self, E, details=False):
        dist = as_distances(E)
        if not dist.valid:
            return (np.inf, {}) if details else np.inf
        r = self.residuals(dist)
        if not np.all(np.isfinite(r)):
            return (np.inf, {}) if details else np.inf
        off = float(self._W1 @ r) / self._A
        e = r - off
        chi = float(e @ (self.W @ e))
        return (chi, {"offset": off}) if details else chi


class DESIBAO:
    """DESI DR2 BAO (13 measurements), alpha = c/(H0 r_d) profiled or fixed."""

    QUANTITIES = ("DV_over_rs", "DM_over_rs", "DH_over_rs")

    def __init__(self, data_dir=None):
        d = Path(data_dir) if data_dir else DATA_DIR
        rows = [l.split() for l in open(d / "desi_dr2_mean.txt") if l.strip() and not l.lstrip().startswith("#")]
        self.z = np.array([float(r[0]) for r in rows])
        self.d = np.array([float(r[1]) for r in rows])
        self.q = np.array([r[2] for r in rows])
        if set(self.q) - set(self.QUANTITIES):
            raise ValueError("unknown BAO quantities")
        self.C = np.loadtxt(d / "desi_dr2_cov.txt")
        if self.C.shape != (self.z.size, self.z.size):
            raise ValueError("desi_dr2_cov.txt dimension mismatch")
        self.W = _inv_spd(self.C)
        self.N, self.n_nuisance = self.z.size, 1
        self.name = "DESI DR2 BAO (13 measurements)"

    def u(self, dist):
        """Theory in units of alpha = c/(H0 r_d): D_X/r_d = alpha u."""
        DM = dist.DM(self.z)
        DH = dist.DH(self.z)
        DV = np.cbrt(self.z * DM ** 2 * DH)
        return np.where(self.q == "DM_over_rs", DM, np.where(self.q == "DH_over_rs", DH, DV))

    def chi2_u(self, u, alpha=None, details=False):
        """chi^2 of a theory vector u (alpha profiled unless given)."""
        if not np.all(np.isfinite(u)):
            return (np.inf, {}) if details else np.inf
        Wu = self.W @ u
        a = float(Wu @ self.d / (Wu @ u)) if alpha is None else float(alpha)
        e = self.d - a * u
        chi = float(e @ (self.W @ e))
        return (chi, {"alpha": a}) if details else chi

    def chi2(self, E, alpha=None, details=False):
        dist = as_distances(E)
        if not dist.valid:
            return (np.inf, {}) if details else np.inf
        return self.chi2_u(self.u(dist), alpha=alpha, details=details)


_CACHE: dict = {}


def pantheonplus():
    if "pplus" not in _CACHE:
        _CACHE["pplus"] = PantheonPlus()
    return _CACHE["pplus"]


def desi():
    if "desi" not in _CACHE:
        _CACHE["desi"] = DESIBAO()
    return _CACHE["desi"]


def chi2_joint(E, details=False):
    """Pantheon+ plus DESI DR2 on one distance table."""
    dist = as_distances(E)
    if details:
        cs, ds = pantheonplus().chi2(dist, details=True)
        cb, db = desi().chi2(dist, details=True)
        return cs + cb, {"pantheon+": cs, "desi": cb, **ds, **db}
    return pantheonplus().chi2(dist) + desi().chi2(dist)


def matter_era(om, cap=None):
    """Equation 14, E^2 = (1 - Omega_m) + Omega_m (1+z)^3, optionally held at a sharp ceiling E_max = cap."""
    def E(z):
        e = np.sqrt((1 - om) + om * (1 + np.asarray(z, float)) ** 3)
        return e if cap is None else np.minimum(e, cap)
    return E
