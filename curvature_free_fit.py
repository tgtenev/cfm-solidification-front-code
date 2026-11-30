"""Equation 14 with the curvature term of Equation 13 free: what Pantheon+ and DESI DR2 allow without the microwave background (Section IV.B, Appendix).

The expansion law is Equation 13 with Omega_K = -(R_H/R)^2 today:
    E^2(z) = (1 - Omega_m - Omega_K) + Omega_m (1+z)^3 + Omega_K (1+z)^2,
and the transverse distance of a curved space, D_M = sin(sqrt(-Omega_K) D_C)/sqrt(-Omega_K) for Omega_K < 0 (sinh for
Omega_K > 0), in units of c/H0; the supernovae use D_L = (1 + z_hel) D_M(z_HD). The likelihoods are those of
likelihoods.py (shape only: the supernova offset and c/(H0 r_d) profiled). Omega_m is refitted at every Omega_K.

Run from the repository root:  py -3 curvature_free_fit.py   (a few minutes; writes curvature_free_fit-output.txt)
"""
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
OUTFILE = os.path.join(HERE, "curvature_free_fit-output.txt")

import numpy as np
from scipy.optimize import brentq, minimize_scalar

import likelihoods as L

ZG = L.ZG


class CurvedDistances(L.Distances):
    """Distances of the module with the transverse distance of a curved space."""

    def __init__(self, E, ok, zgrid=None):
        super().__init__(E, zgrid)
        self.ok = float(ok)

    def DM(self, z):
        dc = self.DC(z)
        if self.ok < 0:
            k = math.sqrt(-self.ok)
            return np.sin(k * dc) / k
        if self.ok > 0:
            k = math.sqrt(self.ok)
            return np.sinh(k * dc) / k
        return dc

    def DV(self, z):
        z = np.asarray(z, dtype=float)
        return np.cbrt(z * self.DM(z) ** 2 * self.DH(z))

    def DL(self, z_hd, z_hel=None):
        z_hd = np.asarray(z_hd, dtype=float)
        z_hel = z_hd if z_hel is None else np.asarray(z_hel, dtype=float)
        return (1.0 + z_hel) * self.DM(z_hd)


def law(om, ok):
    return lambda z: np.sqrt((1 - om - ok) + om * (1 + np.asarray(z, float)) ** 3 + ok * (1 + np.asarray(z, float)) ** 2)


def chi2(om, ok):
    d = CurvedDistances(law(om, ok), ok, ZG)
    if not d.valid:
        return math.inf
    return L.pantheonplus().chi2(d) + L.desi().chi2(d)


def profile(ok):
    r = minimize_scalar(lambda om: chi2(om, ok), bounds=(0.05, 0.7), method="bounded", options={"xatol": 1e-5})
    return r.fun, r.x


def main():
    out = []

    def w(s=""):
        print(s)
        out.append(s)

    flat, om_flat = profile(0.0)
    w("Equation 14 with the curvature term free (Pantheon+ with the full covariance and DESI DR2, shape only)")
    w(f"   flat (Omega_K = 0):           Omega_m = {om_flat:.4f}   chi2 = {flat:9.2f}")
    # the self-check: the curved distances reduce to the module's flat ones
    d0 = L.Distances(law(om_flat, 0.0), ZG)
    w(f"   check, flat distances at the same Omega_m: chi2 = {L.pantheonplus().chi2(d0) + L.desi().chi2(d0):9.2f}")

    r = minimize_scalar(lambda ok: profile(ok)[0], bounds=(-0.4, 0.3), method="bounded", options={"xatol": 1e-5})
    best_ok = r.x
    best, om_best = profile(best_ok)
    w(f"   curvature free:               Omega_K = {best_ok:+.4f}, Omega_m = {om_best:.4f}   chi2 = {best:9.2f}  (flat - best = {flat - best:.2f})")

    w("")
    w("   Profile of chi2 in Omega_K (Omega_m refitted):")
    w("   Omega_K     Omega_m    chi2       Delta chi2 from the best   R/R_H = (-1/Omega_K)^(1/2)")
    for ok in (-0.30, -0.20, -0.15, -0.10, -0.08, -0.06, -0.04, -0.02, -0.01, -0.001, 0.0, 0.02, 0.05, 0.10):
        c, om = profile(ok)
        rr = f"{1 / math.sqrt(-ok):7.2f}" if ok < 0 else "    open" if ok > 0 else "    flat"
        w(f"   {ok:+7.3f}    {om:7.4f}  {c:9.2f}   {c - best:+9.2f}                  {rr}")

    w("")
    w("   Closed-side bounds (Delta chi2 from the best fit):")
    for dchi, label in ((2.71, "one-sided 95 percent"), (9.0, "three standard deviations")):
        try:
            okb = brentq(lambda ok: profile(ok)[0] - best - dchi, -0.6, best_ok)
            cb, omb = profile(okb)
            w(f"   {label:26s} Omega_K >= {okb:+.4f}  so R >= {1 / math.sqrt(-okb):5.2f} R_H  (Omega_m = {omb:.4f} there)")
        except ValueError:
            w(f"   {label:26s} not reached on [-0.6, best]")

    with open(OUTFILE, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
