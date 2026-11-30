"""The expansion histories of Section IV against Pantheon+ and DESI DR2 (shape only), and the numbers derived from them.

  1. Steady expansion, H = H0, against each data set and both (Section IV.A, Table 2).
  2. The matter era of Equation 14 fitted to both: Omega_m with its one-standard-deviation interval, chi^2, its two
     parts, the degrees of freedom and the floor H_dS = sqrt(1 - Omega_m) H0 (Section IV.B); and the epochs it implies:
     the redshift below which the floor dominates, the onset of acceleration and the curvature term at the fiducial
     closure radius (Section III.G).
  3. Each data set alone, against the published flat-LambdaCDM values (Section IV): Pantheon+ 0.334 +- 0.018
     (Brout et al. 2022) and DESI DR2 BAO 0.2975 +- 0.0086 (Abdul Karim et al. 2025).
  4. The structural alternatives of Table 2 and Section IV.B: the closed matter-only history without a floor
     (Dennis 2018), the evolving floor (1+z)^{3(1+w)} (also DESI alone), the floor held at Planck's 0.8275 H0, and
     matter added linearly to the rate, E = f + (1 - f)(1+z)^n, at that floor and with f and n free.
  5. The ruler-free product D_M(z) H(z)/c at DESI's redshifts, from the data and from the fit (Section IV.A).
  6. Steady expansion with a supernova luminosity that evolves linearly in redshift (Section V).

Run from the repository root:  py -3 expansion_fits.py   (a few minutes; writes expansion_fits-output.txt)
"""
import math
import os

import numpy as np
from scipy.optimize import brentq, differential_evolution, minimize, minimize_scalar

import likelihoods as L

HERE = os.path.dirname(os.path.abspath(__file__))
OUTFILE = os.path.join(HERE, "expansion_fits-output.txt")
ZG = L.ZG
F_PLANCK = 0.8275          # H_dS/H0 = sqrt(Omega_Lambda) of the Planck 2018 LambdaCDM fit (Aghanim et al. 2020)
R_C = 31.6                 # fiducial closure radius in units of R_H (Section II.B)


class ClosedDistances(L.Distances):
    """Transverse distance of a closed space, Omega_K < 0, in units of c/H0."""

    def __init__(self, E, ok, zgrid=None):
        super().__init__(E, zgrid)
        self.ok = float(ok)

    def DM(self, z):
        dc = self.DC(z)
        if self.ok < 0:
            k = math.sqrt(-self.ok)
            return np.sin(k * dc) / k
        return dc


def sn(E):
    return L.pantheonplus().chi2(L.Distances(E, ZG))


def bao(E):
    return L.desi().chi2(L.Distances(E, ZG))


def joint(E):
    d = L.Distances(E, ZG)
    return L.pantheonplus().chi2(d) + L.desi().chi2(d)


def fit1(f, lo, hi):
    r = minimize_scalar(f, bounds=(lo, hi), method="bounded", options={"xatol": 1e-6})
    return r.x, r.fun


def interval(f, x0, c0, lo, hi, d=1.0):
    """Points where f rises by d above its minimum c0 at x0, searched within [lo, hi]."""
    a = brentq(lambda x: f(x) - c0 - d, lo, x0, xtol=1e-6)
    b = brentq(lambda x: f(x) - c0 - d, x0, hi, xtol=1e-6)
    return a, b


def main():
    out = []

    def w(s=""):
        out.append(s)
        print(s, flush=True)

    P, D = L.pantheonplus(), L.desi()
    n_data = P.N + D.N
    w(f"Data: {P.name}; {D.name}; N = {n_data} measurements, two nuisances (the supernova offset and c/(H0 r_d)).")
    path = os.path.join(L.DATA_DIR, "pantheonplus.dat")
    with open(path) as fh:
        head = fh.readline().split()
    cid = np.loadtxt(path, skiprows=1, usecols=[head.index("CID")], dtype=str)
    zc = np.loadtxt(path, skiprows=1, usecols=[head.index("zHD"), head.index("IS_CALIBRATOR")])
    w(f"   the {P.N} light curves belong to {len(set(cid[P.rows]))} distinct supernovae; the cut zHD > 0.01 also removes"
      f" {int(((zc[:, 0] > 0.01) & (zc[:, 1] == 1)).sum())} light curves of calibrator hosts")
    w()

    # 1 ----------------------------------------------------------------------------------------------------------
    steady = lambda z: np.ones_like(np.asarray(z, float))
    s_sn, s_bao = sn(steady), bao(steady)
    w("1. Steady expansion, H = H0 (no free shape parameter)")
    w(f"   Pantheon+ chi2 = {s_sn:.2f}, DESI chi2 = {s_bao:.2f}, joint chi2 = {s_sn + s_bao:.2f}")
    w()

    # 2 ----------------------------------------------------------------------------------------------------------
    f14 = lambda om: joint(L.matter_era(om))
    om, c14 = fit1(f14, 0.2, 0.4)
    lo, hi = interval(f14, om, c14, 0.2, 0.4)
    d = L.Distances(L.matter_era(om), ZG)
    c_sn, c_bao = P.chi2(d), D.chi2(d)
    k = 1
    dof = n_data - 2 - k
    w("2. The matter era, Equation 14, fitted to Pantheon+ and DESI DR2")
    w(f"   Omega_m = {om:.4f} (-{om - lo:.4f}/+{hi - om:.4f}), chi2 = {c14:.2f} for {dof} degrees of freedom"
      f" (Pantheon+ {c_sn:.2f}, DESI {c_bao:.2f})")
    w(f"   floor H_dS = sqrt(1 - Omega_m) H0 = {math.sqrt(1 - om):.4f} H0")
    z_floor = ((1 - om) / om) ** (1 / 3) - 1
    z_acc = (2 * (1 - om) / om) ** (1 / 3) - 1
    w(f"   the floor exceeds the matter term below z = {z_floor:.3f}; the expansion accelerates (d2R/dt2 > 0) below"
      f" z = {z_acc:.3f}")
    w(f"   curvature term at R_c = {R_C} R_H: (R_H/R_c)^2 = {1 / R_C ** 2:.2e} of H0^2 today, a smaller share at"
      f" higher z")
    w(f"   steady minus matter era: Pantheon+ {s_sn:.2f} -> {c_sn:.2f}, DESI {s_bao:.2f} -> {c_bao:.2f},"
      f" joint {s_sn + s_bao:.2f} -> {c14:.2f}")
    w(f"   baryons: Omega_b ~ 0.05 (Macquart et al. 2020) leaves 1 - 0.05/{om:.3f} = {1 - 0.05 / om:.3f} of Omega_m"
      f" non-baryonic")
    w()

    # 3 ----------------------------------------------------------------------------------------------------------
    w("3. Each data set alone, flat LambdaCDM (Equation 14), against the published values")
    om_sn, _ = fit1(lambda x: sn(L.matter_era(x)), 0.2, 0.5)
    om_bao, _ = fit1(lambda x: bao(L.matter_era(x)), 0.2, 0.5)
    w(f"   Pantheon+ alone: Omega_m = {om_sn:.4f}, published 0.334 +- 0.018, difference {om_sn - 0.334:+.4f}")
    w(f"   DESI DR2 alone:  Omega_m = {om_bao:.4f}, published 0.2975 +- 0.0086, difference {om_bao - 0.2975:+.4f}")
    w()

    # 4 ----------------------------------------------------------------------------------------------------------
    w("4. The structural alternatives (Table 2)")

    def closed_matter(omm):
        ok = 1 - omm
        E = lambda z: np.sqrt(omm * (1 + np.asarray(z, float)) ** 3 + ok * (1 + np.asarray(z, float)) ** 2)
        dist = ClosedDistances(E, ok, ZG)
        return P.chi2(dist) + D.chi2(dist), P.chi2(dist), D.chi2(dist)

    w("   closed matter-only history without a floor (Dennis 2018), E^2 = Omega_m (1+z)^3 + (1 - Omega_m)(1+z)^2,"
      " Omega_m >= 1:")
    for omm in (1.0, 1.05, 1.2, 1.5, 2.0):
        c, cs, cb = closed_matter(omm)
        w(f"      Omega_m = {omm:4.2f}: chi2 = {c:9.2f} (Pantheon+ {cs:.2f}, DESI {cb:.2f})")
    w("      the best closed history lies at the flat limit, Omega_m = 1")

    def wcdm(o, ww):
        return lambda z: np.sqrt(o * (1 + np.asarray(z, float)) ** 3 + (1 - o) * (1 + np.asarray(z, float)) ** (3 * (1 + ww)))

    for label, f in (("Pantheon+ and DESI", joint), ("DESI alone", bao)):
        g = lambda p: f(wcdm(p[0], p[1]))
        best = minimize(g, [0.30, -0.95], method="Nelder-Mead", options={"xatol": 1e-6, "fatol": 1e-6})
        prof = lambda ww: minimize_scalar(lambda o: f(wcdm(o, ww)), bounds=(0.15, 0.5), method="bounded",
                                          options={"xatol": 1e-6}).fun
        wl, wh = interval(prof, best.x[1], best.fun, best.x[1] - 0.5, best.x[1] + 0.5)
        c_lcdm = prof(-1.0)
        dchi = c_lcdm - best.fun
        w(f"   evolving floor, {label}: w = {best.x[1]:.3f} (-{best.x[1] - wl:.3f}/+{wh - best.x[1]:.3f}),"
          f" Omega_m = {best.x[0]:.4f}, chi2 = {best.fun:.2f}; w = -1 worse by {dchi:.2f} ({math.sqrt(dchi):.2f} sigma)")

    om_p = 1 - F_PLANCK ** 2
    c_p = joint(L.matter_era(om_p))
    w(f"   floor held at Planck's {F_PLANCK} H0 (Omega_m = {om_p:.4f}, no free shape parameter): chi2 = {c_p:.2f}")
    lin = lambda f, n: (lambda z: f + (1 - f) * (1 + np.asarray(z, float)) ** n)
    n_p, c_lin_p = fit1(lambda n: joint(lin(F_PLANCK, n)), 0.5, 4.0)
    w(f"   matter added linearly to the rate, floor at {F_PLANCK} H0: best n = {n_p:.3f}, chi2 = {c_lin_p:.2f}"
      f" ({c_lin_p - c_p:+.2f} against the quadrature sum at the same floor)")
    r = differential_evolution(lambda u: joint(lin(u[0], u[1])), [(0.3, 1.0), (0.5, 4.0)], seed=0, tol=1e-10)
    w(f"   matter added linearly to the rate, floor and n free: floor = {r.x[0]:.3f} H0, n = {r.x[1]:.3f},"
      f" chi2 = {r.fun:.2f}")
    w()

    # 5 ----------------------------------------------------------------------------------------------------------
    w("5. The ruler-free product D_M H/c = (D_M/r_d)/(D_H/r_d), which equals z under steady expansion")
    E14 = L.matter_era(om)
    for zz in sorted(set(D.z[D.q == "DM_over_rs"])):
        iM = np.where((D.z == zz) & (D.q == "DM_over_rs"))[0][0]
        iH = np.where((D.z == zz) & (D.q == "DH_over_rs"))[0][0]
        m, h = D.d[iM], D.d[iH]
        ratio = m / h
        J = np.array([1 / h, -m / h ** 2])
        Csub = D.C[np.ix_([iM, iH], [iM, iH])]
        sig = math.sqrt(J @ Csub @ J)
        model = float(d.DM(zz) * E14(zz))
        w(f"   z = {zz:5.3f}: data {ratio:.4f} = z x {ratio / zz:.3f} ({100 * (ratio / zz - 1):+.0f}%), sigma {sig:.4f};"
          f" fit {model:.4f} = z x {model / zz:.3f} ({100 * (model / zz - 1):+.0f}%), data - fit = {(ratio - model) / sig:+.2f} sigma")
    w()

    # 6 ----------------------------------------------------------------------------------------------------------
    w("6. Steady expansion with a supernova luminosity that changes linearly with redshift, m = M + mu + k z")
    dist1 = L.Distances(steady, ZG)
    r1 = P.residuals(dist1)
    X = np.column_stack([np.ones(P.N), P.zhd])
    A = X.T @ P.W @ X
    theta = np.linalg.solve(A, X.T @ P.W @ r1)
    e = r1 - X @ theta
    w(f"   Pantheon+ alone: k = {theta[1]:+.3f} mag per unit redshift (distant supernovae brighter), chi2 ="
      f" {float(e @ P.W @ e):.2f} against {s_sn:.2f} with k = 0 and {c_sn:.2f} under the matter era")
    w("   The drift leaves the acoustic distances untouched, and the ruler-free product of part 5 still equals z under"
      " steady expansion.")

    with open(OUTFILE, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
