"""The early expansion ceiling against Pantheon+ and DESI DR2 (Section IV.C, Table 2, Appendix).

The history is Equation 14 held at a ceiling E_max = H_max/H0, in two forms:
  * sharp: E = min(E_GR, E_max), with E_GR the rate of Equation 14;
  * smooth, Equation 15: E^2 = E_max^2 (1 - 1/gamma^2), gamma = 1 + E_GR^2/(2 E_max^2), where E_GR^2 = Omega_m (1+z)^3
    + Omega_f and the floor Omega_f is set so that E = 1 today.
Omega_m is refitted at every ceiling. DESI's highest-redshift measurement, from the Lyman-alpha forest, is taken
either as a point at its effective redshift 2.33 or as an average over a Gaussian redshift distribution of width
0.25 to 0.40 centred on 2.33: its two distances are those of the history without a ceiling at the same Omega_m,
multiplied by the weighted mean ratio of the capped to the uncapped distance. The one-sided 95 percent bound is where
chi^2 rises by 2.71 above the fit without a ceiling, or above the profile's minimum where the profile dips below it;
each crossing is found by root-finding between the tabulated ceilings.

Run from the repository root:  py -3 ceiling_bounds.py   (about ten minutes; writes ceiling_bounds-output.txt)
"""
import math
import os

import numpy as np
from scipy.optimize import brentq, minimize_scalar

import likelihoods as L

HERE = os.path.dirname(os.path.abspath(__file__))
OUTFILE = os.path.join(HERE, "ceiling_bounds-output.txt")
ZX = np.concatenate([L.ZG, np.linspace(3.0, 3.8, 81)[1:]])
ZW = np.linspace(1.5, 3.8, 461)


def sharp(om, cap=None):
    return L.matter_era(om, cap)


def smooth(om, cap):
    g0 = 1.0 / math.sqrt(1.0 - 1.0 / cap ** 2)
    of = 2 * cap ** 2 * (g0 - 1) - om

    def E(z):
        g = 1.0 + (om * (1 + np.asarray(z, float)) ** 3 + of) / (2 * cap ** 2)
        return cap * np.sqrt(1.0 - 1.0 / g ** 2)
    return E, of


SN, BAO = L.pantheonplus(), L.desi()
LYA = np.isclose(BAO.z, 2.33)


def chi2(E, om, sd):
    d = L.Distances(E, ZX)
    u = BAO.u(d)
    if sd > 0:
        du = L.Distances(sharp(om), ZX)
        wts = np.exp(-0.5 * ((ZW - 2.33) / sd) ** 2)
        wts /= wts.sum()
        rH = float(np.sum(wts * d.DH(ZW) / du.DH(ZW)))
        rM = float(np.sum(wts * d.DM(ZW) / du.DM(ZW)))
        for i in np.where(LYA)[0]:
            u[i] = float(du.DH(2.33) * rH if BAO.q[i] == "DH_over_rs" else du.DM(2.33) * rM)
    return SN.chi2(d) + BAO.chi2_u(u)


def best(maker, sd):
    r = minimize_scalar(lambda om: chi2(maker(om), om, sd), bounds=(0.22, 0.40), method="bounded",
                        options={"xatol": 1e-6})
    return r.fun, r.x


def main():
    out = []

    def w(s=""):
        out.append(s)
        print(s, flush=True)

    forms = {
        "sharp": (lambda cap: (lambda om: sharp(om, cap)), (3.0, 3.2, 3.4, 3.5, 3.6, 3.7, 3.8, 3.9, 4.0, 4.2, 4.5, 5.0, 6.0)),
        "smooth": (lambda cap: (lambda om: smooth(om, cap)[0]),
                   (7.0, 7.5, 8.0, 8.5, 9.0, 9.5, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 20.0, 30.0)),
    }
    cases = (("sharp", 0.0), ("sharp", 0.25), ("sharp", 0.30), ("sharp", 0.40), ("smooth", 0.0), ("smooth", 0.30))

    w("1. Table 2's sharp ceilings, the Lyman-alpha measurement as a point")
    f0, om0 = best(lambda om: sharp(om), 0.0)
    w(f"   no ceiling: chi2 = {f0:.2f} at Omega_m = {om0:.4f}")
    for cap in (3.2, 3.0):
        fc, omc = best(lambda om: sharp(om, cap), 0.0)
        zs = ((cap ** 2 - (1 - omc)) / omc) ** (1 / 3) - 1
        w(f"   E_max = {cap}: chi2 = {fc:.2f} at Omega_m = {omc:.4f} ({fc - f0:+.2f}); the rate reaches the ceiling at z = {zs:.2f}")
    w()

    w("2. The one-sided 95 percent bounds (Delta chi2 = 2.71)")
    for name, sd in cases:
        mk, caps = forms[name]
        f0, om0 = best(lambda om: sharp(om), sd)
        prof = lambda cap: best(mk(cap), sd)[0] - f0
        rows = [prof(c) for c in caps]
        lab = "Lyman-alpha as a point" if sd == 0 else f"Lyman-alpha over a Gaussian of width {sd:.2f}"
        w(f"   {name} ceiling, {lab} (no ceiling: chi2 = {f0:.2f}, Omega_m = {om0:.4f})")
        w("      E_max      " + "".join(f"{c:7.2f}" for c in caps))
        w("      Delta chi2 " + "".join(f"{r:+7.2f}" for r in rows))

        def cross(thr):
            for (c1, d1), (c2, d2) in zip(zip(caps, rows), zip(caps[1:], rows[1:])):
                if d1 >= thr > d2:
                    return brentq(lambda c: prof(c) - thr, c1, c2, xtol=1e-3)
            return None

        b = cross(2.71)
        w(f"      bound from the fit without a ceiling: E_max > {b:.2f}" if b else "      Delta chi2 stays below 2.71")
        k = int(np.argmin(rows))
        if rows[k] < -0.05:
            lo, hi = caps[max(k - 1, 0)], caps[min(k + 1, len(caps) - 1)]
            rm = minimize_scalar(prof, bounds=(lo, hi), method="bounded", options={"xatol": 1e-3})
            om_min = best(mk(rm.x), sd)[1]
            bm = cross(rm.fun + 2.71)
            msg = f" E_max > {bm:.2f}" if bm else " not reached"
            w(f"      the profile dips to Delta chi2 = {rm.fun:+.2f} at E_max = {rm.x:.1f} (Omega_m = {om_min:.3f});"
              f" measured from that minimum the bound is{msg}")
        if b:
            w(f"      Omega_m at the bound: {best(mk(b), sd)[1]:.3f}")
    w()

    w("3. How far the smooth form lowers the rate below Equation 14 at the same Omega_m = 0.304")
    for cap in (6.0, 10.0, 20.0):
        E, of = smooth(0.304, cap)
        dev = [float(E(z) / sharp(0.304)(z) - 1) for z in (0.5, 1.0, 2.33, 3.0)]
        w(f"   E_max = {cap:4.1f} (Omega_f = {of:.4f}): at z = 0.5, 1, 2.33, 3: " + ", ".join(f"{100 * d:+.2f}%" for d in dev))

    with open(OUTFILE, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
