"""Can young fabric that expands faster than mature fabric produce the curvature of the Hubble diagram? (Section IV.B, Table 2, Appendix)

In this test the shell grows at one rate, H_sh, while only young fabric near the advancing rim expands faster and
relaxes toward the mature rate. The shell's growth then sets the angular-diameter distance of a source at
closure-epoch distance D, d_A = D/(1 + D/R_sh) with R_sh = c/H_sh, whatever the redshift law z(D) that the
age-dependent rate produces. The observables are

    transverse BAO D_M = D,   radial BAO D_H = dD/dz,   supernovae d_L = (1 + z_hel)(1 + z_HD) d_A,

with D(z) = int_0^z dz'/E_eff in units of c/H0, and E_eff represented by a spline: ln E_eff piecewise linear in
ln(1+z) over six knots out to z = 3, with E_eff(0) = 1. The shell's scale s = R_sh/R_H is held at 1 (today's fabric
expands at the mature rate), at 1/0.8275 (the mature rate is Planck's floor) or left free. The likelihoods are those
of likelihoods.py (shape only).

Run from the repository root:  py -3 age_dependent_expansion.py   (about 15 minutes on 6 processes;
writes age_dependent_expansion-output.txt)
"""
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
from multiprocessing import Pool
from scipy.optimize import differential_evolution

import likelihoods as L

HERE = os.path.dirname(os.path.abspath(__file__))
OUTFILE = os.path.join(HERE, "age_dependent_expansion-output.txt")
ZG = L.ZG
KNOTS = 6
S_MODES = {"s = 1": 1.0, "s = 1/0.8275": 1.0 / 0.8275, "s free": None}


class ShellDistances(L.Distances):
    """D_M = D and D_H = dD/dz from E_eff; d_L = (1 + z_hel)(1 + z_HD) D/(1 + D/s)."""

    def __init__(self, E, s):
        super().__init__(E, ZG)
        self.s = float(s)

    def DL(self, z_hd, z_hel=None):
        z_hd = np.asarray(z_hd, float)
        z_hel = z_hd if z_hel is None else np.asarray(z_hel, float)
        D = self.DC(z_hd)
        return (1 + z_hel) * (1 + z_hd) * D / (1 + D / self.s)


def E_spline(lnE):
    xk = np.concatenate([[0.0], np.linspace(0, np.log(4.0), len(lnE) + 1)[1:]])
    yk = np.concatenate([[0.0], lnE])
    return lambda z: np.exp(np.interp(np.log1p(np.asarray(z, float)), xk, yk))


def chi2(dist):
    return L.pantheonplus().chi2(dist) + L.desi().chi2(dist)


def job(args):
    mode, seed = args
    s = S_MODES[mode]
    bounds = [(-2.0, 3.0)] * KNOTS
    if s is None:
        bounds = bounds + [(np.log(0.05), np.log(50.0))]
        f = lambda u: chi2(ShellDistances(E_spline(u[:-1]), np.exp(u[-1])))
    else:
        f = lambda u: chi2(ShellDistances(E_spline(u), s))
    r = differential_evolution(f, bounds, seed=seed, tol=1e-8, maxiter=400, polish=True)
    s_fit = float(np.exp(r.x[-1])) if s is None else s
    return mode, seed, float(r.fun), s_fit, list(r.x[:KNOTS])


def main():
    jobs = [(m, seed) for m in S_MODES for seed in (0, 1)]
    with Pool(6) as pool:
        res = pool.map(job, jobs)
    best = {}
    for mode, seed, c, s, p in res:
        if mode not in best or c < best[mode][0]:
            best[mode] = (c, s, p)
    c14 = chi2(L.Distances(L.matter_era(0.3044), ZG))
    out = [
        "Age-dependent expansion, six-knot spline for the redshift law, Pantheon+ and DESI DR2 (shape only)",
        f"   Equation 14 for comparison: chi2 = {c14:.2f}",
    ]
    for mode in S_MODES:
        c, s, p = best[mode]
        out.append(f"   {mode:13s} chi2 = {c:8.2f}   s = R_sh/R_H = {s:.3f}   knots ln E_eff = {np.round(p, 4).tolist()}")
    s_free = best["s free"][1]
    out.append(f"   With s free, the fit matches Equation 14 only if today's local fabric expands at {s_free:.2f} of the"
               f" shell's mature rate, 6,000 years after closure")
    print("\n".join(out))
    with open(OUTFILE, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
