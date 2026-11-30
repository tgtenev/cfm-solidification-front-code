"""The numbers plotted in the data figures, Figures 8 to 10 (the drawings themselves are not part of this deposit).

Figure 8: Pantheon+ magnitudes relative to steady expansion (H = H0), each history at its own best offset, binned in
          18 logarithmic bins from z = 0.01 to 2.3 with inverse-variance weights from the covariance's diagonal; and
          the curve of Equation 14 (Omega_m = 0.3044) relative to steady expansion.
Figure 9: DESI DR2 distances divided by those of steady expansion, scaled by the acoustic scale c/(H0 r_d) fitted to
          Equation 14; the curves D_M/z and D_H/(c/H0) of Equation 14; and the level of best-fit steady expansion.
Figure 10: H(z)/H0 of Equation 14, the floor sqrt(1 - Omega_m), a sharp ceiling at 3.7 H0 and the redshift below
          which the floor dominates.

Run from the repository root:  py -3 figure_data.py   (seconds; writes figure_data/*.csv)
"""
import math
import os

import numpy as np

import likelihoods as L

HERE = os.path.dirname(os.path.abspath(__file__))
OUTDIR = os.path.join(HERE, "figure_data")
OM = 0.3044


def comoving(E, zmax, n=20000):
    z = np.concatenate([[0.0], np.logspace(-4, math.log10(zmax), n)])
    f = 1 / E(z)
    return z, np.concatenate([[0.0], np.cumsum(0.5 * (f[1:] + f[:-1]) * np.diff(z))])


def write(name, header, rows):
    with open(os.path.join(OUTDIR, name), "w", encoding="utf-8", newline="\n") as fh:
        fh.write(header + "\n")
        for r in rows:
            fh.write(",".join(f"{v:.6g}" for v in r) + "\n")


def main():
    os.makedirs(OUTDIR, exist_ok=True)
    era = L.matter_era(OM)
    steady = lambda z: np.ones_like(np.asarray(z, float))

    # Figure 8
    P = L.pantheonplus()
    one = np.ones(P.N)

    def mu(E, z_cmb, z_hel):
        zg, D = comoving(E, 2.4, n=40000)
        return 5 * np.log10((1 + z_hel) * np.interp(z_cmb, zg, D))

    def offset(m):
        return float(one @ P.W @ (P.mb - m) / (one @ P.W @ one))

    ms, mm = mu(steady, P.zhd, P.zhel), mu(era, P.zhd, P.zhel)
    os_, om_ = offset(ms), offset(mm)
    res = P.mb - ms - os_
    sig = np.sqrt(np.diag(P.C))
    edges = np.geomspace(0.01, 2.3, 19)
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        k = (P.zhd >= lo) & (P.zhd < hi)
        if k.sum() < 3:
            continue
        wt = 1 / sig[k] ** 2
        rows.append((np.exp((wt * np.log(P.zhd[k])).sum() / wt.sum()), (wt * res[k]).sum() / wt.sum(), wt.sum() ** -0.5,
                     int(k.sum())))
    write("figure8_binned.csv", "z,magnitude_minus_steady,error,n_supernovae", rows)
    zz = np.geomspace(0.01, 2.3, 300)
    curve = (mu(era, zz, zz) + om_) - (mu(steady, zz, zz) + os_)
    write("figure8_curve.csv", "z,equation14_minus_steady", zip(zz, curve))

    # Figure 9
    D = L.desi()
    _, im = D.chi2(era, details=True)
    _, is_ = D.chi2(steady, details=True)
    us = D.u(L.Distances(steady))
    am = im["alpha"]
    sd = np.sqrt(np.diag(D.C))
    y, e = D.d / (am * us), sd / (am * us)
    write("figure9_points.csv", "z,quantity(1=D_M,2=D_H,3=D_V),distance_over_steady,error",
          [(z, {"DM_over_rs": 1, "DH_over_rs": 2, "DV_over_rs": 3}[q], a, b) for z, q, a, b in zip(D.z, D.q, y, e)])
    zz = np.linspace(0.05, 2.5, 300)
    zg, Dc = comoving(era, 2.6, n=20000)
    write("figure9_curves.csv", "z,D_M_over_z,D_H_over_cH0", zip(zz, np.interp(zz, zg, Dc) / zz, 1 / era(zz)))
    write("figure9_steady_level.csv", "steady_level", [(is_["alpha"] / am,)])

    # Figure 10
    z = np.geomspace(1e-3, 30, 600)
    write("figure10_rate.csv", "z,H_over_H0,H_over_H0_ceiling_3.7", zip(z, era(z), np.minimum(era(z), 3.7)))
    zeq = ((1 - OM) / OM) ** (1 / 3) - 1
    write("figure10_levels.csv", "floor_H_dS_over_H0,ceiling,z_floor_dominates", [(math.sqrt(1 - OM), 3.7, zeq)])
    print("wrote", sorted(os.listdir(OUTDIR)))


if __name__ == "__main__":
    main()
