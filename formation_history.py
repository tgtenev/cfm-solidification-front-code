"""The formation history under a sharp ceiling (Sections III.D and III.H, Appendix).

The history is Equation 14 with Omega_m = 0.304, held at E_max = H_max/H0 above the redshift z_sat where it reaches the
ceiling, at the fiducial closure radius R_c = 31.6 R_H, with R_H = c/H0 = 14.4 Gly and 1/H0 = 14.4 Gyr. In conformal
terms the front sweeps the polar angle pi from the nucleation pole to Earth, so the comoving distance from closure
back to the seed is pi R_c. Below z_sat that distance is D(z) = int_0^z dz'/E; above it, D grows by (1+z)/E_max, so
the seed lies at 1 + z_n = (1 + z_sat) + E_max (pi R_c - D_sat), and the e-folds of the saturated epoch are
ln[(1 + z_n)/(1 + z_sat)]. The bulk time of formation is the lookback time to z_sat plus those e-folds over E_max.

It prints the formation's numbers at the ceilings the paper quotes, the comoving distance without a ceiling, the
ceiling below which no space existed at z = 1,090, the distance of MoM-z14 (z = 14.44) at closure and the largest
front lead that keeps its first light within one day, and the share of the shell solidified when the light now
arriving from DESI's farthest measurement (z = 2.33) left its source.

Run from the repository root:  py -3 formation_history.py   (seconds; writes formation_history-output.txt)
"""
import math
import os

from scipy.integrate import quad
from scipy.optimize import brentq

HERE = os.path.dirname(os.path.abspath(__file__))
OUTFILE = os.path.join(HERE, "formation_history-output.txt")
OM = 0.304
R_C = 31.6
PI_RC = math.pi * R_C
RH_GLY = 14.4
H0INV_GYR = 14.4
Z_MOM = 14.44           # MoM-z14 (Naidu et al. 2026)
Z_REC = 1090.0          # where standard cosmology places the release of the microwave background


def E(z):
    return math.sqrt((1 - OM) + OM * (1 + z) ** 3)


def D(z):
    return quad(lambda x: 1 / E(x), 0, z, limit=400)[0]


def z_sat(emax):
    return ((emax ** 2 - (1 - OM)) / OM) ** (1 / 3) - 1


def history(emax):
    zs = z_sat(emax)
    ds = D(zs)
    zn1 = (1 + zs) + emax * (PI_RC - ds)
    efolds = math.log(zn1 / (1 + zs))
    t_sat = quad(lambda x: 1 / ((1 + x) * E(x)), 0, zs, limit=400)[0]
    t_form = (t_sat + efolds / emax) * H0INV_GYR
    d_mom = (ds + (Z_MOM - zs) / emax) if Z_MOM > zs else D(Z_MOM)
    return zs, zn1, efolds, t_form, d_mom * RH_GLY


def main():
    out = []

    def w(s=""):
        out.append(s)
        print(s, flush=True)

    d_inf = quad(lambda x: 1 / E(x), 0, math.inf, limit=500)[0]
    w(f"Without a ceiling the comoving distance converges: D(infinity) = {d_inf:.3f} R_H, against pi R_c = {PI_RC:.1f} R_H"
      f" = {PI_RC * RH_GLY:.0f} Gly")
    w()
    w("E_max   z_sat   1+z_n     z_n      e-folds   formation (Gyr)   seed R_c/(1+z_n) (R_H)  c/(pi H_max) (R_H)"
      "   D(MoM-z14) (Gly)   largest lead (1 day)")
    for emax in (3.37, 3.58, 3.6, 3.7, 3.79, 3.8, 4.0, 10.0, 100.0):
        zs, zn1, n, t, dm = history(emax)
        xi = 1.0 / (dm * 1e9 * 365.25)
        w(f"{emax:6.2f}  {zs:5.2f}  {zn1:8.1f}  {zn1 - 1:8.1f}   {n:5.2f}      {t:7.2f}             {R_C / zn1:.2e}"
          f"              {1 / (math.pi * emax):.2e}          {dm:6.1f}             {xi:.2e}")
    w()
    e_rec = brentq(lambda e: history(e)[1] - (1 + Z_REC), 4.0, 50.0)
    w(f"The seed lies below z = {Z_REC:.0f}, so that no space existed there, for ceilings below E_max = {e_rec:.2f}")
    w()
    theta = D(2.33) / R_C
    unmade = (2 * theta - math.sin(2 * theta)) / (2 * math.pi)
    w(f"When the light now arriving from z = 2.33 left its source, the front lay at the polar angle"
      f" theta = D(2.33)/R_c = {D(2.33):.3f}/{R_C} = {theta:.4f} from Earth; the cap still unmade held"
      f" (2 theta - sin 2 theta)/(2 pi) = {unmade:.2e} of the shell's volume, so {100 * (1 - unmade):.4f} percent had"
      f" solidified")

    with open(OUTFILE, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
