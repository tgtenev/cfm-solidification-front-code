"""The arithmetic of distant starlight: arrival times, the flash's cap, the night sky and pair production
(Sections III.C to III.E and IV.D, Appendix).

1. Arrival. A front that outruns light by the fraction xi delivers light emitted at the front from closure-epoch
   distance D a time xi D/c after closure (Equation 9). Light that a star at redshift z sends a time t4 into its own
   local Day 4 reaches Earth (1+z)(3 days + t4) + xi D/c after closure (Section III.D), since the expansion stretches
   the three local days that precede it by (1+z) (Section III.C). The script gives the distance per day of delay at
   xi = 3.9e-14, where the front crosses Earth's Day-4 and Day-5 past light cones, the arrival from the whole shell at
   the fiducial radius, the naked-eye sky, the redshift that Earth's sky reaches by the end of each day from Day 4 to
   Day 7, the first light of MoM-z14 (z = 14.44) at the distances that formation_history.py gives for ceilings of
   3.60 to 3.79 H0, the time by which every observed galaxy appears across 0 < xi <= 1e-9, the lead above which the
   Andromeda galaxy is first seen after Day 4, the stretch of a three-day proper delay at z = 14, and the seen ages
   t_E/(1+z) (Equation 10). The closure-epoch distance equals today's comoving distance to within a part in a million.
2. The flash's cap. Solidifying a unit volume releases at least (4/3) eps* rho_0 c^2, with the fabric's density
   rho_0 = 3 c^2/(4 pi G L^2) for a plate of thickness L at the Planck length and eps* the residual strain, which
   lies between 3.3e-8 and 1.7e-6 (T. G. Tenev 2026, "The dark-matter effect in the Cosmic Fabric Model. II",
   Zenodo, DOI 10.5281/zenodo.24533993, Section 4.1). The light of a layer dD arrives within xi dD/c, so the flash's
   energy density at Earth is the released density times the radiative fraction f_rad divided by xi; holding it
   below the blackbody value a T^4 at 300 K caps f_rad.
3. The night sky. Stars at their true distances, with a comoving luminosity density j_c of about 1.3e8 solar
   luminosities per cubic megaparsec, deliver a whole-sky flux F = j_c (c/H0) int dz/((1+z)^2 E(z)) under
   Equation 14, compared with the solar constant.
4. Pair production. A gamma ray of energy E_g and a photon of energy eps colliding at angle alpha make an
   electron-positron pair if E_g eps (1 - cos alpha) >= 2 (m_e c^2)^2. Starlight emitted after Day 4 by a galaxy at
   distance s reaches a point at distance r along the sightline only within 1 - cos alpha <~ c t_E (1/s + 1/r).
5. A close passage. A galaxy emitting L_UV = 1e37 W in 10 eV photons, a generous ultraviolet luminosity, fills the
   region 1 million light-years from it with n = L_UV/(4 pi r^2 c eps) photons per cubic meter. Over a path of the
   same length at the peak of the pair-production cross-section, about a quarter of Thomson's, the optical depth is
   n sigma r. The angle restriction of part 4 is left out, so the value is an upper bound.

Run from the repository root:  py -3 starlight_numbers.py   (seconds; writes starlight_numbers-output.txt)
"""
import math
import os

from scipy.integrate import quad
from scipy.optimize import brentq

HERE = os.path.dirname(os.path.abspath(__file__))
OUTFILE = os.path.join(HERE, "starlight_numbers-output.txt")

c = 2.99792458e8          # m/s
G = 6.674e-11
A_RAD = 7.5657e-16        # radiation constant [J m^-3 K^-4]
LY = 9.4607e15            # m
YR = 3.15576e7            # s
MPC = 3.0857e22           # m
L_SUN = 3.828e26          # W
F_SUN = 1361.0            # solar constant [W/m^2]
L_PLANCK = 1.616e-35      # m
RH_GLY = 14.4
H0 = c / (RH_GLY * 1e9 * LY)
OM = 0.304
R_C = 31.6
T_E = 6000.0              # yr
XI = 3.9e-14
ME_C2 = 0.51099895e6      # eV
EV = 1.602176634e-19      # J
SIGMA_T = 6.6524587e-29   # Thomson cross-section [m^2]
DAY_YR = 1 / 365.25       # one day in years
Z_MOM = 14.44             # MoM-z14 (Naidu et al. 2026)
D_MOM = ((3.60, 67.3), (3.70, 66.0), (3.79, 64.9))   # (ceiling H_max/H0, its distance in Gly), formation_history.py


def E(z):
    return math.sqrt((1 - OM) + OM * (1 + z) ** 3)


def d_comoving_gly(z):
    """Comoving distance under Equation 14, in Gly; the ceiling sets in only above z = 2.4."""
    return RH_GLY * quad(lambda x: 1 / E(x), 0, z)[0]


def arrival_days(z, d_gly, xi=XI, t4=0.0):
    """Days after closure at which Earth receives light sent t4 days into a star's local Day 4 (Section III.D)."""
    return (1 + z) * (3.0 + t4) + xi * d_gly * 1e9 / DAY_YR


def main():
    out = []

    def w(s=""):
        out.append(s)
        print(s, flush=True)

    w("1. Arrival at xi = 3.9e-14")
    d_day = DAY_YR / XI / 1e9             # Gly per day of delay
    w(f"   one day of delay per {d_day:.1f} Gly; the front crosses Earth's Day-4 cone (3 days) at {3 * d_day:.0f} Gly"
      f" and the Day-5 cone (4 days) at {4 * d_day:.0f} Gly")
    shell = math.pi * R_C * RH_GLY
    w(f"   the whole shell, pi R_c = {shell:.0f} Gly at R_c = 31.6 R_H: last flash light {shell / d_day:.1f} days after closure")
    w("   first light reaches Earth (1+z)(3 days + t4) + xi D/c after closure, for light sent t4 into local Day 4:")
    late = (4.0 - XI * 3e6 / DAY_YR) / (1 + 1e-3) - 3.0
    w(f"   the naked-eye sky, z < 1e-3 and D <= 3 million ly: seen on Day 4 unless formed in the last"
      f" {(1 - late) * 24 * 60:.1f} minutes of its local Day 4")
    for day in (4, 5, 6, 7):
        z = brentq(lambda x: arrival_days(x, d_comoving_gly(x)) - day, 0.0, 3.0)
        w(f"   stars formed as their Day 4 begins are seen by the end of Earth's Day {day} out to z = {z:.2f}"
          f" (comoving distance {d_comoving_gly(z):.1f} Gly)")
    for emax, d in D_MOM:
        first, last = arrival_days(Z_MOM, d), arrival_days(Z_MOM, d, t4=1.0)
        w(f"   MoM-z14 at {d} Gly (ceiling {emax:.2f} H0): first light {first:.1f} days after closure"
          f" ({first / 7:.1f} weeks), or {last:.1f} days ({last / 7:.1f} weeks) if formed at the end of its Day 4")
    d_far = D_MOM[0][1]
    for xi in (1e-9, 9e-10, 1.5e-11):
        yrs = arrival_days(Z_MOM, d_far, xi=xi) * DAY_YR
        w(f"   xi = {xi:.1e}: every observed galaxy is in Earth's sky {yrs:.2f} yr after closure; the front's lag"
          f" xi D/c at {d_far} Gly is {xi * d_far * 1e9:.1f} yr, {100 * xi * d_far * 1e9 / T_E:.2f} percent of t_E")
    xi_m31 = (4.0 - 3.0) * DAY_YR / 3e6
    w(f"   the Andromeda galaxy (3 million ly), formed as its Day 4 begins, is first seen after Day 4 above"
      f" xi = {xi_m31:.2e}")
    w(f"   a fixed proper delay of 3 days at z = 14 arrives stretched to {15 * 3} days ({15 * 3 / 7:.1f} weeks)")
    w(f"   seen ages t_E/(1+z): z = 1 {T_E / 2:.0f} yr, z = 9 {T_E / 10:.0f} yr, z = 0.05 {T_E / 1.05:.0f} yr")
    w()

    w("2. The flash's cap, against a 300 K blackbody at Earth")
    rho0c2 = 3 * c ** 4 / (4 * math.pi * G * L_PLANCK ** 2)        # J/m^3
    u_crit = 3 * H0 ** 2 * c ** 2 / (8 * math.pi * G)
    u_bb = A_RAD * 300.0 ** 4
    w(f"   rho_0 c^2 = {rho0c2:.3e} J/m^3, critical energy density u_crit = {u_crit:.3e} J/m^3, a T^4(300 K) = {u_bb:.3e} J/m^3")
    for eps in (3.3e-8, 1.7e-6):
        u_lat = 4.0 / 3.0 * eps * rho0c2
        f_rad = u_bb * XI / u_lat
        w(f"   eps* = {eps:.1e}: released {u_lat:.2e} J/m^3 = {u_lat / u_crit:.1e} u_crit; f_rad < a T^4 xi / u = {f_rad:.1e}")
    w()

    w("3. The night sky with every star at its true distance")
    jc = 1.3e8 * L_SUN / MPC ** 3
    I14 = quad(lambda z: 1 / ((1 + z) ** 2 * E(z)), 0, math.inf)[0]
    Ieds = quad(lambda z: 1 / (1 + z) ** 3.5, 0, math.inf)[0]
    F14 = jc * (c / H0) * I14
    Feds = jc * (c / H0) * Ieds
    w(f"   Equation 14: F = {F14:.2e} W/m^2 = {F14 / F_SUN:.1e} of the solar constant;"
      f" matter only (Omega_m = 1): {Feds:.2e} W/m^2 = {Feds / F_SUN:.1e}")
    w()

    w("4. Pair production by starlight emitted after Day 4 (t_E = 6,000 yr)")
    ly_per_gly = 1e9

    def threshold_tev(eps_ev, s_ly, r_ly):
        omc = T_E * (1 / s_ly + 1 / r_ly)
        return 2 * ME_C2 ** 2 / (eps_ev * omc) / 1e12, omc

    t, omc = threshold_tev(1.0, 3e6, 1e30)
    w(f"   galaxy at s = 3 million ly, far interaction point: 1 - cos alpha <= {omc:.2e}, alpha <= "
      f"{math.degrees(math.acos(1 - omc)):.2f} deg, threshold against 1 eV light {t:.0f} TeV")
    r01 = quad(lambda z: 1 / E(z), 0, 0.1)[0] * RH_GLY * ly_per_gly
    t, omc = threshold_tev(1.0, 1e9, r01)
    w(f"   galaxy at s = 1 Gly, interaction point at z = 0.1 (r = {r01 / 1e9:.2f} Gly): threshold {t:.0f} TeV")
    t, omc = threshold_tev(10.0, 1e6, 1e30)
    w(f"   a single galaxy at s = 1 million ly, 10 eV ultraviolet light: threshold {t:.0f} TeV")
    w(f"   1 TeV = {1e12 * EV:.2e} J; 1 eV = 1.60e-19 J")
    w()

    w("5. The optical depth of a close passage")
    l_uv, eps_uv, r = 1e37, 10.0 * EV, 1e6 * LY
    n = l_uv / (4 * math.pi * r ** 2 * c * eps_uv)
    sigma = 0.26 * SIGMA_T
    w(f"   a galaxy emitting {l_uv:.0e} W in 10 eV photons: {n:.0f} photons per cubic meter at 1 million ly;"
      f" over that path at the peak cross-section {sigma:.2e} m^2 the optical depth is at most {n * sigma * r:.1e}")

    with open(OUTFILE, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
