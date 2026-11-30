"""The arithmetic of distant starlight: arrival times, the flash's cap, the night sky and pair production
(Sections III.C to III.E and IV.D, Appendix).

1. Arrival. A front that outruns light by the fraction xi delivers light emitted at the front from closure-epoch
   distance D a time xi D/c after closure (Equation 9). The script gives the distance per day of delay at
   xi = 3.9e-14, where the front crosses Earth's Day-4 and Day-5 past light cones, the arrival from the whole shell at
   the fiducial radius, the first part of local Day 4 within which a star at 67 Gly must form to be seen on Earth's
   Day 4, the stretch of a three-day proper delay at z = 14, and the seen ages t_E/(1+z) (Equation 10).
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

Run from the repository root:  py -3 starlight_numbers.py   (seconds; writes starlight_numbers-output.txt)
"""
import math
import os

from scipy.integrate import quad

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


def E(z):
    return math.sqrt((1 - OM) + OM * (1 + z) ** 3)


def main():
    out = []

    def w(s=""):
        out.append(s)
        print(s, flush=True)

    w("1. Arrival at xi = 3.9e-14")
    d_day = (1 / 365.25) / XI / 1e9       # Gly per day of delay
    w(f"   one day of delay per {d_day:.1f} Gly; the front crosses Earth's Day-4 cone (3 days) at {3 * d_day:.0f} Gly"
      f" and the Day-5 cone (4 days) at {4 * d_day:.0f} Gly")
    shell = math.pi * R_C * RH_GLY
    w(f"   the whole shell, pi R_c = {shell:.0f} Gly at R_c = 31.6 R_H: last flash light {shell / d_day:.1f} days after closure")
    for dg in (64.9, 66.0, 67.3):
        w(f"   a star at {dg} Gly is made on and seen on Day 4 if it forms within the first {24 * (1 - dg / d_day):.2f} hours"
          f" of its local Day 4")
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
    w(f"   1 TeV = {1e12 * 1.602176634e-19:.2e} J; 1 eV = 1.60e-19 J")

    with open(OUTFILE, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
