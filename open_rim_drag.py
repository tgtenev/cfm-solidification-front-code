"""The drag of the precursor fluid on the open rim during formation, and the strain it would leave (Section III.A, Appendix).

While the shell forms, a cap stays open from nucleation to closure, moving through the fourth dimension at the radial
speed H R. Every photon Earth receives travels behind the rim, through fabric of age t_E/(1+z). A slip W of the fluid
past the plate exerts a traction on each face; balancing the net in-plane traction 2 f eta_f W/delta over a length l
with the shear stress mu_0 Gamma/l, with the fluid's viscosity eta_f = mu_0/(2 v) for a kinetic velocity v, gives a
fabric strain

    Gamma = f (W/v)(l/delta),

times t/tau_M where the fabric is younger than the fluid's Maxwell relaxation time tau_M. The tolerance is the
isotropy of the microwave background, Gamma < 1e-5. Assumptions: f = 0.5 is the net share of the two faces'
tractions, l/delta = 1 (a floor on the strain), and the plate's thickness L is the Planck length.

Two readings of the motion are compared:
  (I) the moving cap pushes the fluid aside: the slip is at least H R, which is several times c during formation;
  (T) the fluid passes through the moving plate, which keeps only its accreted share: the only flow is the
      accretion's draw, W = 3 rho_0 H/rho_f, where the fabric's density rho_0 = mu_0/c^2 and rho_f is the fluid's
      four-dimensional density. A fluid with relaxation time tau_M and kinetic velocity v holds rho_f at most
      rho_0/(2 v tau_M L) (its density ceiling), so the draw is at least 6 v tau_M H and Gamma at least 6 f H tau_M.
      The strain stays below the tolerance if and only if tau_M <= tol/(6 f H_max), with rho_f close to its ceiling.
The formation history is Equation 14 (Omega_m = 0.304) with a sharp ceiling, at the fiducial closure radius.

Run from the repository root:  py -3 open_rim_drag.py   (seconds; writes open_rim_drag-output.txt)
"""
import math
import os

from scipy.integrate import quad
from scipy.optimize import brentq

HERE = os.path.dirname(os.path.abspath(__file__))
OUTFILE = os.path.join(HERE, "open_rim_drag-output.txt")

c = 2.998e8                      # m/s
LY = 9.461e15                    # m
YR = 3.156e7                     # s
L = 1.616e-35                    # plate thickness, about the Planck length [m]
RH = 14.4e9 * LY                 # Hubble radius c/H0 [m]
H0 = c / RH                      # 1/s
OM = 0.304
EDS2 = 1.0 - OM
R_C = 31.6                       # fiducial closure radius [R_H]
T_E = 6000 * YR                  # Earth's age since closure [s]
D_OBS = 46e9 / 14.4e9            # comoving radius of the observable universe [R_H]
D_LAST = 6000 / 14.4e9           # the front 6,000 ly from Earth [R_H]
TOL = 1e-5                       # isotropy tolerance
CAPS = (3.6, 100.0)              # ceilings H_max/H0: the lowest sharp ceiling the data allow, and the paper's 100 H0
F_ASYM = 0.5                     # net share of the face tractions


def E_unc(z):
    return math.sqrt(EDS2 + OM * (1 + z) ** 3)


class History:
    """The formation history under a sharp ceiling, H = min(H_GR, H_max)."""

    def __init__(self, emax):
        self.emax = emax
        self.zs = ((emax ** 2 - EDS2) / OM) ** (1 / 3) - 1
        self.Ds = quad(lambda z: 1 / E_unc(z), 0, self.zs, limit=400)[0]
        self.zn1 = (1 + self.zs) + emax * (math.pi * R_C - self.Ds)
        self.z_obs = self.z_of_D(D_OBS)

    def E(self, z):
        return min(E_unc(z), self.emax)

    def D(self, z):
        if z <= self.zs:
            return quad(lambda x: 1 / E_unc(x), 0, z, limit=400)[0]
        return self.Ds + (z - self.zs) / self.emax

    def z_of_D(self, D):
        return brentq(lambda z: self.D(z) - D, 0.0, self.zn1)

    def Rdot(self, z):
        """Radial speed H R through the fourth dimension, in units of c."""
        return R_C * self.E(z) / (1 + z)


def gamma(W, v, t=None, tau_m=None, f=F_ASYM, l_over_delta=1.0):
    g = f * (W / v) * l_over_delta
    if t is not None and tau_m is not None:
        g *= min(1.0, t / tau_m)
    return g


def main():
    out = []

    def w(s=""):
        out.append(s)
        print(s, flush=True)

    hist = [History(x) for x in CAPS]
    w("(I) The cap pushes the fluid aside: slip W = H R, v = c/2, f = 0.5, l/delta = 1, tau_M = 3e9 s")
    ratios = []
    for h in hist:
        w(f"   E_max = {h.emax}:  epoch                                 fabric age (yr)  W/c     Gamma     Gamma/tolerance")
        for name, z in (("front at the edge of the observable universe", h.z_obs), ("z = 3", 3.0), ("z = 1", 1.0),
                        ("z = 0.1", 0.1), ("front 6,000 ly from Earth", h.z_of_D(D_LAST))):
            t = T_E / (1 + z)
            W = h.Rdot(z) * c
            g = gamma(W, 0.5 * c, t, 3e9)
            ratios.append(g / TOL)
            w(f"      {name:44s} {t / YR:10.4g}  {W / c:6.2f}  {g:8.3g}  {g / TOL:9.2e}")
    w(f"   The strain exceeds the tolerance by a factor of {min(ratios):.1e} to {max(ratios):.1e}.")
    w()
    w("(T) The fluid passes through the plate: the draw W = 3 rho_0 H/rho_f, largest at the ceiling")
    for h in hist:
        Hm = h.emax * H0
        lo = {v: 3 * F_ASYM * Hm * L / (TOL * v * c) for v in (0.5, 0.1)}
        w(f"   E_max = {h.emax}: Gamma < 1e-5 needs rho_f/(rho_0/L) >= {lo[0.5]:.2e} (v = c/2), {lo[0.1]:.2e} (v = 0.1c);"
          f" the density ceiling allows it if and only if tau_M <= {TOL / (6 * F_ASYM * Hm):.2e} s")
        for tm in (3.5e5, 3.0e9):          # two illustrative relaxation times inside the window
            w(f"      for example tau_M = {tm:.1e} s: Gamma >= 6 f H_max tau_M = {6 * F_ASYM * Hm * tm:.2e}; rho_f must lie"
              f" within a factor {TOL / (6 * F_ASYM * Hm * tm):.3g} of its ceiling")

    with open(OUTFILE, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
