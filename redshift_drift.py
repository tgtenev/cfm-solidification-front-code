"""Redshift drift over 20 years at z = 5 under Equation 14 with a sharp ceiling (Section V.C, Table 4).

The drift of a source's redshift is dz/dt0 = (1+z) H0 - H(z) (Sandage 1962; Loeb 1998), and the velocity shift over an
interval dt0 is dv = c dz/(1+z). H(z) is Equation 14 with Omega_m = 0.304, capped at a sharp ceiling H_max; without
a ceiling it is the standard model's value. The drift is positive wherever 1 + z > H_max/H0.

Run from the repository root:  py -3 redshift_drift.py   (writes redshift_drift-output.txt)
"""
import os

C = 299_792.458            # km/s
OMEGA_M = 0.304
YEAR = 365.25 * 86400.0    # s
MPC_KM = 3.0856775814913673e19
HERE = os.path.dirname(os.path.abspath(__file__))
OUTFILE = os.path.join(HERE, "redshift_drift-output.txt")


def h_over_h0(z, h_max=None):
    h = ((1.0 - OMEGA_M) + OMEGA_M * (1.0 + z) ** 3) ** 0.5
    return min(h, h_max) if h_max else h


def drift_cm_per_s(z, years, h0_kms_mpc, h_max=None):
    h0 = h0_kms_mpc / MPC_KM                     # 1/s
    zdot = ((1.0 + z) - h_over_h0(z, h_max)) * h0
    return C * 1e5 * zdot * years * YEAR / (1.0 + z)


def main():
    out = []
    z, years = 5.0, 20.0
    out.append(f"Velocity drift over {years:.0f} years at z = {z:.0f}")
    for h0 in (67.4, 68.0, 70.0):
        row = [f"H0 = {h0} km/s/Mpc:"]
        for hm in (3.6, 3.7, 3.8, None):
            label = f"ceiling {hm} H0" if hm else "no ceiling"
            row.append(f"{label} {drift_cm_per_s(z, years, h0, hm):+.1f} cm/s")
        out.append("  ".join(row))
    out.append("The drift is positive where 1 + z > H_max/H0, that is above z = 2.6 to 2.8 for ceilings of 3.6 to 3.8 H0")
    print("\n".join(out))
    with open(OUTFILE, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
