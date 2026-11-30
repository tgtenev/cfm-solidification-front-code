"""The formation integrated backward in exact General Relativity without a bound on the rate (Section III.H, Appendix).

The shell is dust with spherical symmetry about the axis from the nucleation pole to Earth (the Lemaitre-Tolman-Bondi
solution), with the floor as a constant term, so that each shell evolves by

    (dR/dt)^2 = 2M/R + 2E + (Lambda/3) R^2,

with R the areal radius, M the mass inside the shell and E the shell's energy function. Units: c = 1, lengths in
R_H = c/H0, times in 1/H0, densities in the critical density today, so that 2M/R^3 is the mean density inside a sphere
and Lambda/3 = 1 - Omega_m is the floor's squared rate (Omega_m = 0.304).

Everything Earth receives travels just behind the front, so only the shell that the front is laying matters. Its
state is (R, M, h, s): the areal radius, the mass inside, the expansion rate h = (dR/dt)/R and the slope s = dR/dl
along the shell (s = +1 at the nucleation pole, 0 at the widest sphere, -1 at Earth). The front advances at c in
proper distance. Two rules for the new fabric are tried: shear-free, expanding at the same rate along and across the
front, which gives along the front

    dR/dt = h R + s,   dM/dt = (3/2) rho_lay R^2 s,   dh/dt = -M/R^3 + Lambda/3 - h^2,
    ds/dt = R (h^2 - Lambda/3) + M/R^2 - (3/2) rho_lay R,

which preserve s^2 = 1 + R^2 (h^2 - Lambda/3) - 2M/R; and round, in which each new shell takes the rate that this
identity gives for its own mass and slope. The script integrates backward from closure, where the state is the
nearly flat history of Equation 14 with a small closed curvature K (Omega_K = -K). The density of the matter laid at
the front may be held at a cap, E_cap^2 = Omega_m x + (1 - Omega_m) with x the capped (1+z)^3, sharply (p = inf) or
smoothly (p = 4); the front's own expansion rate is not bounded.

1. Validation: uniform laying in a closed Friedmann shell against the analytic history, and the identity.
2. Backward from closure toward the nucleation pole: the bulk time before closure at which the rate diverges.

Run from the repository root:  py -3 backward_singularity.py   (about a minute; writes backward_singularity-output.txt)
"""
import math
import os

import numpy as np
from scipy.integrate import solve_ivp, quad

HERE = os.path.dirname(os.path.abspath(__file__))
OUTFILE = os.path.join(HERE, "backward_singularity-output.txt")
OM = 0.304
LAM3 = 1 - OM                 # the floor's squared rate, H_dS^2 / H0^2
H0INV_GYR = 14.4


def xeff(x, xcap, p):
    if xcap is None:
        return x
    if math.isinf(p):
        return min(x, xcap)
    return x / (1 + (x / xcap) ** p) ** (1 / p)


def make_rhs(om, xcap, p, rule):
    """Backward in time: tau = -t. y = (R, M, s, ln(1+z), h) for 'shear-free'; h is algebraic for 'round'."""
    def rhs(tau, y):
        R, M, s, l1, h = y
        rho = om * xeff(math.exp(3 * l1), xcap, p)
        rbar = 2 * M / R ** 3
        if rule == "round":
            h2 = LAM3 + rbar + (s * s - 1) / (R * R)
            h = math.sqrt(max(h2, 1e-30))
            ds = -(1 - s * s) / R
            dh = 0.0
            hr = h + 1.5 * (rho - rbar) / h
        else:
            ds = R * (h * h - LAM3) + M / (R * R) - 1.5 * rho * R
            dh = -M / R ** 3 + LAM3 - h * h
            hr = h
        dR = h * R + s
        dM = 1.5 * rho * R * R * s
        return [-dR, -dM, -ds, hr, -dh]
    return rhs


def start_state(om, K, tau0=1e-4):
    """Just before closure: the front at distance ~tau0 from Earth in a nearly flat Friedmann region."""
    h0 = math.sqrt(om + LAM3 - K)
    R = tau0
    M = om / 2 * R ** 3
    s = -math.sqrt(1 - K * R * R)
    return [R, M, s, h0 * tau0, h0]


def front_h(y, rule):
    R, M, s, l1, h = y
    if rule == "round":
        return math.sqrt(max(LAM3 + 2 * M / R ** 3 + (s * s - 1) / (R * R), 0.0))
    return h


def run(om, K, ecap, p, rule, nmax=40.0):
    """Integrate backward per e-fold of the front's expansion, n = -ln(scale); the state gains tau."""
    xcap = None if ecap is None else (ecap ** 2 - LAM3) / om
    rhs_t = make_rhs(om, xcap, p, rule)

    def rhs(n, y):
        h = front_h(y[:5], rule)
        d = rhs_t(y[5], y[:5])
        return [v / h for v in d] + [1.0 / h]

    def hit_pole(n, y):
        return y[0] - 1e-9
    hit_pole.terminal = True
    hit_pole.direction = -1

    def blowup(n, y):
        return 1e8 - front_h(y[:5], rule)
    blowup.terminal = True

    def collapse(n, y):
        R, M, s, l1, h = y[:5]
        return LAM3 + 2 * M / R ** 3 + (s * s - 1) / (R * R) if rule == "round" else 1.0
    collapse.terminal = True

    y0 = start_state(om, K) + [1e-4]
    sol = solve_ivp(rhs, (0.0, nmax), y0, events=(hit_pole, blowup, collapse),
                    rtol=1e-10, atol=1e-14, dense_output=True, max_step=0.02)
    return sol


def ending(sol):
    return ("pole" if sol.t_events[0].size else "rate diverged" if sol.t_events[1].size
            else "recollapse" if sol.t_events[2].size else "tmax")


def main():
    out = []

    def w(x=""):
        out.append(x)
        print(x, flush=True)

    w("1. Validation: uniform laying, closed Friedmann shell with K = 1e-3 (R_c = 31.6 R_H), both rules")
    K = 1e-3
    E = lambda zz: math.sqrt(OM * (1 + zz) ** 3 + LAM3 - K * (1 + zz) ** 2)
    for rule in ("shear-free", "round"):
        sol = run(OM, K, None, math.inf, rule, nmax=2.2)
        ns = np.linspace(0, sol.t[-1], 20001)
        taus = sol.sol(ns)[5]
        for tau in (0.2, 0.5, 0.9):
            y = sol.sol(float(np.interp(tau, taus, ns)))[:5]
            R, M, s, l1, _ = y
            h = front_h(y, rule)
            z = math.expm1(l1)
            chi = quad(lambda zz: 1 / E(zz), 0, z)[0]
            Ra = math.sin(math.sqrt(K) * chi) / math.sqrt(K) / (1 + z)
            ident = s * s - (1 + R * R * (h * h - LAM3) - 2 * M / R)
            w(f"   {rule:10s} tau = {tau:.1f}/H0: z = {z:.4f}  R = {R:.6f} (Friedmann {Ra:.6f})  h = {h:.5f}"
              f" (Friedmann {E(z):.5f})  M/R^3 = {M / R ** 3:.5f} (target {OM * (1 + z) ** 3 / 2:.5f})  identity {ident:+.1e}")
    w()

    w("2. Backward from closure toward the nucleation pole, the laid density capped, the rate not bounded")
    w("   rule        K        E_cap  p     end            bulk time before closure (Gyr)")
    times = []
    for rule in ("shear-free", "round"):
        for K in (1e-3, 1e-4):
            for ecap in (35.0, 135.0):
                for p in (math.inf, 4.0):
                    sol = run(OM, K, ecap, p, rule)
                    t = sol.y[5, -1] * H0INV_GYR
                    times.append(t)
                    w(f"   {rule:10s}  {K:7.1e}  {ecap:5.0f}  {p:4.0f}  {ending(sol):13s}  {t:9.2f}")
    w(f"   Every run ends with the rate diverging, {min(times):.2f} to {max(times):.2f} Gyr before closure.")

    with open(OUTFILE, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
