"""The lensing that survives if each mass element's field counts only after the element was created (Section IV.D, Appendix).

The solidification front runs toward Earth, ahead of the light by c tau at a place of seen age tau. A mass element a
displacement s from a point on a ray, with s_par its component away from Earth, is created when the front reaches
it, a time s_par/c before the point's own creation, and the photon passes the point a time tau after the front did.

- A field that appears everywhere at once with its mass reaches the photon wherever the element already exists when
  the photon passes, s_par >= -c tau, a half-space.
- A field that spreads outward at c from the element's creation reaches the photon only where |s| - s_par <= c tau,
  a paraboloid.

1. The retained fraction of a point lens's deflection under the two counts, from the deflection kernel.
2. Galaxy and cluster lenses at the seen ages of z = 0.2, 0.5 and 1 (t_E = 6,000 yr), as point lenses.
3. Extended lenses: a cored isothermal sphere, truncated, from the projected mass and the kernel of each element.
4. Structure much wider than c tau, which produces cosmic shear and lenses the microwave background: each element
   keeps half its deflection, so the lensing power falls to one quarter.

Run from the repository root:  py -3 causal_lensing.py   (a minute; writes causal_lensing-output.txt)
Requires sympy, numpy, scipy.
"""
import numpy as np
import sympy as sp
from scipy.integrate import quad

out = []
def w(s=''):
    print(s)
    out.append(s)

# ---------------------------------------------------------------------------------------------------------------
w('1. A point lens: the ray at impact parameter D, u = position along the ray past closest approach (toward Earth)')
D, u, ct = sp.symbols('D u c_tau', positive=True)
uu = sp.symbols('u0', real=True)
kern = D / (D**2 + u**2)**sp.Rational(3, 2)                         # deflection per unit length, full integral 2/D
full = sp.integrate(kern, (u, -sp.oo, sp.oo))
partial = sp.simplify(sp.integrate(kern, (u, uu, sp.oo)) / full)
w(f'   full integral of the kernel: {full}; fraction accumulated beyond u0: {partial}')
f_con = sp.simplify(partial.subs(uu, -ct))
z0 = (D**2 - ct**2) / (2 * ct)
f_wave = sp.simplify(partial.subs(uu, z0))
w(f'   field laid with the matter (felt from u0 = -c tau):        f = {f_con}')
w(f'   field spreading at c (felt from u0 = (D^2 - c^2 tau^2)/(2 c tau)): f = {f_wave}')
w(f'   limits for D >> c tau: laid {sp.limit(f_con, D, sp.oo)}, spreading {sp.limit(f_wave * D**2 / ct**2, D, sp.oo)} (c tau / D)^2')
fc = sp.lambdify((D, ct), f_con)
fw = sp.lambdify((D, ct), f_wave)
w()

# ---------------------------------------------------------------------------------------------------------------
w('2. Point lenses at the seen ages of three lens redshifts, t_E = 6,000 yr, tau = t_E / (1 + z), 1 kpc = 3,261.6 ly')
ly_per_kpc = 3261.6
cases = [(0.2, 6000 / 1.2), (0.5, 6000 / 1.5), (1.0, 6000 / 2.0)]
w('    z_L    tau (yr)   c tau (kpc)   b (kpc)   laid with the matter   spreading at c')
for zl, tau in cases:
    ctk = tau / ly_per_kpc
    for bk in [2.0, 5.0, 200.0]:
        w(f'   {zl:4.1f}   {tau:7.0f}     {ctk:6.3f}      {bk:6.0f}        {fc(bk, ctk):.3f}              {fw(bk, ctk):.2e}')
w('   With the field laid with the matter, the light feels a lens only from the time the front reaches it, c tau before')
w('   closest approach; for b >> c tau about half the deflection remains. Spreading at c, a field keeps 3 to 37 percent')
w('   for galaxies at 2 to 5 kpc and about 1e-4 for clusters at 200 kpc.')
w()

# ---------------------------------------------------------------------------------------------------------------
w('3. Extended lenses: cored isothermal sphere, projected density Sigma(R) proportional to 1/sqrt(R^2 + r_c^2), zero')
w('   beyond R_t. Each element at projected distance D from the ray keeps the fraction f(D) of its deflection, so the')
w('   retained radial deflection is int dD f(D) J(D) / int dD J(D), with J(D) = int Sigma(|b + D e_theta|) cos(theta) dtheta.')
def retained(b, rc, Rt, ctk, ffun):
    def Sig(R):
        return 1.0 / np.sqrt(R * R + rc * rc) if R <= Rt else 0.0
    def J(Dd):
        def g(th):
            return Sig(np.sqrt(b * b + Dd * Dd + 2 * b * Dd * np.cos(th))) * np.cos(th)
        pts = []
        cth = (Rt * Rt - b * b - Dd * Dd) / (2 * b * Dd) if Dd > 0 else 2.0
        if -1 < cth < 1:
            pts = [np.arccos(cth)]
        return 2 * quad(g, 0, np.pi, points=pts or None, limit=200, epsabs=1e-12, epsrel=1e-10)[0]
    Dmax = b + Rt
    brk = sorted(set([min(b, Dmax), abs(Rt - b)]))
    num = quad(lambda Dd: ffun(Dd, ctk) * J(Dd), 0, Dmax, points=brk, limit=400, epsabs=1e-12, epsrel=1e-8)[0]
    den = quad(J, 0, Dmax, points=brk, limit=400, epsabs=1e-12, epsrel=1e-8)[0]
    return num / den
lenses = [('galaxy, r_c = 0.1 kpc, R_t = 100 kpc', 0.1, 100.0, [2.0, 5.0]),
          ('cluster, r_c = 20 kpc, R_t = 2000 kpc', 20.0, 2000.0, [200.0])]
w(f'   check of the quadrature: f = 1 retains {retained(2.0, 0.1, 100.0, 1.0, lambda Dd, c_: 1.0):.6f},'
  f' f = 1/2 retains {retained(2.0, 0.1, 100.0, 1.0, lambda Dd, c_: 0.5):.6f}')
w('    lens                                    z_L   b (kpc)   laid with the matter   spreading at c')
for name, rc, Rt, bs in lenses:
    for zl, tau in cases:
        ctk = tau / ly_per_kpc
        for bk in bs:
            rl = retained(bk, rc, Rt, ctk, fc)
            rw = retained(bk, rc, Rt, ctk, fw)
            w(f'   {name:40s} {zl:3.1f}   {bk:6.0f}          {rl:.3f}               {rw:.2e}')
w('   The extended lens keeps about what a point lens keeps. Matter within c tau of the ray contributes in full, but the')
w('   pulls of the matter outside the ray\'s radius, which cancel in General Relativity, no longer cancel, since the near side is kept')
w('   more fully than the far side. The deficit of the laid field is 25 to 42 percent for the galaxy at 2 to 5 kpc and')
w('   50 percent for the cluster at 200 kpc.')
w()

# ---------------------------------------------------------------------------------------------------------------
w('4. Structure much wider than c tau: f -> 1/2 for every element, so the deflection, the convergence and the shear')
w('   are halved and the lensing power is a quarter of GR\'s, whatever the redshift of the lensing structure.')
for zl, tau in cases + [(3.0, 1500.0)]:
    ctk = tau / ly_per_kpc
    w(f'   z = {zl:3.1f}: c tau = {ctk:.2f} kpc; f at D = 1 Mpc = {fc(1000.0, ctk):.4f}, at D = 100 Mpc = {fc(1e5, ctk):.6f}')
w('   A detection at 40 to 43 sigma measures the amplitude of the background\'s lensing to about 2.5 percent, against')
w('   which an amplitude of one quarter is excluded. The deficit is removed only if the geometry the front lays at its')
w('   edge already holds the field of the matter that it will reach later, a condition on the as-created state.')

with open(__file__.replace('.py', '-output.txt'), 'w', encoding='utf-8', newline='\n') as fh:
    fh.write('\n'.join(out) + '\n')
