# Code for "The Creation Surface as a Solidification Front"

This repository holds the code and the outputs behind the paper by T. G. Tenev, C. B. Ward and M. F. Horstemeyer, *The Creation Surface as a Solidification Front: Distant Starlight and the Hubble Relation from the Cosmic Fabric Model's Formation Epoch*, prepared for the *Proceedings of the Tenth International Conference on Creationism* (2027).
Each release is archived on Zenodo with its own DOI.

## Layout

Every script is run from the root of this repository, with Python 3 and the packages of `requirements.txt`.
The opening lines of each script that computes a result state what it computes, the sections of the paper it supports, its command and its run time.
Its output is committed beside it as `<script>-output.txt`, or in `figure_data/` for the figures, and a run writes it again.
On Windows, `py -3` serves for `python`.

| File | What it computes |
|---|---|
| `likelihoods.py` | The shape-only chi-squared of an expansion history against Pantheon+ (1,580 light curves, full covariance) and DESI DR2 BAO (13 distances), with the supernova offset and the acoustic scale profiled |
| `expansion_fits.py` | Steady expansion, the matter era of Equation 14, each data set alone, the structural alternatives of Table 2, the ruler-free product, and a supernova luminosity that evolves with redshift |
| `age_dependent_expansion.py` | The test of expansion that depends on the fabric's age, with a six-knot spline for the redshift law |
| `curvature_free_fit.py` | Equation 14 with the curvature term free |
| `ceiling_bounds.py` | The sharp and smooth ceilings on the early expansion rate, with DESI's Lyman-alpha measurement as a point and over its redshift range |
| `formation_history.py` | The formation history under a sharp ceiling: e-folds, duration, the seed's redshift, the distance of MoM-z14, the front's largest lead, the ceiling below which no space existed at z = 1,090, and the shell's completeness |
| `backward_singularity.py` | The formation integrated backward in exact General Relativity (Lemaitre-Tolman-Bondi) without a bound on the rate |
| `open_rim_drag.py` | The strain that the precursor fluid's drag on the open rim would leave, under the two readings of its motion |
| `starlight_numbers.py` | Arrival times of flash light and first starlight, the flash's cap, the night sky's brightness, the thresholds of pair production and the optical depth of a close passage |
| `causal_lensing.py` | The lensing that survives if each mass element's field counts only after the element was created |
| `redshift_drift.py` | The redshift drift at z = 5 under a sharp ceiling |
| `figure_data.py` | The numbers plotted in Figures 8 to 10, in `figure_data/` |
| `data/` | `fetch_data.py`, which downloads the public data from their sources, and `SHA256SUMS` (`data/README.md`) |

## Running

```
python -m pip install -r requirements.txt
python data/fetch_data.py
python expansion_fits.py
```

Then any other script. `age_dependent_expansion.py` takes about fifteen minutes on six processes, `ceiling_bounds.py` about ten, `expansion_fits.py` and `curvature_free_fit.py` a few, and the rest seconds to a minute.

## The paper's results

| Result | Paper | Code |
|---|---|---|
| Steady expansion: chi-squared 2,045 (Pantheon+), 14,606 (DESI), 16,652 (both) | §IV.A, Table 2 | `expansion_fits.py`, part 1 |
| Equation 14: Omega_m = 0.304 +- 0.008, chi-squared 1,399.8 for 1,590 degrees of freedom (1,389 + 10.9); H_dS = 0.834 H0; the floor dominates below z = 0.32 and the expansion accelerates below z = 0.66 | §§III.G, IV.A, IV.B | `expansion_fits.py`, part 2 |
| Each data set alone reproduces its published Omega_m within 0.002 | §IV | `expansion_fits.py`, part 3 |
| The closed history without a floor (3,499.9, best at the flat limit), the evolving floor (w = -0.911 +- 0.040, 2.2 sigma; DESI alone -0.91 +- 0.08), the Planck floor (1,401.6), matter added linearly to the rate (1,452.3 at the Planck floor; 1,393.9 with floor and exponent free) | §IV.B, Table 2, Appendix | `expansion_fits.py`, part 4 |
| The ruler-free product D_M H/c: +22% (z = 0.51) and +94% (z = 2.33) in the data, +16% and +94% in the fit | §IV.A | `expansion_fits.py`, part 5 |
| Steady expansion matches Pantheon+ alone (chi-squared 1,386.7, against 1,388.9 for Equation 14) only if the supernova luminosity drifts by 0.596 mag per unit redshift, about 0.6 in the paper | §V | `expansion_fits.py`, part 6 |
| Age-dependent expansion: 1,476.6 for today's fabric at its mature rate, 1,544.7 at the Planck floor, 1,394.5 only at s = 0.68 | §IV.B, Table 2, Appendix | `age_dependent_expansion.py` |
| Curvature free: Omega_K = +0.049 (1.3 sigma from flat); closed shells down to 10 R_H (one-sided 95 percent) and 4 R_H (three standard deviations), Omega_m 0.307 and 0.318 there | §IV.B, Appendix | `curvature_free_fit.py` |
| Sharp ceilings at 3.2 and 3.0 H0 (1,432.3, 1,521.2); the bound near 3.4 H0 with the Lyman-alpha measurement as a point and 3.6 to 3.8 H0 over its redshift range; the smooth ceiling's bound of 8.2 to 8.9 H0, its dip near 13 H0, Omega_m near 0.34; the rate 4.2 percent below Equation 14 at z = 2.33 for a smooth ceiling at 10 H0 | §IV.C, Table 2, Appendix | `ceiling_bounds.py` |
| D(infinity) = 3.3 R_H against pi R_c = 99 R_H; 4.6 to 4.7 e-folds, 28.9 to 29.7 Gyr and seeds at z = 355 to 375 at 3.6 to 3.8 H0; 5.7 e-folds, 14.6 Gyr and z = 9,700 at 100 H0; MoM-z14 at 67 Gly or nearer; no space at z = 1,090 below 11 H0; 99.998 percent of the shell solidified when the z = 2.33 light left | §§III.D, III.G, III.H, Appendix | `formation_history.py` |
| The expansion rate diverges 13.8 to 13.9 Gyr before closure without a rate bound, with the density of newly laid matter capped | §III.H, Appendix | `backward_singularity.py` |
| The open rim's drag: about a million times the tolerance if the fluid is pushed aside; tau_M <= 4e11 s at the lowest sharp ceiling, 3.6 H0, and 1.5e10 s at 100 H0 if it passes through the plate | §III.A, Appendix | `open_rim_drag.py` |
| One day of delay per 70 Gly at xi = 3.9e-14; the front under Earth's Day-4 and Day-5 cones to 210 and 280 Gly; the whole shell within three weeks; the naked-eye sky on Day 4; the sky to z = 0.31, 0.63, 0.95 and 1.27 by the ends of Days 4 to 7; MoM-z14 first seen 47 days after closure, or 63 days if its stars formed late in their Day 4; every observed galaxy in the sky within about 70 yr at xi = 1e-9 and about 1 yr at xi = 1.5e-11; the Andromeda galaxy after Day 4 above xi = 9e-10; 45 days for a three-day delay at z = 14; seen ages; the flash's cap below 5e-125 and 1e-126; the night sky at about 1e-10 of the solar constant; pair production at 3.6 degrees, 260 TeV, 50,000 TeV and 9 TeV; a close passage's optical depth of about 3e-6 | §§III.C, III.D, III.E, IV.D, Appendix | `starlight_numbers.py` |
| Lensing kept: 58 to 80 percent for galaxies, about 50 percent for clusters, about 25 percent of the cosmic-shear power; 3 to 37 percent and about 1e-4 for a field spreading at c | §IV.D, Appendix | `causal_lensing.py` |
| Redshift drift of +15 to +17 cm/s over 20 years at z = 5 for ceilings of 3.6 to 3.8 H0, against -15 cm/s without one | §V.C, Table 4 | `redshift_drift.py` |
| Figures 8, 9 and 10 | Figures 8 to 10 | `figure_data.py` |

## Data

The scripts read two public data sets, which are not redistributed here because their releases state no licence:
Pantheon+ (Scolnic et al. 2022; Brout et al. 2022) and the DESI DR2 BAO measurements (DESI Collaboration, Abdul Karim et al. 2025).
`data/fetch_data.py` downloads them from their sources at pinned commits and checks their SHA-256 against `data/SHA256SUMS`; `data/README.md` gives the sources.

## Disclosure

The scripts were written and run with the AI assistant Claude (Anthropic) under the direction of T. G. Tenev, and every output was checked against the numbers the paper quotes.

## Licences

The code is licensed under the MIT License, in `LICENSE`.
The outputs and the documents are licensed under the Creative Commons Attribution 4.0 International License, in `LICENSE-CC-BY-4.0`.
