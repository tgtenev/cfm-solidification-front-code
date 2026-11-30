# Data

The scripts read four files from this folder. They are not redistributed in this repository, since their releases state no licence. `fetch_data.py` downloads each one from its source at a pinned commit, under the name the scripts read, and checks its SHA-256 against `SHA256SUMS`.

| File | Source | Content |
|---|---|---|
| `pantheonplus.dat` | `PantheonPlusSH0ES/DataRelease` on GitHub, commit `7fc6805`, `Pantheon+_Data/4_DISTANCES_AND_COVAR/Pantheon+SH0ES.dat` | The Pantheon+ light curves, 1,701 rows (Scolnic et al. 2022; Brout et al. 2022) |
| `pantheonplus_stat_sys.cov` | the same folder, `Pantheon+SH0ES_STAT+SYS.cov` | Their statistical and systematic covariance, 1,701 x 1,701 |
| `desi_dr2_mean.txt` | `CobayaSampler/bao_data` on GitHub, commit `b7b8a36`, `desi_bao_dr2/desi_gaussian_bao_ALL_GCcomb_mean.txt` | The 13 DESI DR2 BAO distances (DESI Collaboration, Abdul Karim et al. 2025) |
| `desi_dr2_cov.txt` | the same folder, `desi_gaussian_bao_ALL_GCcomb_cov.txt` | Their 13 x 13 covariance |

The checksums are those of the files as the sources serve them. The paper's numbers were computed from the same files, fetched in 2026 (DESI DR2 by July 19, Pantheon+ on August 14), whose content matches these commits byte for byte.
