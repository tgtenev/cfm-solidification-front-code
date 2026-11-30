"""Fetch the public data that the scripts read, from their sources at pinned commits, and check their checksums.

The data are not redistributed here, since their releases state no licence. Each file is downloaded once into this
folder, under the name the scripts read, and its SHA-256 is compared with the value in SHA256SUMS.

Usage (from the repository root):  py -3 data/fetch_data.py
"""
import hashlib
import os
import sys
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
PANTHEON = ("https://raw.githubusercontent.com/PantheonPlusSH0ES/DataRelease/"
            "7fc680548d1ea9fe6ee983a89d8b5635bb5784a8/Pantheon%2B_Data/4_DISTANCES_AND_COVAR/")
DESI = "https://raw.githubusercontent.com/CobayaSampler/bao_data/b7b8a36e9bccb063081f811f323cada21ab5fbdd/desi_bao_dr2/"
FILES = {
    "pantheonplus.dat": PANTHEON + "Pantheon%2BSH0ES.dat",
    "pantheonplus_stat_sys.cov": PANTHEON + "Pantheon%2BSH0ES_STAT%2BSYS.cov",
    "desi_dr2_mean.txt": DESI + "desi_gaussian_bao_ALL_GCcomb_mean.txt",
    "desi_dr2_cov.txt": DESI + "desi_gaussian_bao_ALL_GCcomb_cov.txt",
}


def sums():
    out = {}
    with open(os.path.join(HERE, "SHA256SUMS"), encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                h, name = line.split()
                out[name] = h
    return out


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    expected = sums()
    ok = True
    for name, url in FILES.items():
        path = os.path.join(HERE, name)
        if not os.path.exists(path):
            print(f"fetching {name}")
            req = urllib.request.Request(url, headers={"User-Agent": "cfm-solidification-front-code-fetch/1.0"})
            with urllib.request.urlopen(req) as r, open(path, "wb") as fh:
                fh.write(r.read())
        got = sha256(path)
        good = got == expected[name]
        ok &= good
        print(f"{'ok      ' if good else 'MISMATCH'} {name} {got}")
    if not ok:
        sys.exit("a file differs from its recorded checksum; delete it and fetch again")


if __name__ == "__main__":
    main()
