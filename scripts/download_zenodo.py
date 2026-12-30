#!/usr/bin/env python3
"""Download the open Fukushima multi-compartment forest database from Zenodo (DOI: 10.5281/zenodo.4268843)."""

from __future__ import annotations

import argparse
import urllib.request
from pathlib import Path

ZENODO_FILES = {
    "CsDB-ver1.1.xlsx": "https://zenodo.org/api/records/4268843/files/CsDB-ver1.1.xlsx/content",
    "CsDB-fields-description-ver1.1.xlsx": "https://zenodo.org/api/records/4268843/files/CsDB-fields-description-ver1.1.xlsx/content",
    "References-ver1.1.xlsx": "https://zenodo.org/api/records/4268843/files/References-ver1.1.xlsx/content",
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Download Hashimoto et al. (2020) Zenodo forest Cs-137 database.")
    parser.add_argument("--out-dir", type=str, default="data_raw")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for fname, url in ZENODO_FILES.items():
        dest = out_dir / fname
        if dest.exists() and dest.stat().st_size > 0:
            print(f"[skip] {dest} already exists ({dest.stat().st_size / 1e6:.2f} MB)")
            continue
        print(f"[download] {url} -> {dest}")
        urllib.request.urlretrieve(url, dest)
        print(f"[done] {dest} ({dest.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
