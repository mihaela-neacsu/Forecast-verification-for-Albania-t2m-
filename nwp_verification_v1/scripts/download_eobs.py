#!/usr/bin/env python3
"""Download E-OBS daily mean temperature (TG), ensemble mean, 0.1 degree."""
from pathlib import Path
import requests
from tqdm import tqdm

URL = (
    "https://knmi-ecad-assets-prd.s3.amazonaws.com/ensembles/data/"
    "Grid_0.1deg_reg_ensemble/tg_ens_mean_0.1deg_reg_v34.0e.nc"
)
TARGET = Path(__file__).resolve().parents[1] / "data/eobs/tg_ens_mean_0.1deg_reg_v34.0e.nc"

def main():
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    if TARGET.exists() and TARGET.stat().st_size > 10_000_000:
        print(f"Already downloaded: {TARGET}")
        return
    with requests.get(URL, stream=True, timeout=(30, 180)) as response:
        response.raise_for_status()
        total = int(response.headers.get("content-length", 0))
        with TARGET.open("wb") as f, tqdm(total=total or None, unit="B", unit_scale=True) as bar:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
                    bar.update(len(chunk))
    print(f"Saved: {TARGET}")

if __name__ == "__main__":
    main()
