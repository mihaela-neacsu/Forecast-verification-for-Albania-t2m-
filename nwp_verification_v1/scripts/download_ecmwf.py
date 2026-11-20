#!/usr/bin/env python3
"""Download ECMWF IFS 2m temperature snapshots for one valid day."""
from pathlib import Path
from datetime import datetime, timedelta
import argparse
from ecmwf.opendata import Client

ROOT = Path(__file__).resolve().parents[1]
OUTDIR = ROOT / "data/ecmwf"

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--valid-date", required=True, help="YYYY-MM-DD, the E-OBS day to verify")
    parser.add_argument("--run", default="00", choices=["00", "06", "12", "18"])
    parser.add_argument("--resolution", default="0p25", choices=["0p25", "0p1"])
    args = parser.parse_args()

    valid_date = datetime.strptime(args.valid_date, "%Y-%m-%d").date()
    init_date = valid_date - timedelta(days=1)
    steps = [24, 30, 36, 42]
    target = OUTDIR / (
        f"ecmwf_ifs_{init_date:%Y%m%d}_{args.run}_valid_{valid_date:%Y%m%d}.grib2"
    )
    OUTDIR.mkdir(parents=True, exist_ok=True)

    print(f"Forecast initialization: {init_date} {args.run} UTC")
    print(f"Valid-day snapshots (approx.): {steps} h")
    print(f"Target: {target}")
    print("Note: ECMWF Open Data is a short rolling archive, not a historical archive.")

    client = Client(source="ecmwf", model="ifs", resol=args.resolution)
    client.retrieve(
        date=init_date.strftime("%Y%m%d"),
        time=int(args.run),
        stream="oper",
        type="fc",
        levtype="sfc",
        param="2t",
        step=steps,
        target=str(target),
    )
    print(f"Downloaded: {target}")

if __name__ == "__main__":
    main()
