
#!/usr/bin/env python3

import argparse
from datetime import date, datetime, timedelta
from pathlib import Path

from ecmwfapi import ECMWFService


# Project directory: scripts/../data/ecmwf/
PROJECT_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = PROJECT_DIR / "data" / "ecmwf"


def parse_arguments():
    parser = argparse.ArgumentParser(
        description="Download 2 m temperature from the ECMWF MARS archive."
    )

    parser.add_argument(
        "--valid-date",
        required=True,
        help="Forecast valid date in YYYY-MM-DD format"
    )

    parser.add_argument(
        "--run",
        choices=["00", "06", "12", "18"],
        default="00",
        help="Model initialization time in UTC (default: 00)"
    )

    parser.add_argument(
        "--grid",
        default="0.25/0.25",
        help="Grid resolution in degrees (default: 0.25/0.25)"
    )

    return parser.parse_args()


def main():
    args = parse_arguments()

    # Validate the date
    valid_date = date.fromisoformat(args.valid_date)

    # Initialize the forecast on the previous day
    init_date = valid_date - timedelta(days=1)

    init_datetime = datetime(
        init_date.year,
        init_date.month,
        init_date.day,
        int(args.run)
    )

    # UTC hours for which to retrieve the forecast
    valid_hours = [0, 6, 12, 18]

    # Calculate forecast steps
    steps = []

    for hour in valid_hours:
        valid_datetime = datetime(
            valid_date.year,
            valid_date.month,
            valid_date.day,
            hour
        )

        lead_hours = int(
            (valid_datetime - init_datetime).total_seconds() / 3600
        )

        steps.append(str(lead_hours))

    step_string = "/".join(steps)

    # Output directory
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    target = OUTPUT_DIR / (
        f"ecmwf_2t_valid_{valid_date:%Y%m%d}_"
        f"run_{args.run}.grib"
    )

    if target.exists():
        print(f"File already exists: {target}")
        print("Delete or rename it if you want to download a new file.")
        return

    # MARS request
    request = {
        "class": "od",
        "stream": "oper",
        "expver": "1",
        "type": "fc",
        "levtype": "sfc",
        "param": "167.128",
        "date": init_date.strftime("%Y%m%d"),
        "time": args.run,
        "step": step_string,
        # North / West / South / East
        "area": "43.0/18.8/39.3/21.4",
        "grid": args.grid
    }

    print("ECMWF MARS request")
    print("------------------")
    print(f"Initialization date: {init_date}")
    print(f"Run time (UTC):      {args.run}")
    print(f"Valid date:          {valid_date}")
    print("Parameter:           2t (167.128)")
    print(f"Forecast steps:      {step_string}")
    print(f"Grid:                {args.grid}")
    print(f"Output file:         {target}")
    print("------------------")

    # Connect to the MARS service
    server = ECMWFService("mars")

    # Download data
    server.execute(request, str(target))

    if target.exists() and target.stat().st_size > 0:
        print("\nDownload complete.")
        print(f"File: {target}")
        print(f"Size: {target.stat().st_size / 1024**2:.2f} MB")
    else:
        raise RuntimeError("The download did not produce a valid file.")


if __name__ == "__main__":
    main()

