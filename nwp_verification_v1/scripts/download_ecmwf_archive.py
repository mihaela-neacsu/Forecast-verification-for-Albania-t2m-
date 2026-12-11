
#!/usr/bin/env python3

import argparse
from datetime import date, datetime, timedelta
from pathlib import Path

from ecmwfapi import ECMWFService


# Directorul proiectului: scripts/../data/ecmwf/
PROJECT_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = PROJECT_DIR / "data" / "ecmwf"


def parse_arguments():
    parser = argparse.ArgumentParser(
        description="Descarca temperatura la 2m din arhiva ECMWF MARS."
    )

    parser.add_argument(
        "--valid-date",
        required=True,
        help="Data valida a prognozei, format YYYY-MM-DD"
    )

    parser.add_argument(
        "--run",
        choices=["00", "06", "12", "18"],
        default="00",
        help="Ora initializarii modelului UTC (implicit: 00)"
    )

    parser.add_argument(
        "--grid",
        default="0.25/0.25",
        help="Rezolutia grilei, implicit 0.25/0.25 grade"
    )

    return parser.parse_args()


def main():
    args = parse_arguments()

    # Validarea datei
    valid_date = date.fromisoformat(args.valid_date)

    # Initializarea este in ziua precedenta
    init_date = valid_date - timedelta(days=1)

    init_datetime = datetime(
        init_date.year,
        init_date.month,
        init_date.day,
        int(args.run)
    )

    # Orele UTC pentru care dorim prognoza
    valid_hours = [0, 6, 12, 18]

    # Calculul pasilor de prognoza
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

    # Directorul de iesire
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    target = OUTPUT_DIR / (
        f"ecmwf_2t_valid_{valid_date:%Y%m%d}_"
        f"run_{args.run}.grib"
    )

    if target.exists():
        print(f"Fisierul exista deja: {target}")
        print("Sterge-l sau redenumeste-l daca doresti o noua descarcare.")
        return

    # Cererea MARS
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
        # Nord / Vest / Sud / Est
        "area": "43.0/18.8/39.3/21.4",
        "grid": args.grid
    }

    print("Cerere ECMWF MARS")
    print("------------------")
    print(f"Data initializarii: {init_date}")
    print(f"Rulare UTC:         {args.run}")
    print(f"Data valida:        {valid_date}")
    print(f"Parametru:          2t (167.128)")
    print(f"Pasii prognozei:    {step_string}")
    print(f"Grila:              {args.grid}")
    print(f"Fisier destinatie:  {target}")
    print("------------------")

    # Conectare la serviciul MARS
    server = ECMWFService("mars")

    # Descarcare
    server.execute(request, str(target))

    if target.exists() and target.stat().st_size > 0:
        print("\nDescarcare finalizata.")
        print(f"Fisier: {target}")
        print(f"Dimensiune: {target.stat().st_size / 1024**2:.2f} MB")
    else:
        raise RuntimeError("Descarcarea nu a generat un fisier valid.")


if __name__ == "__main__":
    main()

