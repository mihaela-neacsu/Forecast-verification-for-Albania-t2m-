#!/usr/bin/env python3

from datetime import datetime
from pathlib import Path
import argparse
import json

import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from scipy.stats import pearsonr

import cartopy.io.shapereader as shpreader
from shapely.geometry import Point

# --------------------------------------------------
# CONTURUL ALBANIEI
# --------------------------------------------------

def get_albania_geometry():

    print("Citire contur Albania...")

    shp = shpreader.natural_earth(
        resolution="10m",
        category="cultural",
        name="admin_0_countries"
    )

    reader = shpreader.Reader(shp)

    for record in reader.records():

        if record.attributes.get("ADMIN") == "Albania":
            print("Contur Albania identificat.")
            return record.geometry

    raise RuntimeError("Nu am identificat Albania in setul geografic.")


# --------------------------------------------------
# MASCA GEOGRAFICA
# --------------------------------------------------

def create_albania_mask(data, geometry):

    print("Construire masca geografica...")

    latitudes = data.latitude.values
    longitudes = data.longitude.values

    mask = np.zeros(
        (len(latitudes), len(longitudes)),
        dtype=bool
    )

    for i, lat in enumerate(latitudes):
        for j, lon in enumerate(longitudes):

            point = Point(float(lon), float(lat))

            mask[i, j] = geometry.covers(point)

    mask_da = xr.DataArray(
        mask,
        coords={
            "latitude": data.latitude,
            "longitude": data.longitude
        },
        dims=("latitude", "longitude")
    )

    print("Puncte in interiorul Albaniei:", int(mask.sum()))

    return mask_da


# --------------------------------------------------
# DESENARE CONTUR
# --------------------------------------------------

def draw_albania_boundary(ax, geometry):

    polygons = (
        list(geometry.geoms)
        if geometry.geom_type == "MultiPolygon"
        else [geometry]
    )

    for polygon in polygons:

        x, y = polygon.exterior.xy

        ax.plot(
            x, y,
            color="black",
            linewidth=1.2,
            zorder=5
        )

# --------------------------------------------------
# CONFIGURARE
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
ECMWF_DIR = BASE_DIR / "data" / "ecmwf"
EOBS_DIR = BASE_DIR / "data" / "eobs"
OUTPUT_DIR = BASE_DIR / "output"

# Domeniul geografic, cu o mica margine pentru interpolare
LAT_MIN = 39.3
LAT_MAX = 43.0
LON_MIN = 18.8
LON_MAX = 21.4


def parse_valid_date(value):
    """Valideaza data primita din linia de comanda (format YYYY-MM-DD)."""
    try:
        return datetime.strptime(value, "%Y-%m-%d").date()
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "Data trebuie sa fie valida si in formatul YYYY-MM-DD (ex. 2026-06-01)."
        ) from exc


# --------------------------------------------------
# CITIRE ECMWF
# --------------------------------------------------

def read_ecmwf(valid_date):

    print("Citire ECMWF...")

    date_compact = valid_date.strftime("%Y%m%d")
    ecmwf_file = ECMWF_DIR / f"ecmwf_2t_valid_{date_compact}_run_00.grib"

    if not ecmwf_file.exists():
        raise FileNotFoundError(f"Nu exista fisierul ECMWF: {ecmwf_file}")

    ds = xr.open_dataset(
        ecmwf_file,
        engine="cfgrib",
        backend_kwargs={"indexpath": ""}
    )

    # Temperatura in Kelvin -> Celsius
    t2m = ds["t2m"] - 273.15

    # Media celor patru ore
    t2m_daily = t2m.mean(dim="step", skipna=True)

    t2m_daily.name = "ECMWF"

    result = t2m_daily.load()

    ds.close()

    print("ECMWF citit.")
    return result


# --------------------------------------------------
# CITIRE E-OBS
# --------------------------------------------------

def read_eobs(valid_date):

    print("Identificare fisier E-OBS...")

    files = list(EOBS_DIR.glob("*.nc"))

    if not files:
        raise FileNotFoundError(
            f"Nu exista fisiere NetCDF in {EOBS_DIR}"
        )

    if len(files) > 1:
        print("Atentie: exista mai multe fisiere NetCDF.")
        print("Folosim:", files[0].name)

    eobs_file = files[0]

    print("Fisier E-OBS:", eobs_file.name)
    print("Extragere data si regiune...")

    ds = xr.open_dataset(eobs_file)

    # Selectam ziua si o zona usor mai larga
    # decat domeniul ECMWF, pentru interpolare
    tg = ds["tg"].sel(
        time=valid_date.isoformat(),
        latitude=slice(LAT_MIN, LAT_MAX),
        longitude=slice(LON_MIN, LON_MAX)
    )

    # Incarcam doar subsetul selectat
    result = tg.load()

    ds.close()

    result.name = "EOBS"

    print("E-OBS citit.")
    return result


# --------------------------------------------------
# INTERPOLARE PE GRILA ECMWF
# --------------------------------------------------

def align_grids(ecmwf, eobs):

    print("Interpolare E-OBS pe grila ECMWF...")

    eobs_interp = eobs.interp(
        latitude=ecmwf.latitude,
        longitude=ecmwf.longitude,
        method="linear"
    )

    return eobs_interp


# --------------------------------------------------
# CALCUL INDICATORI
# --------------------------------------------------

def calculate_metrics(ecmwf, eobs, valid_date):

    print("Calcul indicatori statistici...")

    model = np.asarray(ecmwf.values).ravel()
    obs = np.asarray(eobs.values).ravel()

    valid = np.isfinite(model) & np.isfinite(obs)

    model = model[valid]
    obs = obs[valid]

    if len(model) < 2:
        raise ValueError(
            "Nu exista suficiente perechi valide pentru verificare."
        )

    errors = model - obs

    bias = float(np.mean(errors))
    mae = float(np.mean(np.abs(errors)))
    rmse = float(np.sqrt(np.mean(errors ** 2)))

    correlation = float(pearsonr(model, obs).statistic)

    metrics = {
        "valid_date": valid_date.isoformat(),
        "variable": "2m_temperature",
        "n_points": int(len(model)),
        "bias_C": bias,
        "mae_C": mae,
        "rmse_C": rmse,
        "correlation": correlation
    }

    return metrics, valid


# --------------------------------------------------
# SALVARE REZULTATE
# --------------------------------------------------

def save_results(ecmwf, eobs, metrics, valid_date):

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    date_compact = valid_date.strftime("%Y%m%d")

    # JSON cu indicatorii
    json_file = OUTPUT_DIR / f"verification_metrics_{date_compact}.json"

    with open(json_file, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=4, ensure_ascii=False)

    # CSV cu valorile din fiecare punct al grilei
    df = pd.DataFrame({
        "valid_date": valid_date.isoformat(),
        "latitude": ecmwf.latitude.values.repeat(
            len(ecmwf.longitude)
        ),
        "longitude": np.tile(
            ecmwf.longitude.values,
            len(ecmwf.latitude)
        ),
        "ECMWF_C": ecmwf.values.ravel(),
        "EOBS_C": eobs.values.ravel()
    })

    df["error_C"] = df["ECMWF_C"] - df["EOBS_C"]

    csv_file = OUTPUT_DIR / f"verification_grid_{date_compact}.csv"
    df.to_csv(csv_file, index=False)

    print("Rezultate salvate:")
    print(json_file)
    print(csv_file)


# --------------------------------------------------
# HARTA COMPARATIVA
# --------------------------------------------------

def create_plot(ecmwf, eobs, albania, valid_date):

    print("Generare harta...")

    difference = ecmwf - eobs

    # Limitele comune pentru primele doua harti
    temperature_values = np.concatenate([
        np.asarray(ecmwf.values).ravel(),
        np.asarray(eobs.values).ravel()
    ])
    temperature_values = temperature_values[np.isfinite(temperature_values)]

    if len(temperature_values) == 0:
        raise ValueError("Nu exista valori finite pentru temperaturi.")

    temperature_min = float(np.nanmin(temperature_values))
    temperature_max = float(np.nanmax(temperature_values))

    # Limite simetrice pentru biasul de-a lungul valorii zero
    difference_values = np.asarray(difference.values).ravel()
    difference_values = difference_values[np.isfinite(difference_values)]

    if len(difference_values) == 0:
        raise ValueError("Nu exista valori finite pentru diferenta ECMWF - E-OBS.")

    difference_limit = float(np.nanmax(np.abs(difference_values)))
    if difference_limit == 0:
        difference_limit = 1.0

    fig, axes = plt.subplots(
        1, 3,
        figsize=(17, 5),
        constrained_layout=True
    )

    # Primele doua harti: aceeasi palette, aceleasi limite
    for ax, (data, title) in zip(axes[:2], [
        (ecmwf, "ECMWF - temperatura medie aproximata (°C)"),
        (eobs, "E-OBS - temperatura medie zilnica (°C)")
    ]):
        image = ax.pcolormesh(
            data.longitude,
            data.latitude,
            data.values,
            shading="auto",
            cmap="turbo",
            vmin=temperature_min,
            vmax=temperature_max
        )

        draw_albania_boundary(ax, albania)
        ax.set_xlim(18.8, 21.4)
        ax.set_ylim(39.3, 43.0)
        ax.set_aspect("equal")
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("Longitudine")
        ax.set_ylabel("Latitudine")

        fig.colorbar(image, ax=ax, shrink=0.8)

    # A treia harta: albastru-negativ, alb-la-zero, rosu-pozitiv
    difference_axis = axes[2]
    difference_image = difference_axis.pcolormesh(
        difference.longitude,
        difference.latitude,
        difference.values,
        shading="auto",
        cmap="RdBu_r",
        norm=TwoSlopeNorm(
            vmin=-difference_limit,
            vcenter=0.0,
            vmax=difference_limit
        )
    )

    draw_albania_boundary(difference_axis, albania)
    difference_axis.set_xlim(18.8, 21.4)
    difference_axis.set_ylim(39.3, 43.0)
    difference_axis.set_aspect("equal")
    difference_axis.set_title("Bias spatial ECMWF - E-OBS (°C)", fontsize=9)
    difference_axis.set_xlabel("Longitudine")
    difference_axis.set_ylabel("Latitudine")

    fig.colorbar(difference_image, ax=difference_axis, shrink=0.8)

    fig.suptitle(
        f"ECMWF vs E-OBS | {valid_date.isoformat()}",
        fontsize=13
    )

    date_compact = valid_date.strftime("%Y%m%d")
    output_file = OUTPUT_DIR / f"verification_map_{date_compact}.png"

    fig.savefig(output_file, dpi=180)
    plt.close(fig)

    print("Harta salvata:", output_file)


# --------------------------------------------------
# PROGRAM PRINCIPAL
# --------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description="Compara temperatura ECMWF si E-OBS pentru o zi specificata."
    )
    parser.add_argument(
        "valid_date",
        type=parse_valid_date,
        help="Data de validitate in format YYYY-MM-DD (ex. 2026-06-01)."
    )
    valid_date = parser.parse_args().valid_date

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    ecmwf = read_ecmwf(valid_date)
    eobs = read_eobs(valid_date)

    eobs_interp = align_grids(ecmwf, eobs)
    # Identificam granita Albaniei
    albania = get_albania_geometry()

    # Construim masca pe grila ECMWF
    mask = create_albania_mask(ecmwf, albania)

    # Eliminam punctele din afara Albaniei
    ecmwf = ecmwf.where(mask)
    eobs_interp = eobs_interp.where(mask)

    metrics, _ = calculate_metrics(
        ecmwf,
        eobs_interp,
        valid_date
    )

    save_results(
        ecmwf,
        eobs_interp,
        metrics,
        valid_date
    )

    create_plot(ecmwf, eobs_interp, albania, valid_date)

    print("\nREZULTATE VALIDARE")
    print("------------------")

    for key, value in metrics.items():
        print(f"{key}: {value}")

    print("\nProcesare finalizata.")


if __name__ == "__main__":
    main()
