
#!/usr/bin/env python3

from pathlib import Path
import json

import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt
from scipy.stats import pearsonr

import cartopy.io.shapereader as shpreader
from shapely.geometry import Point


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

ECMWF_FILE = (
    BASE_DIR / "data" / "ecmwf" /
    "ecmwf_2t_valid_20260617_run_00.grib"
)

EOBS_DIR = BASE_DIR / "data" / "eobs"
OUTPUT_DIR = BASE_DIR / "output"

VALID_DATE = "2026-06-17"

# Geographic domain with a small margin for interpolation
LAT_MIN = 39.3
LAT_MAX = 43.0
LON_MIN = 18.8
LON_MAX = 21.4


def get_albania_geometry():
    shp = shpreader.natural_earth(
        resolution="10m",
        category="cultural",
        name="admin_0_countries"
    )
    reader = shpreader.Reader(shp)

    for record in reader.records():
        if record.attributes.get("ADMIN") == "Albania":
            return record.geometry

    raise RuntimeError("Albania was not found in the geographic dataset.")


def create_albania_mask(data, geometry):
    latitudes = data.latitude.values
    longitudes = data.longitude.values
    mask = np.zeros((len(latitudes), len(longitudes)), dtype=bool)

    for i, lat in enumerate(latitudes):
        for j, lon in enumerate(longitudes):
            mask[i, j] = geometry.covers(Point(float(lon), float(lat)))

    return xr.DataArray(
        mask,
        coords={"latitude": data.latitude, "longitude": data.longitude},
        dims=("latitude", "longitude")
    )


# --------------------------------------------------
# READ ECMWF
# --------------------------------------------------

def read_ecmwf():

    print("Reading ECMWF data...")

    ds = xr.open_dataset(
        ECMWF_FILE,
        engine="cfgrib",
        backend_kwargs={"indexpath": ""}
    )

    # Convert temperature from Kelvin to Celsius
    t2m = ds["t2m"] - 273.15

    # Average the four time steps
    t2m_daily = t2m.mean(dim="step", skipna=True)

    t2m_daily.name = "ECMWF"

    result = t2m_daily.load()

    ds.close()

    print("ECMWF data loaded.")
    return result


# --------------------------------------------------
# READ E-OBS
# --------------------------------------------------

def read_eobs():

    print("Locating E-OBS file...")

    files = list(EOBS_DIR.glob("*.nc"))

    if not files:
        raise FileNotFoundError(
            f"No NetCDF files found in {EOBS_DIR}"
        )

    if len(files) > 1:
        print("Warning: multiple NetCDF files found.")
        print("Using:", files[0].name)

    eobs_file = files[0]

    print("E-OBS file:", eobs_file.name)
    print("Extracting date and region...")

    ds = xr.open_dataset(eobs_file)

    # Select the day and a region slightly larger than the ECMWF domain
    # to support interpolation.
    tg = ds["tg"].sel(
        time=VALID_DATE,
        latitude=slice(LAT_MIN, LAT_MAX),
        longitude=slice(LON_MIN, LON_MAX)
    )

    # Load only the selected subset
    result = tg.load()

    ds.close()

    result.name = "EOBS"

    print("E-OBS data loaded.")
    return result


# --------------------------------------------------
# INTERPOLATE TO THE ECMWF GRID
# --------------------------------------------------

def align_grids(ecmwf, eobs):

    print("Interpolating E-OBS onto the ECMWF grid...")

    eobs_interp = eobs.interp(
        latitude=ecmwf.latitude,
        longitude=ecmwf.longitude,
        method="linear"
    )

    return eobs_interp


# --------------------------------------------------
# CALCULATE METRICS
# --------------------------------------------------

def calculate_metrics(ecmwf, eobs):

    print("Calculating verification metrics...")

    model = np.asarray(ecmwf.values).ravel()
    obs = np.asarray(eobs.values).ravel()

    valid = np.isfinite(model) & np.isfinite(obs)

    model = model[valid]
    obs = obs[valid]

    if len(model) < 2:
        raise ValueError(
            "There are not enough valid pairs for verification."
        )

    errors = model - obs

    bias = float(np.mean(errors))
    mae = float(np.mean(np.abs(errors)))
    rmse = float(np.sqrt(np.mean(errors ** 2)))

    correlation = float(pearsonr(model, obs).statistic)

    metrics = {
        "valid_date": VALID_DATE,
        "variable": "2m_temperature",
        "n_points": int(len(model)),
        "bias_C": bias,
        "mae_C": mae,
        "rmse_C": rmse,
        "correlation": correlation
    }

    return metrics, valid


# --------------------------------------------------
# SAVE RESULTS
# --------------------------------------------------

def save_results(ecmwf, eobs, metrics):

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Save metrics as JSON
    json_file = OUTPUT_DIR / "verification_metrics.json"

    with open(json_file, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=4, ensure_ascii=False)

    # Save values for each grid point as CSV
    df = pd.DataFrame({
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

    csv_file = OUTPUT_DIR / "verification_grid.csv"
    df.to_csv(csv_file, index=False)

    print("Results saved:")
    print(json_file)
    print(csv_file)


# --------------------------------------------------
# COMPARISON MAP
# --------------------------------------------------

def create_plot(ecmwf, eobs):

    print("Generating map...")

    difference = ecmwf - eobs

    fig, axes = plt.subplots(
        1, 3,
        figsize=(17, 5),
        constrained_layout=True
    )

    plots = [
        (ecmwf, "ECMWF - approximate daily mean temperature (°C)"),
        (eobs, "E-OBS - daily mean temperature (°C)"),
        (difference, "Spatial ECMWF - E-OBS bias (°C)")
    ]

    for ax, (data, title) in zip(axes, plots):

        image = ax.pcolormesh(
            data.longitude,
            data.latitude,
            data.values,
            shading="auto"
        )

        ax.set_title(title, fontsize=9)
        ax.set_xlabel("Longitude")
        ax.set_ylabel("Latitude")

        fig.colorbar(image, ax=ax, shrink=0.8)

    fig.suptitle(
        f"ECMWF vs E-OBS | {VALID_DATE}",
        fontsize=13
    )

    output_file = OUTPUT_DIR / "verification_map.png"

    fig.savefig(output_file, dpi=180)
    plt.close(fig)

    print("Map saved:", output_file)


# --------------------------------------------------
# MAIN PROGRAM
# --------------------------------------------------

def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    ecmwf = read_ecmwf()
    eobs = read_eobs()

    eobs_interp = align_grids(ecmwf, eobs)
    albania = get_albania_geometry()
    mask = create_albania_mask(ecmwf, albania)
    ecmwf = ecmwf.where(mask)
    eobs_interp = eobs_interp.where(mask)

    metrics, _ = calculate_metrics(
        ecmwf,
        eobs_interp
    )

    save_results(
        ecmwf,
        eobs_interp,
        metrics
    )

    create_plot(
        ecmwf,
        eobs_interp
    )

    print("\nVERIFICATION RESULTS")
    print("------------------")

    for key, value in metrics.items():
        print(f"{key}: {value}")

    print("\nProcessing complete.")


if __name__ == "__main__":
    main()

