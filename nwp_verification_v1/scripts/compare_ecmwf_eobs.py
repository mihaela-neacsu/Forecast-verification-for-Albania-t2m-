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
# ALBANIA BOUNDARY
# --------------------------------------------------

def get_albania_geometry():

    print("Loading Albania boundary...")

    shp = shpreader.natural_earth(
        resolution="10m",
        category="cultural",
        name="admin_0_countries"
    )

    reader = shpreader.Reader(shp)

    for record in reader.records():

        if record.attributes.get("ADMIN") == "Albania":
            print("Albania boundary found.")
            return record.geometry

    raise RuntimeError("Albania was not found in the geographic dataset.")


# --------------------------------------------------
# GEOGRAPHIC MASK
# --------------------------------------------------

def create_albania_mask(data, geometry):

    print("Creating geographic mask...")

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

    print("Grid points inside Albania:", int(mask.sum()))

    return mask_da


# --------------------------------------------------
# DRAW BOUNDARY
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
# CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
ECMWF_DIR = BASE_DIR / "data" / "ecmwf"
EOBS_DIR = BASE_DIR / "data" / "eobs"
OUTPUT_DIR = BASE_DIR / "output"

# Geographic domain with a small margin for interpolation
LAT_MIN = 39.3
LAT_MAX = 43.0
LON_MIN = 18.8
LON_MAX = 21.4


def parse_valid_date(value):
    """Validate the date provided on the command line (YYYY-MM-DD)."""
    try:
        return datetime.strptime(value, "%Y-%m-%d").date()
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "The date must be valid and use the YYYY-MM-DD format (e.g. 2026-06-01)."
        ) from exc


# --------------------------------------------------
# READ ECMWF
# --------------------------------------------------

def read_ecmwf(valid_date):

    print("Reading ECMWF data...")

    date_compact = valid_date.strftime("%Y%m%d")
    ecmwf_file = ECMWF_DIR / f"ecmwf_2t_valid_{date_compact}_run_00.grib"

    if not ecmwf_file.exists():
        raise FileNotFoundError(f"ECMWF file not found: {ecmwf_file}")

    ds = xr.open_dataset(
        ecmwf_file,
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

def read_eobs(valid_date):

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
        time=valid_date.isoformat(),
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

def calculate_metrics(ecmwf, eobs, valid_date):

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
# SAVE RESULTS
# --------------------------------------------------

def save_results(ecmwf, eobs, metrics, valid_date):

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    date_compact = valid_date.strftime("%Y%m%d")

    # Save metrics as JSON
    json_file = OUTPUT_DIR / f"verification_metrics_{date_compact}.json"

    with open(json_file, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=4, ensure_ascii=False)

    # Save values for each grid point as CSV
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

    print("Results saved:")
    print(json_file)
    print(csv_file)


# --------------------------------------------------
# COMPARISON MAP
# --------------------------------------------------

def create_plot(ecmwf, eobs, albania, valid_date):

    print("Generating map...")

    difference = ecmwf - eobs

    # Use common limits for the first two maps
    temperature_values = np.concatenate([
        np.asarray(ecmwf.values).ravel(),
        np.asarray(eobs.values).ravel()
    ])
    temperature_values = temperature_values[np.isfinite(temperature_values)]

    if len(temperature_values) == 0:
        raise ValueError("No finite temperature values are available.")

    temperature_min = float(np.nanmin(temperature_values))
    temperature_max = float(np.nanmax(temperature_values))

    # Use symmetric limits around zero for the bias map
    difference_values = np.asarray(difference.values).ravel()
    difference_values = difference_values[np.isfinite(difference_values)]

    if len(difference_values) == 0:
        raise ValueError("No finite values are available for the ECMWF - E-OBS difference.")

    difference_limit = float(np.nanmax(np.abs(difference_values)))
    if difference_limit == 0:
        difference_limit = 1.0

    fig, axes = plt.subplots(
        1, 3,
        figsize=(17, 5),
        constrained_layout=True
    )

    # First two maps: same color palette and limits
    for ax, (data, title) in zip(axes[:2], [
        (ecmwf, "ECMWF - approximate daily mean temperature (°C)"),
        (eobs, "E-OBS - daily mean temperature (°C)")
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
        ax.set_xlabel("Longitude")
        ax.set_ylabel("Latitude")

        fig.colorbar(image, ax=ax, shrink=0.8)

    # Third map: blue for negative values, white at zero, red for positive values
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
    difference_axis.set_title("Spatial ECMWF - E-OBS bias (°C)", fontsize=9)
    difference_axis.set_xlabel("Longitude")
    difference_axis.set_ylabel("Latitude")

    fig.colorbar(difference_image, ax=difference_axis, shrink=0.8)

    fig.suptitle(
        f"ECMWF vs E-OBS | {valid_date.isoformat()}",
        fontsize=13
    )

    date_compact = valid_date.strftime("%Y%m%d")
    output_file = OUTPUT_DIR / f"verification_map_{date_compact}.png"

    fig.savefig(output_file, dpi=180)
    plt.close(fig)

    print("Map saved:", output_file)


# --------------------------------------------------
# MAIN PROGRAM
# --------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description="Compare ECMWF and E-OBS temperature for a specified day."
    )
    parser.add_argument(
        "valid_date",
        type=parse_valid_date,
        help="Valid date in YYYY-MM-DD format (e.g. 2026-06-01)."
    )
    valid_date = parser.parse_args().valid_date

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    ecmwf = read_ecmwf(valid_date)
    eobs = read_eobs(valid_date)

    eobs_interp = align_grids(ecmwf, eobs)
    # Find Albania's boundary
    albania = get_albania_geometry()

    # Build a mask on the ECMWF grid
    mask = create_albania_mask(ecmwf, albania)

    # Exclude points outside Albania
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

    print("\nVERIFICATION RESULTS")
    print("------------------")

    for key, value in metrics.items():
        print(f"{key}: {value}")

    print("\nProcessing complete.")


if __name__ == "__main__":
    main()
