#!/usr/bin/env python3
"""Grid-to-grid comparison of ECMWF IFS 2t and E-OBS TG over Romania."""
from pathlib import Path
import argparse
import json
import warnings

import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt
from scipy.stats import pearsonr

ROOT = Path(__file__).resolve().parents[1]
OUTDIR = ROOT / "output"

# Approximate Romania bounding box. It is NOT an administrative boundary mask.
WEST, EAST, SOUTH, NORTH = 20.0, 30.5, 43.5, 48.5

def standardize_latlon(ds):
    rename = {}
    for old, new in [
        ("latitude", "lat"), ("longitude", "lon"),
        ("Latitude", "lat"), ("Longitude", "lon"),
    ]:
        if old in ds.coords and new not in ds.coords:
            rename[old] = new
    if rename:
        ds = ds.rename(rename)
    if "lat" not in ds.coords or "lon" not in ds.coords:
        raise ValueError(f"Could not identify lat/lon coordinates. Found: {list(ds.coords)}")
    # Normalize longitudes to -180..180 and sort.
    lon = ((ds["lon"] + 180) % 360) - 180
    ds = ds.assign_coords(lon=lon).sortby("lon").sortby("lat")
    return ds

def find_eobs_variable(ds):
    for name in ("tg", "TG", "temperature", "mean_temperature"):
        if name in ds.data_vars:
            return name
    raise ValueError(f"Could not find E-OBS TG variable. Variables: {list(ds.data_vars)}")

def find_ecmwf_variable(ds):
    for name in ("t2m", "2t", "unknown"):
        if name in ds.data_vars:
            return name
    if len(ds.data_vars) == 1:
        return list(ds.data_vars)[0]
    raise ValueError(f"Could not identify ECMWF 2t variable. Variables: {list(ds.data_vars)}")

def subset_bbox(da):
    return da.sel(lon=slice(WEST, EAST), lat=slice(SOUTH, NORTH))

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", required=True, help="E-OBS valid date YYYY-MM-DD")
    parser.add_argument("--ecmwf", required=True, help="Path to ECMWF GRIB2 file")
    parser.add_argument("--eobs", required=True, help="Path to E-OBS NetCDF file")
    args = parser.parse_args()

    valid_date = np.datetime64(args.date)
    ecmwf_path, eobs_path = Path(args.ecmwf), Path(args.eobs)
    if not ecmwf_path.exists():
        raise FileNotFoundError(ecmwf_path)
    if not eobs_path.exists():
        raise FileNotFoundError(eobs_path)

    OUTDIR.mkdir(parents=True, exist_ok=True)

    # Read E-OBS. The TG ensemble-mean field is in degrees Celsius.
    with xr.open_dataset(eobs_path) as eds:
        eds = standardize_latlon(eds)
        evar = find_eobs_variable(eds)
        obs = eds[evar]
        if "time" not in obs.dims:
            raise ValueError("E-OBS variable has no time dimension.")
        available_dates = pd.to_datetime(obs["time"].values).normalize()
        wanted = pd.Timestamp(args.date)
        matches = np.where(available_dates == wanted)[0]
        if len(matches) == 0:
            raise ValueError(
                f"E-OBS does not contain {args.date}. "
                f"Available range: {available_dates.min().date()} to {available_dates.max().date()}."
            )
        obs_day = obs.isel(time=int(matches[0])).load()
        obs_units = str(obs.attrs.get("units", ""))
    obs_day = subset_bbox(obs_day)

    # Read ECMWF GRIB. cfgrib requires ecCodes installed on the system.
    with xr.open_dataset(
        ecmwf_path,
        engine="cfgrib",
        backend_kwargs={"indexpath": ""},
    ) as fds:
        fds = standardize_latlon(fds)
        fvar = find_ecmwf_variable(fds)
        fc = fds[fvar].load()
        if "step" not in fc.dims:
            raise ValueError(
                "ECMWF GRIB must contain multiple forecast steps (expected 24,30,36,42 h)."
            )
        # Mean of 00, 06, 12 and 18 UTC snapshots for the valid day.
        fc_day = fc.mean(dim="step", skipna=True)
        fc_units = str(fc.attrs.get("units", ""))

    fc_day = subset_bbox(fc_day)

    # Convert Kelvin to Celsius if the GRIB field is in K.
    if fc_units.lower() in ("k", "kelvin") or "kelvin" in fc_units.lower():
        fc_day = fc_day - 273.15
    elif fc_units and fc_units.lower() not in ("c", "degc", "degree_celsius", "degrees_celsius"):
        warnings.warn(f"Unrecognized ECMWF units '{fc_units}'. Check before interpreting results.")

    # Interpolate the forecast to E-OBS grid for paired gridpoint verification.
    fc_on_obs = fc_day.interp(
        lat=obs_day["lat"],
        lon=obs_day["lon"],
        method="linear",
    )

    fc_values = np.asarray(fc_on_obs.values, dtype=float)
    obs_values = np.asarray(obs_day.values, dtype=float)
    valid = np.isfinite(fc_values) & np.isfinite(obs_values)
    if valid.sum() < 10:
        raise ValueError(f"Too few paired valid grid cells: {valid.sum()}")

    error = fc_values - obs_values
    bias = float(np.mean(error[valid]))
    mae = float(np.mean(np.abs(error[valid])))
    rmse = float(np.sqrt(np.mean(error[valid] ** 2)))
    corr = float(pearsonr(fc_values[valid], obs_values[valid]).statistic)

    # Create aligned xarray fields for plotting and export.
    coords = {"lat": obs_day["lat"], "lon": obs_day["lon"]}
    forecast_da = xr.DataArray(fc_values, coords=coords, dims=("lat", "lon"), name="ecmwf_t2m_c")
    obs_da = xr.DataArray(obs_values, coords=coords, dims=("lat", "lon"), name="eobs_tg_c")
    bias_da = forecast_da - obs_da
    mae_field = abs(bias_da)

    # Save paired gridpoint data.
    table = pd.DataFrame({
        "latitude": np.repeat(obs_day["lat"].values, len(obs_day["lon"])),
        "longitude": np.tile(obs_day["lon"].values, len(obs_day["lat"])),
        "ecmwf_t2m_c": fc_values.ravel(),
        "eobs_tg_c": obs_values.ravel(),
        "bias_c": (fc_values - obs_values).ravel(),
    })
    table = table.loc[np.isfinite(table["ecmwf_t2m_c"]) & np.isfinite(table["eobs_tg_c"])]
    csv_path = OUTDIR / f"paired_gridpoints_{args.date}.csv"
    table.to_csv(csv_path, index=False)

    metrics = {
        "valid_date": args.date,
        "domain_bbox": {"west": WEST, "east": EAST, "south": SOUTH, "north": NORTH},
        "number_of_valid_gridpoints": int(valid.sum()),
        "bias_c": bias,
        "mae_c": mae,
        "rmse_c": rmse,
        "pearson_correlation": corr,
        "ecmwf_source_units": fc_units,
        "eobs_source_units": obs_units,
        "method": "ECMWF mean of 00/06/12/18 UTC snapshots; linear interpolation to E-OBS grid",
        "caveat": "E-OBS daily accumulation window may not exactly match UTC day; bounding box is not an exact Romania polygon.",
    }
    json_path = OUTDIR / f"metrics_{args.date}.json"
    json_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    # Three-panel map and scatter plot.
    fig, axes = plt.subplots(2, 2, figsize=(13, 10), constrained_layout=True)
    panels = [
        (obs_da, "E-OBS daily mean temperature (°C)", "coolwarm"),
        (forecast_da, "ECMWF daily-mean approximation (°C)", "coolwarm"),
        (bias_da, "Bias: ECMWF − E-OBS (°C)", "RdBu_r"),
    ]
    for ax, (field, title, cmap) in zip(axes.flat[:3], panels):
        im = ax.pcolormesh(field["lon"], field["lat"], field, shading="auto", cmap=cmap)
        ax.set_title(title)
        ax.set_xlabel("Longitude")
        ax.set_ylabel("Latitude")
        ax.set_xlim(WEST, EAST)
        ax.set_ylim(SOUTH, NORTH)
        fig.colorbar(im, ax=ax, shrink=0.85)

    ax = axes.flat[3]
    ax.scatter(obs_values[valid], fc_values[valid], s=9, alpha=0.55)
    lo = float(min(obs_values[valid].min(), fc_values[valid].min()))
    hi = float(max(obs_values[valid].max(), fc_values[valid].max()))
    ax.plot([lo, hi], [lo, hi], "k--", linewidth=1)
    ax.set_xlabel("E-OBS TG (°C)")
    ax.set_ylabel("ECMWF (°C)")
    ax.set_title(f"Gridpoint comparison\nBias={bias:.2f}°C | MAE={mae:.2f}°C | RMSE={rmse:.2f}°C | r={corr:.2f}")
    ax.grid(True, alpha=0.3)

    fig.suptitle(f"ECMWF vs E-OBS — Romania bounding box — {args.date}", fontsize=14)
    png_path = OUTDIR / f"verification_{args.date}.png"
    fig.savefig(png_path, dpi=160)
    plt.close(fig)

    print("\nVerification completed")
    print(f"Valid grid points: {valid.sum()}")
    print(f"Bias:        {bias:.3f} °C")
    print(f"MAE:         {mae:.3f} °C")
    print(f"RMSE:        {rmse:.3f} °C")
    print(f"Correlation: {corr:.3f}")
    print(f"CSV:  {csv_path}")
    print(f"JSON: {json_path}")
    print(f"PNG:  {png_path}")

if __name__ == "__main__":
    main()
