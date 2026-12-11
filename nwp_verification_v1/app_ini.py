
from pathlib import Path
import json

import pandas as pd
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt

import cartopy.io.shapereader as shpreader


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "output"

CSV_FILE = OUTPUT_DIR / "verification_grid.csv"
JSON_FILE = OUTPUT_DIR / "verification_metrics.json"
MAP_FILE = OUTPUT_DIR / "verification_map.png"


st.set_page_config(
    page_title="NWP Verification - Albania",
    page_icon="🌦️",
    layout="wide"
)


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

@st.cache_data
def load_data():

    if not CSV_FILE.exists():
        raise FileNotFoundError(f"File not found: {CSV_FILE}")

    if not JSON_FILE.exists():
        raise FileNotFoundError(f"File not found: {JSON_FILE}")

    df = pd.read_csv(CSV_FILE)

    with open(JSON_FILE, "r", encoding="utf-8") as f:
        metrics = json.load(f)

    return df, metrics


# --------------------------------------------------
# ALBANIA BOUNDARY
# --------------------------------------------------

@st.cache_resource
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

    raise RuntimeError("The boundary for Albania was not found.")


# --------------------------------------------------
# MAP
# --------------------------------------------------

def plot_map(df, column, title, cmap, unit, bias=False):

    geometry = get_albania_geometry()

    fig, ax = plt.subplots(figsize=(10, 8))

    values = df[column].to_numpy(dtype=float)

    if bias:
        limit = np.nanmax(np.abs(values))
        if not np.isfinite(limit) or limit == 0:
            limit = 1.0

        scatter = ax.scatter(
            df["longitude"],
            df["latitude"],
            c=values,
            cmap=cmap,
            vmin=-limit,
            vmax=limit,
            s=65,
            marker="s",
            edgecolors="none"
        )

    else:
        scatter = ax.scatter(
            df["longitude"],
            df["latitude"],
            c=values,
            cmap=cmap,
            s=65,
            marker="s",
            edgecolors="none"
        )

    # Albania boundary
    polygons = (
        list(geometry.geoms)
        if geometry.geom_type == "MultiPolygon"
        else [geometry]
    )

    for polygon in polygons:
        x, y = polygon.exterior.xy
        ax.plot(x, y, color="black", linewidth=1.3)

    ax.set_xlim(18.8, 21.4)
    ax.set_ylim(39.3, 43.0)

    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_title(title, fontsize=14, fontweight="bold")

    ax.grid(True, linestyle=":", alpha=0.2)

    colorbar = fig.colorbar(scatter, ax=ax, shrink=0.8)
    colorbar.set_label(unit)

    fig.tight_layout()

    return fig


# --------------------------------------------------
# SCATTER PLOT
# --------------------------------------------------

def plot_scatter(df):

    fig, ax = plt.subplots(figsize=(4, 2))

    x = df["ECMWF_C"].to_numpy(dtype=float)
    y = df["EOBS_C"].to_numpy(dtype=float)

    ax.scatter(
        x,
        y,
        alpha=0.2,
        s=35
    )

    minimum = min(np.min(x), np.min(y))
    maximum = max(np.max(x), np.max(y))

    ax.plot(
        [minimum, maximum],
        [minimum, maximum],
        "k--",
        label="Perfect agreement"
    )

    ax.set_xlabel("ECMWF temperature (°C)")
    ax.set_ylabel("E-OBS temperature (°C)")
    ax.set_title("ECMWF vs E-OBS")

    ax.grid(True, alpha=0.3)
    ax.legend()

    ax.set_aspect("equal", adjustable="datalim")

    fig.tight_layout()

    return fig


# --------------------------------------------------
# MAIN INTERFACE
# --------------------------------------------------

st.title("🌦️ NWP Verification - Albania")

st.markdown(
    "### ECMWF forecast verification against E-OBS"
)

try:
    df, metrics = load_data()

except Exception as error:
    st.error(f"Error reading data: {error}")
    st.stop()


# Exclude points outside Albania; these have NaN values in the CSV.

valid = df.dropna(
    subset=["ECMWF_C", "EOBS_C", "error_C"]
).copy()

if valid.empty:
    st.warning("There are no valid points to display.")
    st.stop()


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

st.sidebar.header("Settings")

st.sidebar.write(
    f"Verification date: {metrics['valid_date']}"
)

map_options = {
    "ECMWF temperature": "ECMWF_C",
    "E-OBS temperature": "EOBS_C",
    "Bias ECMWF - E-OBS": "error_C",
    "Absolute error": "absolute_error"
}

selected_map = st.sidebar.selectbox(
    "Select a field:",
    list(map_options.keys())
)


# --------------------------------------------------
# METRICS
# --------------------------------------------------

st.subheader(
    f"Statistical metrics - {metrics['valid_date']}"
)

c1, c2, c3, c4 = st.columns(4)

c1.metric(
    "BIAS",
    f"{metrics['bias_C']:.3f} °C"
)

c2.metric(
    "MAE",
    f"{metrics['mae_C']:.3f} °C"
)

c3.metric(
    "RMSE",
    f"{metrics['rmse_C']:.3f} °C"
)

c4.metric(
    "CORRELATION",
    f"{metrics['correlation']:.3f}"
)


st.caption(
    f"Valid points in Albania: {len(valid)}"
)


# --------------------------------------------------
# SELECTED MAP
# --------------------------------------------------

st.divider()

st.subheader(selected_map)

column = map_options[selected_map]

if column == "absolute_error":

    valid["absolute_error"] = np.abs(valid["error_C"])

    title = "Absolute error: ECMWF - E-OBS"
    cmap = "magma"
    unit = "°C"
    is_bias = False

elif column == "ECMWF_C":

    title = "ECMWF 2 m temperature"
    cmap = "viridis"
    unit = "°C"
    is_bias = False

elif column == "EOBS_C":

    title = "E-OBS temperature"
    cmap = "viridis"
    unit = "°C"
    is_bias = False

else:

    title = "ECMWF - E-OBS bias"
    cmap = "RdBu_r"
    unit = "°C"
    is_bias = True


fig = plot_map(
    valid,
    column,
    title,
    cmap,
    unit,
    is_bias
)

st.pyplot(fig, width=50)
plt.close(fig)


# --------------------------------------------------
# SCATTER PLOT
# --------------------------------------------------

st.divider()

st.subheader("ECMWF vs E-OBS comparison")

fig_scatter = plot_scatter(valid)

st.pyplot(fig_scatter)
plt.close(fig_scatter)


# --------------------------------------------------
# EXISTING MAP
# --------------------------------------------------

if MAP_FILE.exists():

    with st.expander("Original verification map"):

        st.image(
            str(MAP_FILE),
            caption="verification_map.png",
            width="stretch"
        )


# --------------------------------------------------
# DATA TABLE
# --------------------------------------------------

with st.expander("View numeric values"):

    st.dataframe(
        valid[
            [
                "latitude",
                "longitude",
                "ECMWF_C",
                "EOBS_C",
                "error_C"
            ]
        ],
        width="content"
    )


# --------------------------------------------------
# DOWNLOAD CSV
# --------------------------------------------------

st.download_button(
    label="Download CSV results",
    data=valid.to_csv(index=False).encode("utf-8"),
    file_name=f"verification_{metrics['valid_date']}.csv",
    mime="text/csv"
)


st.markdown("---")

st.caption(
    "NWP Verification | ECMWF vs E-OBS | Albania"
)

