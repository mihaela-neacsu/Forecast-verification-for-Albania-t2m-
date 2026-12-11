
from pathlib import Path
import json

import pandas as pd
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt

import cartopy.io.shapereader as shpreader


# --------------------------------------------------
# CONFIGURARE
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
# CITIRE DATE
# --------------------------------------------------

@st.cache_data
def load_data():

    if not CSV_FILE.exists():
        raise FileNotFoundError(f"Nu exista: {CSV_FILE}")

    if not JSON_FILE.exists():
        raise FileNotFoundError(f"Nu exista: {JSON_FILE}")

    df = pd.read_csv(CSV_FILE)

    with open(JSON_FILE, "r", encoding="utf-8") as f:
        metrics = json.load(f)

    return df, metrics


# --------------------------------------------------
# CONTUR ALBANIA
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

    raise RuntimeError("Conturul Albaniei nu a fost gasit.")


# --------------------------------------------------
# HARTA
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

    # Contur Albania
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

    ax.set_xlabel("Longitudine")
    ax.set_ylabel("Latitudine")
    ax.set_title(title, fontsize=14, fontweight="bold")

    ax.grid(True, linestyle=":", alpha=0.2)

    colorbar = fig.colorbar(scatter, ax=ax, shrink=0.8)
    colorbar.set_label(unit)

    fig.tight_layout()

    return fig


# --------------------------------------------------
# GRAFIC SCATTER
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
        label="Concordanta perfecta"
    )

    ax.set_xlabel("ECMWF temperatura (°C)")
    ax.set_ylabel("E-OBS temperatura (°C)")
    ax.set_title("ECMWF vs E-OBS")

    ax.grid(True, alpha=0.3)
    ax.legend()

    ax.set_aspect("equal", adjustable="datalim")

    fig.tight_layout()

    return fig


# --------------------------------------------------
# INTERFATA PRINCIPALA
# --------------------------------------------------

st.title("🌦️ NWP Verification - Albania")

st.markdown(
    "### Verificarea prognozei ECMWF fata de E-OBS"
)

try:
    df, metrics = load_data()

except Exception as error:
    st.error(f"Eroare la citirea datelor: {error}")
    st.stop()


# Eliminam punctele din afara Albaniei
# Acestea au valori NaN in CSV.

valid = df.dropna(
    subset=["ECMWF_C", "EOBS_C", "error_C"]
).copy()

if valid.empty:
    st.warning("Nu exista puncte valide pentru afisare.")
    st.stop()


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

st.sidebar.header("Configurare")

st.sidebar.write(
    f"Data validarii: {metrics['valid_date']}"
)

map_options = {
    "Temperatura ECMWF": "ECMWF_C",
    "Temperatura E-OBS": "EOBS_C",
    "Bias ECMWF - E-OBS": "error_C",
    "Eroare absoluta": "absolute_error"
}

selected_map = st.sidebar.selectbox(
    "Selecteaza campul:",
    list(map_options.keys())
)


# --------------------------------------------------
# INDICATORI
# --------------------------------------------------

st.subheader(
    f"Indicatori statistici - {metrics['valid_date']}"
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
    "CORELATIE",
    f"{metrics['correlation']:.3f}"
)


st.caption(
    f"Puncte valide in Albania: {len(valid)}"
)


# --------------------------------------------------
# HARTA SELECTATA
# --------------------------------------------------

st.divider()

st.subheader(selected_map)

column = map_options[selected_map]

if column == "absolute_error":

    valid["absolute_error"] = np.abs(valid["error_C"])

    title = "Eroare absoluta ECMWF - E-OBS"
    cmap = "magma"
    unit = "°C"
    is_bias = False

elif column == "ECMWF_C":

    title = "Temperatura ECMWF la 2m"
    cmap = "viridis"
    unit = "°C"
    is_bias = False

elif column == "EOBS_C":

    title = "Temperatura E-OBS"
    cmap = "viridis"
    unit = "°C"
    is_bias = False

else:

    title = "Bias ECMWF - E-OBS"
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

st.subheader("Comparatie ECMWF vs E-OBS")

fig_scatter = plot_scatter(valid)

st.pyplot(fig_scatter)
plt.close(fig_scatter)


# --------------------------------------------------
# HARTA EXISTENTA
# --------------------------------------------------

if MAP_FILE.exists():

    with st.expander("Harta initiala de validare"):

        st.image(
            str(MAP_FILE),
            caption="verification_map.png",
            width="stretch"
        )


# --------------------------------------------------
# TABEL DATE
# --------------------------------------------------

with st.expander("Vezi valorile numerice"):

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
# DESCARCARE CSV
# --------------------------------------------------

st.download_button(
    label="Descarca rezultatele CSV",
    data=valid.to_csv(index=False).encode("utf-8"),
    file_name=f"verification_{metrics['valid_date']}.csv",
    mime="text/csv"
)


st.markdown("---")

st.caption(
    "NWP Verification | ECMWF vs E-OBS | Albania"
)

