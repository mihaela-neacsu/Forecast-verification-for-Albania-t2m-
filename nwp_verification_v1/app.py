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
# DEFINITII SCORURI - ENGLEZA
# --------------------------------------------------

SCORE_DEFINITIONS = {
    "BIAS": {
        "name": "Mean Bias Error ",
        "definition": (
            "Mean Bias Error measures the average difference "
            "between forecast values and reference observations. "
            "It indicates systematic model overestimation or "
            "underestimation."
        ),
        "formula": r"BIAS = \\frac{1}{N}\\sum_{i=1}^{N}(F_i-O_i)",
        "interpretation": (
            "A positive value indicates forecast overestimation. "
            "A negative value indicates forecast underestimation. "
            "A value close to zero indicates low systematic bias."
        ),
        "unit": "°C"
    },

    "MAE": {
        "name": "Mean Absolute Error (MAE)",
        "definition": (
            "Mean Absolute Error measures the average magnitude "
            "of forecast errors, without considering their direction."
        ),
        "formula": r"MAE = \\frac{1}{N}\\sum_{i=1}^{N}|F_i-O_i|",
        "interpretation": (
            "Lower values indicate better forecast accuracy. "
            "A value of zero represents a perfect forecast."
        ),
        "unit": "°C"
    },

    "RMSE": {
        "name": "Root Mean Square Error (RMSE)",
        "definition": (
            "Root Mean Square Error measures the square root "
            "of the average squared differences between forecast "
            "values and observations. It gives greater weight "
            "to large errors."
        ),
        "formula": r"RMSE = \\sqrt{\\frac{1}{N}\\sum_{i=1}^{N}(F_i-O_i)^2}",
        "interpretation": (
            "Lower values indicate better forecast performance. "
            "RMSE is particularly sensitive to large forecast errors."
        ),
        "unit": "°C"
    },

    "CORRELATION": {
        "name": "Pearson Correlation Coefficient",
        "definition": (
            "The Pearson Correlation Coefficient measures the "
            "strength and direction of the linear relationship "
            "between forecast values and observations."
        ),
        "formula": r"r = \\frac{\\sum(F_i-\\bar F)(O_i-\\bar O)}"
                   r"{\\sqrt{\\sum(F_i-\\bar F)^2\\sum(O_i-\\bar O)^2}}",
        "interpretation": (
            "Values range from -1 to +1. A value close to +1 "
            "indicates a strong positive linear relationship, "
            "a value close to 0 indicates a weak linear relationship, "
            "and a value close to -1 indicates a strong negative "
            "linear relationship."
        ),
        "unit": "dimensionless"
    }
}

# --------------------------------------------------
# CITIRE DATE
# --------------------------------------------------

@st.cache_data

def load_data():
    """Incarca toate seturile complete de date din output, pentru fiecare data."""
    results = []

    for json_file in sorted(OUTPUT_DIR.glob("verification_metrics_*.json")):
        with open(json_file, "r", encoding="utf-8") as f:
            metrics = json.load(f)

        # Numele fisierelor datate foloseste YYYYMMDD; valid_date din JSON
        # este utilizata pentru afisare si pentru compatibilitate.
        date = metrics.get("valid_date")
        if not date:
            continue

        date_key = pd.to_datetime(date).strftime("%Y%m%d")
        csv_file = OUTPUT_DIR / f"verification_grid_{date_key}.csv"
        map_file = OUTPUT_DIR / f"verification_map_{date_key}.png"

        if csv_file.exists():
            results.append({
                "date": date,
                "metrics": metrics,
                "csv": csv_file,
                "map": map_file if map_file.exists() else None
            })

    # Compatibilitate cu setul curent de fisiere, fara data in nume.
    if JSON_FILE.exists() and CSV_FILE.exists():
        with open(JSON_FILE, "r", encoding="utf-8") as f:
            metrics = json.load(f)

        legacy_date = metrics["valid_date"]
        if not any(item["date"] == legacy_date for item in results):
            results.append({
                "date": legacy_date,
                "metrics": metrics,
                "csv": CSV_FILE,
                "map": MAP_FILE if MAP_FILE.exists() else None
            })

    if not results:
        raise FileNotFoundError(
            "Nu exista seturi complete de validare (metrics JSON si grid CSV) in output."
        )

    return sorted(results, key=lambda item: pd.to_datetime(item["date"]), reverse=True)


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

    fig, ax = plt.subplots(figsize=(6, 4))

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
            s=35,
            marker="s",
            edgecolors="none"
        )

    else:
        scatter = ax.scatter(
            df["longitude"],
            df["latitude"],
            c=values,
            cmap=cmap,
            s=35,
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

    ax.grid(True, linestyle=":", alpha=0.4)

    colorbar = fig.colorbar(scatter, ax=ax, shrink=0.8)
    colorbar.set_label(unit)

    fig.tight_layout()

    return fig


# --------------------------------------------------
# GRAFIC SCATTER
# --------------------------------------------------

def plot_scatter(df):

    fig, ax = plt.subplots(figsize=(4, 4))

    x = df["ECMWF_C"].to_numpy(dtype=float)
    y = df["EOBS_C"].to_numpy(dtype=float)

    ax.scatter(
        x,
        y,
        alpha=0.7,
        s=20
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
    results = load_data()

except Exception as error:
    st.error(f"Eroare la citirea datelor: {error}")
    st.stop()


# --------------------------------------------------
# SIDEBAR / CONFIGURARE
# --------------------------------------------------
st.sidebar.header("Configurare")

available_dates = [item["date"] for item in results]
selected_date = st.sidebar.selectbox(
    "Data validarii",
    available_dates,
    format_func=lambda d: pd.to_datetime(d).strftime("%d.%m.%Y")
)

selected_result = next(
    item for item in results
    if item["date"] == selected_date
)

df = pd.read_csv(selected_result["csv"])
metrics = selected_result["metrics"]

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

st.sidebar.divider()
st.sidebar.header("Verification Scores")
selected_score = st.sidebar.selectbox(
    "Select a verification score:",
    list(SCORE_DEFINITIONS.keys())
)


# Eliminam punctele din afara Albaniei
# Acestea au valori NaN in CSV.
valid = df.dropna(
    subset=["ECMWF_C", "EOBS_C", "error_C"]
).copy()

if valid.empty:
    st.warning("Nu exista puncte valide pentru afisare.")
    st.stop()

# --------------------------------------------------
# VALORI PENTRU COORDONATE INTRODUSE
# --------------------------------------------------

st.divider()
st.subheader("Valori pentru coordonate")

coord_col1, coord_col2, coord_col3 = st.columns(3)

with coord_col1:
    target_lat = st.number_input(
        "Latitudine",
        min_value=39.3,
        max_value=43.0,
        value=41.3275,
        step=0.01,
        format="%.4f"
    )

with coord_col2:
    target_lon = st.number_input(
        "Longitudine",
        min_value=18.8,
        max_value=21.4,
        value=19.8187,
        step=0.01,
        format="%.4f"
    )

with coord_col3:
    method = st.selectbox(
        "Metoda",
        ["Cel mai apropiat punct", "Interpolare din 4 puncte"]
    )

# Distanța geografică aproximativă, calculată cu formula haversine.
latitudes = np.radians(valid["latitude"].to_numpy(dtype=float))
longitudes = np.radians(valid["longitude"].to_numpy(dtype=float))
target_lat_rad = np.radians(target_lat)
target_lon_rad = np.radians(target_lon)

dlat = latitudes - target_lat_rad
dlon = longitudes - target_lon_rad

a = (
    np.sin(dlat / 2) ** 2
    + np.cos(target_lat_rad) * np.cos(latitudes) * np.sin(dlon / 2) ** 2
)
distances_km = 6371.0 * 2 * np.arcsin(np.sqrt(a))

nearest_indices = np.argsort(distances_km)[:min(4, len(valid))]
neighbors = valid.iloc[nearest_indices].copy()
neighbors["distanta_km"] = distances_km[nearest_indices]

value_columns = ["ECMWF_C", "EOBS_C", "error_C"]

if method == "Cel mai apropiat punct":
    estimated_values = neighbors.iloc[0][value_columns]
    st.caption(
        f"Punctul folosit este la {neighbors.iloc[0]['distanta_km']:.2f} km."
    )
else:
    neighbor_distances = distances_km[nearest_indices]

    # Dacă ținta coincide cu un punct al grilei, folosește direct valoarea lui.
    exact_match = np.where(neighbor_distances < 1e-6)[0]

    if len(exact_match):
        estimated_values = neighbors.iloc[exact_match[0]][value_columns]
    else:
        weights = 1 / neighbor_distances**2
        estimated_values = np.average(
            neighbors[value_columns].to_numpy(dtype=float),
            axis=0,
            weights=weights
        )
        estimated_values = pd.Series(estimated_values, index=value_columns)

    st.caption("Valorile sunt estimate prin ponderarea celor mai apropiate 4 puncte.")

st.write({
    "Latitudine": target_lat,
    "Longitudine": target_lon,
    "ECMWF (°C)": float(estimated_values["ECMWF_C"]),
    "E-OBS (°C)": float(estimated_values["EOBS_C"]),
    "Bias (°C)": float(estimated_values["error_C"]),
})

st.caption("Puncte de grilă luate în calcul:")
st.dataframe(
    neighbors[
        ["latitude", "longitude", "distanta_km"] + value_columns
    ],
    use_container_width=True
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
# EXPLICATIA SCORULUI SELECTAT
# --------------------------------------------------

score = SCORE_DEFINITIONS[selected_score]

score_values = {
    "BIAS": metrics["bias_C"],
    "MAE": metrics["mae_C"],
    "RMSE": metrics["rmse_C"],
    "CORRELATION": metrics["correlation"]
}

st.divider()

st.header("Verification Score Description")

st.subheader(score["name"])

st.markdown("**Definition**")
st.write(score["definition"])

st.markdown("**Mathematical formula**")
st.latex(score["formula"])

st.markdown("**Interpretation**")
st.write(score["interpretation"])

value = score_values[selected_score]

unit = score["unit"]

st.metric(
    label=f"Current {selected_score} value",
    value=f"{value:.4f} {unit}"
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

st.pyplot(fig)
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
# HARTA EXISTENTA PENTRU DATA SELECTATA
# --------------------------------------------------

selected_map_file = selected_result["map"]
if selected_map_file is not None and selected_map_file.exists():
    with st.expander("Harta initiala de validare"):
        st.image(
            str(selected_map_file),
            caption=selected_map_file.name,
            use_container_width=True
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
        use_container_width=True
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
