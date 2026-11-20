
from pathlib import Path

import xarray as xr
import numpy as np

# Calea catre fisierul GRIB
BASE_DIR = Path(__file__).resolve().parent.parent
grib_file = BASE_DIR / "data" / "ecmwf" / (
    "ecmwf_2t_valid_20260617_run_00.grib"
)

# Citirea GRIB
ds = xr.open_dataset(
    grib_file,
    engine="cfgrib",
    backend_kwargs={
        "indexpath": ""
    }
)

print("\nSTRUCTURA DATASET ECMWF")
print(ds)

print("\nVARIABILE DISPONIBILE")
print(list(ds.data_vars))

# Temperatura la 2m
temperature = ds["t2m"]

print("\nINFORMATII TEMPERATURA")
print("Dimensiuni:", temperature.dims)
print("Forma:", temperature.shape)
print("Unitati:", temperature.attrs.get("units"))

# Statistici pentru fiecare pas
print("\nSTATISTICI PE FIECARE PAS")

for i in range(temperature.shape[0]):
    field = temperature.isel(step=i)

    values = field.values
    valid = values[np.isfinite(values)]

    print(f"\nPas: {i}")
    print(f"Minim: {np.min(valid):.2f} K")
    print(f"Maxim: {np.max(valid):.2f} K")
    print(f"Medie: {np.mean(valid):.2f} K")

ds.close()

