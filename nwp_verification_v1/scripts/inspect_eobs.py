
from pathlib import Path
import xarray as xr

BASE_DIR = Path(__file__).resolve().parent.parent
EOBS_DIR = BASE_DIR / "data" / "eobs"

# Cautam fisierul NetCDF descarcat
files = list(EOBS_DIR.glob("*.nc"))

if not files:
    raise FileNotFoundError(
        f"Nu exista fisiere NetCDF in {EOBS_DIR}"
    )

eobs_file = files[0]

print("Fisier E-OBS:", eobs_file)

ds = xr.open_dataset(eobs_file)

print("\nSTRUCTURA DATASET E-OBS")
print(ds)

print("\nVARIABILE DISPONIBILE")
for name in ds.data_vars:
    print(
        name,
        ds[name].dims,
        ds[name].attrs
    )

print("\nCOORDONATE")
for name in ds.coords:
    print(name, ds[name].values[:5])

# Verificam data de interes
if "time" in ds.coords:
    requested_date = "2026-06-17"

    try:
        selected = ds.sel(time=requested_date)

        print("\nDATA SELECTATA:", requested_date)
        print(selected)

    except KeyError:
        print("\nData nu exista in fisierul E-OBS.")

ds.close()

