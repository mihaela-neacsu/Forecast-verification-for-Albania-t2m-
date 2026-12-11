
from pathlib import Path
import xarray as xr

BASE_DIR = Path(__file__).resolve().parent.parent
EOBS_DIR = BASE_DIR / "data" / "eobs"

# Find the downloaded NetCDF file
files = list(EOBS_DIR.glob("*.nc"))

if not files:
    raise FileNotFoundError(
        f"No NetCDF files found in {EOBS_DIR}"
    )

eobs_file = files[0]

print("E-OBS file:", eobs_file)

ds = xr.open_dataset(eobs_file)

print("\nE-OBS DATASET STRUCTURE")
print(ds)

print("\nAVAILABLE VARIABLES")
for name in ds.data_vars:
    print(
        name,
        ds[name].dims,
        ds[name].attrs
    )

print("\nCOORDINATES")
for name in ds.coords:
    print(name, ds[name].values[:5])

# Check the requested date
if "time" in ds.coords:
    requested_date = "2026-06-17"

    try:
        selected = ds.sel(time=requested_date)

        print("\nSELECTED DATE:", requested_date)
        print(selected)

    except KeyError:
        print("\nThe requested date is not available in the E-OBS file.")

ds.close()

