
from pathlib import Path

import xarray as xr
import numpy as np

# Path to the GRIB file
BASE_DIR = Path(__file__).resolve().parent.parent
grib_file = BASE_DIR / "data" / "ecmwf" / (
    "ecmwf_2t_valid_20260617_run_00.grib"
)

# Read the GRIB file
ds = xr.open_dataset(
    grib_file,
    engine="cfgrib",
    backend_kwargs={
        "indexpath": ""
    }
)

print("\nECMWF DATASET STRUCTURE")
print(ds)

print("\nAVAILABLE VARIABLES")
print(list(ds.data_vars))

# 2 m temperature
temperature = ds["t2m"]

print("\nTEMPERATURE INFORMATION")
print("Dimensions:", temperature.dims)
print("Shape:", temperature.shape)
print("Units:", temperature.attrs.get("units"))

# Statistics for each time step
print("\nSTATISTICS FOR EACH TIME STEP")

for i in range(temperature.shape[0]):
    field = temperature.isel(step=i)

    values = field.values
    valid = values[np.isfinite(values)]

    print(f"\nStep: {i}")
    print(f"Minimum: {np.min(valid):.2f} K")
    print(f"Maximum: {np.max(valid):.2f} K")
    print(f"Mean: {np.mean(valid):.2f} K")

ds.close()

