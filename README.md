# Numerical Weather Forecast Verification - Albania

This project compares daily mean 2 m temperature from ECMWF forecasts with
E-OBS observations over Albania. The analysis grid is restricted to the
country's boundaries, and the Streamlit app displays verification metrics
and maps for the generated results.

## Generating results

Install the dependencies used by the scripts in `nwp_verification_v1`
(including `streamlit`, `xarray`, `cfgrib`, `eccodes`, `cartopy`, `shapely`,
`scipy`, `matplotlib`, `pandas`, `numpy`, `requests`, `tqdm`, and
`ecmwf-api-client`), then run:

```bash
cd nwp_verification_v1
python scripts/download_eobs.py
python scripts/download_ecmwf_archive.py --valid-date YYYY-MM-DD
python scripts/compare_ecmwf_eobs.py YYYY-MM-DD
streamlit run app.py
```

Downloading from the ECMWF archive may require MARS access and
configuration. E-OBS and ECMWF data are not included in this repository;
the scripts save generated results to `nwp_verification_v1/output/`.
