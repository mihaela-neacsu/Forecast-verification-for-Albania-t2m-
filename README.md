# Verificarea prognozelor numerice - Albania

Proiectul compară temperatura medie zilnică la 2 m din prognoza ECMWF cu
observațiile E-OBS pentru Albania. Grila de analiză este limitată la
conturul țării, iar aplicația Streamlit afișează indicatorii și hărțile
pentru rezultatele generate.

## Generarea rezultatelor

Instalați dependențele folosite de scripturile din `nwp_verification_v1`
(inclusiv `streamlit`, `xarray`, `cfgrib`, `eccodes`, `cartopy`, `shapely`,
`scipy`, `matplotlib`, `pandas`, `numpy`, `requests`, `tqdm` și
`ecmwf-api-client`), apoi:

```bash
cd nwp_verification_v1
python scripts/download_eobs.py
python scripts/download_ecmwf_archive.py --valid-date YYYY-MM-DD
python scripts/compare_ecmwf_eobs.py YYYY-MM-DD
streamlit run app.py
```

Descărcarea din arhiva ECMWF poate necesita acces/configurare MARS. Datele
E-OBS și ECMWF nu sunt incluse în repository; scripturile salvează
rezultatele generate în `nwp_verification_v1/output/`.
