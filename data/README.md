# Data

`izmir_monthly_ghcnm_v4.csv` — one row per month in which both variables are available.

| column | unit | description |
|---|---|---|
| year, month | – | calendar month |
| prcp_mm | mm | monthly total precipitation (GHCNm v4 precipitation; source values are in tenths of mm) |
| tavg_c | °C | monthly mean air temperature (GHCNm v4 TAVG, unadjusted QCU; source values are in hundredths of °C) |

- Station: İzmir/Güzelyalı, GHCN ID `TUM00017220`, WMO 17220
- Temperature file used: `ghcnm.tavg.v4.0.1.20261126.qcu.dat` from https://www.ncei.noaa.gov/pub/data/ghcn/v4/ghcnm.tavg.latest.qcu.tar.gz
- Precipitation file: https://www.ncei.noaa.gov/data/ghcnm/v4/precipitation/access/TUM00017220.csv
- Downloaded: 27 November 2026
- Excluded: temperature values with a QC flag; precipitation values with a measurement (missing-days) or quality flag
- Original measurements: Turkish State Meteorological Service (MGM), reported to WMO (CLIMAT, World Weather Records)

Precipitation file format (no header): station ID, name, latitude, longitude, elevation, YYYYMM, value (0.1 mm), measurement flag, quality flag, source flag, source index.
