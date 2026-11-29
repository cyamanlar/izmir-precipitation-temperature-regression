"""Download monthly mean temperature and total precipitation for İzmir/Güzelyalı
(GHCN ID TUM00017220, WMO 17220) from NOAA NCEI GHCN-Monthly v4.

Writes data/izmir_monthly_ghcnm_v4.csv (year, month, prcp_mm, tavg_c).
Values with a quality-control flag (temperature) or a quality / missing-days flag
(precipitation) are dropped.
"""
import io, tarfile, urllib.request
from pathlib import Path
import pandas as pd

SID = "TUM00017220"
T_URL = "https://www.ncei.noaa.gov/pub/data/ghcn/v4/ghcnm.tavg.latest.qcu.tar.gz"
P_URL = f"https://www.ncei.noaa.gov/data/ghcnm/v4/precipitation/access/{SID}.csv"
OUT = Path(__file__).resolve().parents[1] / "data" / "izmir_monthly_ghcnm_v4.csv"


def temperature():
    raw = urllib.request.urlopen(T_URL).read()
    rows = []
    with tarfile.open(fileobj=io.BytesIO(raw)) as tf:
        dat = next(m for m in tf.getmembers() if m.name.endswith(".dat"))
        for ln in tf.extractfile(dat).read().decode().splitlines():
            if not ln.startswith(SID):
                continue
            year = int(ln[11:15])
            for m in range(12):
                v = int(ln[19 + 8 * m:24 + 8 * m])
                qc = ln[25 + 8 * m].strip()
                if v != -9999 and not qc:
                    rows.append((year, m + 1, v / 100))          # hundredths of °C
    if not rows:
        raise RuntimeError(f"No temperature records for {SID} in {dat.name}. NOAA occasionally "
                           "publishes an incomplete daily file; try again on another day.")
    print("temperature file:", dat.name)
    return pd.DataFrame(rows, columns=["year", "month", "tavg_c"])


def precipitation():
    d = pd.read_csv(P_URL, header=None, dtype=str)
    blank = lambda s: s.isna() | (s.str.strip() == "")
    d = d[blank(d[7]) & blank(d[8])]                             # measurement & quality flags
    ym = d[5].astype(int)
    return pd.DataFrame({"year": ym // 100, "month": ym % 100,
                         "prcp_mm": d[6].astype(float) / 10})     # tenths of mm


if __name__ == "__main__":
    df = precipitation().merge(temperature(), on=["year", "month"]).sort_values(["year", "month"])
    df.round({"prcp_mm": 1, "tavg_c": 2}).to_csv(OUT, index=False)
    print(f"{len(df)} months written to {OUT}")
