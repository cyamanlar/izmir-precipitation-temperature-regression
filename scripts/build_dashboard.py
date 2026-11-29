"""Inject the monthly İzmir data into dashboard/template.html -> docs/index.html (GitHub Pages)."""
import json
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
d = pd.read_csv(ROOT / "data" / "izmir_monthly_ghcnm_v4.csv")
rows = [[int(r.year), int(r.month), round(float(r.prcp_mm), 1), round(float(r.tavg_c), 2)] for r in d.itertuples()]
html = (ROOT / "dashboard" / "template.html").read_text(encoding="utf-8")
out = ROOT / "docs" / "index.html"
out.write_text(html.replace("__DATA__", json.dumps(rows, separators=(",", ":"))), encoding="utf-8")
print(f"wrote {out} with {len(rows)} monthly records")
