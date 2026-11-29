"""Regression of April mean temperature (Y) on April total precipitation (X),
İzmir/Güzelyalı, 1991-2020 (WMO climate normal period, N = 30)."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from regression_stats import fit, confidence_limits

MONTH, Y0, Y1, ALPHA = 4, 1991, 2020, 0.05
d = pd.read_csv(ROOT / "data" / "izmir_monthly_ghcnm_v4.csv")
d = d[(d.month == MONTH) & d.year.between(Y0, Y1)].sort_values("year")
assert len(d) == Y1 - Y0 + 1
x, y = d.prcp_mm.to_numpy(), d.tavg_c.to_numpy()
R = fit(x, y, ALPHA)

(ROOT / "results").mkdir(exist_ok=True); (ROOT / "figures").mkdir(exist_ok=True)
pd.Series(R.as_dict()).to_csv(ROOT / "results" / "regression_summary.csv", header=["value"])
pd.DataFrame({"source": ["Regression", "Residual", "Total"], "df": [1, R.N - 2, R.N - 1],
              "SS": [R.SSR, R.SSE, R.SST], "MS": [R.SSR, R.SSE / (R.N - 2), R.SST / (R.N - 1)],
              "F": [R.F, np.nan, np.nan]}).to_csv(ROOT / "results" / "anova.csv", index=False)
yhat, hm, hs = confidence_limits(R, x)
pd.DataFrame({"year": d.year, "x_mm": x, "y_degC": y, "y_hat": yhat, "residual": y - yhat,
              "mean_lower": yhat - hm, "mean_upper": yhat + hm, "single_lower": yhat - hs,
              "single_upper": yhat + hs}).round(4).to_csv(ROOT / "results" / "confidence_limits.csv", index=False)

print(f"N = {R.N}, r = {R.r:.4f}, t = {R.t_r:.3f} (critical {R.t_crit:.3f}), p = {R.p_r:.4f}")
print(f"y_hat = {R.a:.4f} {R.b:+.5f} x   (S_a = {R.S_a:.4f}, S_b = {R.S_b:.6f})")
print(f"ANOVA: SST = {R.SST:.3f}, SSR = {R.SSR:.3f}, SSE = {R.SSE:.3f}, F = {R.F:.2f} (critical {R.F_crit:.2f}), R2 = {R.R2:.3f}")

xs = np.linspace(0, x.max() * 1.04, 200); ys, m_, s_ = confidence_limits(R, xs)
fig, ax = plt.subplots(figsize=(7, 4.6), dpi=160)
ax.fill_between(xs, ys - s_, ys + s_, color="#1f78b4", alpha=.13, label="95% band, single estimate")
ax.fill_between(xs, ys - m_, ys + m_, color="#f08a24", alpha=.30, label="95% band, mean response")
for xi, yi, yh in zip(x, y, yhat): ax.plot([xi, xi], [yi, yh], color="#d6455d", lw=1)
ax.plot(xs, ys, color="#f08a24", lw=2.4, label=f"ŷ = {R.a:.2f} {R.b:+.4f}x")
ax.scatter(x, y, s=34, color="#1f78b4", edgecolor="white", zorder=3, label="April 1991–2020")
ax.set_xlabel("April total precipitation (mm)"); ax.set_ylabel("April mean temperature (°C)")
ax.set_title(f"İzmir: r = {R.r:.2f}, R² = {R.R2:.2f}, p = {R.p_r:.3f}", loc="left")
ax.legend(fontsize=8, frameon=False); ax.grid(alpha=.25); fig.tight_layout()
fig.savefig(ROOT / "figures" / "april_regression.png")

rs = [fit(*(lambda s: (s.prcp_mm, s.tavg_c))(pd.read_csv(ROOT / "data" / "izmir_monthly_ghcnm_v4.csv")
         .query("month == @m and @Y0 <= year <= @Y1")), ALPHA) for m in range(1, 13)]
fig, ax = plt.subplots(figsize=(7, 3.2), dpi=160)
names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
ax.bar(names, [q.r for q in rs], color=["#f08a24" if abs(q.t_r) > q.t_crit else "#b8c7d3" for q in rs])
rc = rs[3].t_crit / np.sqrt(rs[3].N - 2 + rs[3].t_crit ** 2)
for s in (-1, 1): ax.axhline(s * rc, color="#d6455d", ls="--", lw=.8)
ax.axhline(0, color="black", lw=.6); ax.set_ylabel("r (rain vs temperature)")
ax.set_title("Correlation by month, 1991–2020 (orange: significant at 0.05)", loc="left", fontsize=10)
fig.tight_layout(); fig.savefig(ROOT / "figures" / "monthly_correlation.png")
