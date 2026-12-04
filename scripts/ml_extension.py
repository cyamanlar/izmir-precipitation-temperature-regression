"""Machine-learning extension: does ML beat the classical regression?

Experiment 1 - small sample (April 1991-2020, N = 30, one predictor):
    leave-one-out cross-validation of the climatology, OLS, ridge, polynomial,
    k-nearest neighbours, random forest and gradient boosting.
    Lesson: with 30 points and one noisy predictor, flexible ML models overfit.

Experiment 2 - full record (all months 1929-2026, several predictors):
    target = monthly temperature anomaly; predictors = precipitation anomaly,
    persistence (last month's anomaly), last month's precipitation, season, trend.
    Strict temporal hold-out: train on 1929-2005, test on 2006-2026.
    Climatologies are computed on the training years only (no leakage).
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.neighbors import KNeighborsRegressor
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.dummy import DummyRegressor
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.inspection import permutation_importance

ROOT = Path(__file__).resolve().parents[1]
RES, FIG = ROOT / "results", ROOT / "figures"
RES.mkdir(exist_ok=True); FIG.mkdir(exist_ok=True)
SEED = 42
rmse = lambda a, b: float(np.sqrt(mean_squared_error(a, b)))
data = pd.read_csv(ROOT / "data" / "izmir_monthly_ghcnm_v4.csv")

# ---------------------------------------------------------------- experiment 1
apr = data[(data.month == 4) & data.year.between(1991, 2020)].sort_values("year")
X1, y1 = apr[["prcp_mm"]].to_numpy(), apr.tavg_c.to_numpy()
small_models = {
    "Climatology (mean only)": DummyRegressor(),
    "OLS  y = a + bx": LinearRegression(),
    "Ridge (alpha = 1)": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
    "Polynomial, degree 5": make_pipeline(StandardScaler(), PolynomialFeatures(5), LinearRegression()),
    "k-nearest neighbours, k = 3": KNeighborsRegressor(3),
    "Random forest": RandomForestRegressor(300, min_samples_leaf=2, random_state=SEED),
    "Gradient boosting": HistGradientBoostingRegressor(max_iter=200, min_samples_leaf=3, random_state=SEED),
}
rows = []
for name, m in small_models.items():
    cv = cross_val_predict(m, X1, y1, cv=LeaveOneOut())
    fit = m.fit(X1, y1).predict(X1)
    rows.append({"model": name, "train_RMSE": rmse(y1, fit), "LOOCV_RMSE": rmse(y1, cv),
                 "train_R2": r2_score(y1, fit), "LOOCV_R2": r2_score(y1, cv)})
small = pd.DataFrame(rows).round(4)
small.to_csv(RES / "ml_small_sample_loocv.csv", index=False)
print("\nExperiment 1 - April 1991-2020, leave-one-out CV\n", small.to_string(index=False))

xs = np.linspace(0, X1.max() * 1.03, 300).reshape(-1, 1)
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), dpi=150, gridspec_kw={"width_ratios": [1.3, 1]})
ax = axes[0]; ax.scatter(X1, y1, color="#1f78b4", edgecolor="white", s=36, zorder=5, label="April 1991–2020")
for name, c in [("OLS  y = a + bx", "#f08a24"), ("Polynomial, degree 5", "#7b3294"),
                ("k-nearest neighbours, k = 3", "#2ca25f"), ("Random forest", "#d6455d")]:
    ax.plot(xs, small_models[name].fit(X1, y1).predict(xs), color=c, lw=2, label=name)
ax.set_ylim(y1.min() - 1.5, y1.max() + 1.5)
ax.set_xlabel("April precipitation (mm)"); ax.set_ylabel("April mean temperature (°C)")
ax.set_title("Flexible models chase the noise", loc="left"); ax.legend(fontsize=7.5, frameon=False); ax.grid(alpha=.25)
ax = axes[1]; s = small.iloc[::-1]
ax.barh(s.model, s.train_RMSE, color="#b8c7d3", label="training error")
ax.barh(s.model, s.LOOCV_RMSE, color="none", edgecolor="#d6455d", lw=2, label="leave-one-out error")
ax.set_xlabel("RMSE (°C)"); ax.set_title("Training vs. honest (LOOCV) error", loc="left")
ax.legend(fontsize=8, frameon=False); ax.tick_params(axis="y", labelsize=8); ax.grid(axis="x", alpha=.25)
fig.tight_layout(); fig.savefig(FIG / "ml_small_sample_overfitting.png")

# ---------------------------------------------------------------- experiment 2
d = data.copy()
d["t"] = d.year * 12 + d.month - 1
d = d.set_index("t")
d = d.reindex(range(d.index.min(), d.index.max() + 1))          # one row per calendar month
d["year"] = d.index // 12; d["month"] = d.index % 12 + 1
TRAIN_END, START = 2005, 1929
train_mask = d.year.between(START, TRAIN_END)
clim = d[train_mask].groupby("month").agg(T_mean=("tavg_c", "mean"), P_mean=("prcp_mm", "mean"), P_sd=("prcp_mm", "std"))
d = d.join(clim, on="month")
d["T_anom"] = d.tavg_c - d.T_mean
d["P_anom"] = (d.prcp_mm - d.P_mean) / d.P_sd           # standardised precipitation anomaly
d["T_anom_lag1"] = d.T_anom.shift(1)
d["P_anom_lag1"] = d.P_anom.shift(1)
d["month_sin"] = np.sin(2 * np.pi * d.month / 12); d["month_cos"] = np.cos(2 * np.pi * d.month / 12)
d["P_anom_x_sin"] = d.P_anom * d.month_sin; d["P_anom_x_cos"] = d.P_anom * d.month_cos
d["years_since_1929"] = d.year - START
FEATS = ["P_anom", "T_anom_lag1", "P_anom_lag1", "month_sin", "month_cos", "P_anom_x_sin", "P_anom_x_cos", "years_since_1929"]
d = d.dropna(subset=["T_anom"] + FEATS)
d = d[d.year >= START]
tr, te = d[d.year <= TRAIN_END], d[d.year > TRAIN_END]
Xtr, Xte, ytr, yte = tr[FEATS], te[FEATS], tr.T_anom, te.T_anom
print(f"\nExperiment 2: train {len(tr)} months ({tr.year.min()}-{TRAIN_END}), test {len(te)} months ({te.year.min()}-{te.year.max()})")

full_models = {
    "Climatology (anomaly = 0)": (DummyRegressor(strategy="constant", constant=0.0), ["P_anom"]),
    "OLS, rain only": (LinearRegression(), ["P_anom"]),
    "Multiple linear regression": (LinearRegression(), FEATS),
    "Ridge regression": (make_pipeline(StandardScaler(), Ridge(alpha=10)), FEATS),
    "k-nearest neighbours (k = 25)": (make_pipeline(StandardScaler(), KNeighborsRegressor(25)), FEATS),
    "Random forest": (RandomForestRegressor(500, min_samples_leaf=10, max_features=0.5, random_state=SEED, n_jobs=-1), FEATS),
    "Gradient boosting": (HistGradientBoostingRegressor(learning_rate=0.05, max_iter=300, max_depth=3, min_samples_leaf=20, random_state=SEED), FEATS),
    "Neural network (MLP 16-8)": (make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(16, 8), alpha=1.0, max_iter=3000, early_stopping=True, random_state=SEED)), FEATS),
}
rows, fitted = [], {}
for name, (m, cols) in full_models.items():
    m.fit(Xtr[cols], ytr); p_tr, p_te = m.predict(Xtr[cols]), m.predict(Xte[cols]); fitted[name] = (m, cols, p_te)
    rows.append({"model": name, "n_features": len(cols), "train_RMSE": rmse(ytr, p_tr), "test_RMSE": rmse(yte, p_te),
                 "test_MAE": mean_absolute_error(yte, p_te), "test_bias": float(np.mean(p_te - yte)),
                 "skill_vs_climatology": 1 - mean_squared_error(yte, p_te) / mean_squared_error(yte, np.zeros(len(yte))),
                 "test_R2": r2_score(yte, p_te)})
full = pd.DataFrame(rows).round(4)
full.to_csv(RES / "ml_full_record_holdout.csv", index=False)
print(full.to_string(index=False))
print(f"mean test anomaly vs 1929-2005 climatology: {yte.mean():+.2f} °C")

best = full.iloc[1:].sort_values("test_RMSE").model.iloc[0]
m, cols, _ = fitted[best]
pi = permutation_importance(m, Xte[cols], yte, n_repeats=30, random_state=SEED, scoring="neg_root_mean_squared_error")
imp = pd.DataFrame({"feature": cols, "RMSE_increase_mean": pi.importances_mean, "RMSE_increase_sd": pi.importances_std}).sort_values("RMSE_increase_mean", ascending=False).round(4)
imp.to_csv(RES / "ml_permutation_importance.csv", index=False)
print(f"\nPermutation importance on the test years ({best})\n", imp.to_string(index=False))

fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), dpi=150)
ax = axes[0]; s = full.sort_values("test_RMSE", ascending=False)
ax.barh(s.model, s.test_RMSE, color=["#f08a24" if n == best else "#b8c7d3" for n in s.model])
for i, (v, sk) in enumerate(zip(s.test_RMSE, s.skill_vs_climatology)): ax.text(v + 0.01, i, f"{v:.2f} °C  (skill {sk:+.0%})", va="center", fontsize=8)
ax.set_xlim(0, s.test_RMSE.max() * 1.35); ax.set_xlabel("Test RMSE, 2006–2026 (°C)"); ax.tick_params(axis="y", labelsize=8)
ax.set_title("Monthly temperature anomaly: out-of-sample error", loc="left", fontsize=10); ax.grid(axis="x", alpha=.25)
ax = axes[1]; s = imp.iloc[::-1]
ax.barh(s.feature, s.RMSE_increase_mean, xerr=s.RMSE_increase_sd, color="#1f78b4")
ax.set_xlabel("Increase in test RMSE when shuffled (°C)"); ax.tick_params(axis="y", labelsize=8)
ax.set_title(f"What the best model uses ({best})", loc="left", fontsize=10); ax.grid(axis="x", alpha=.25)
fig.tight_layout(); fig.savefig(FIG / "ml_full_record_comparison.png")
