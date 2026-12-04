# Do Wetter Months Run Cooler? Rain–Temperature Regression and Machine Learning in İzmir

An interactive workbench for learning **simple linear regression**, and for seeing where **machine learning** helps or fails, with real climate data: monthly total precipitation (X) and monthly mean air temperature (Y) at **İzmir/Güzelyalı, Türkiye (WMO 17220)**, from NOAA's GHCN-Monthly v4 archive.

### ▶ [Open the interactive dashboard](https://cyamanlar.github.io/izmir-precipitation-temperature-regression/)

[![Dashboard](figures/dashboard.png)](https://cyamanlar.github.io/izmir-precipitation-temperature-regression/)

## 🎯 Purpose
Regression formulas are easy to compute but hard to *feel*. This project makes every term visible and adjustable:

- **İzmir data:** pick any month and period; click points to exclude them; switch the significance level. The line, residuals, confidence bands, t-tests and ANOVA all update live.
- **Fit the line yourself:** move the intercept *a* and slope *b* by hand, see the squared errors as squares, and compare your SSE with the least-squares solution.
- **Simulation lab:** set the true slope β, noise σ and sample size N, add an outlier, and watch how significance appears or disappears.
- **ML lab:** fit polynomial, k-nearest-neighbour and regression-tree models of increasing flexibility, and compare their training error with honest leave-one-out error and with the classical line.

## 📈 Case study: April, 1991–2020 (WMO climate normal, N = 30)

| Quantity | Value |
|---|---|
| Pearson correlation | r = −0.398, t = −2.30 (critical ±2.048 at α = 0.05) → **significant**, p = 0.029 |
| Regression line | ŷ = 17.401 − 0.0201 x (about **0.2 °C cooler per +10 mm** of rain) |
| Slope / intercept | b = −0.0201 (S_b = 0.0088, t = −2.30); a = 17.40 °C (S_a = 0.51, t = 33.9) |
| ANOVA | SST = 71.56 = SSR 11.36 + SSE 60.20; F = 5.28 > 4.20 |
| Explained variance | R² = 0.159 |
| 95% band at x̄ | mean response ±0.55 °C; single month ±3.05 °C (29 of 30 points inside) |

![April regression](figures/april_regression.png)

**Interpretation.** Rainy Aprils are cloudier (less sunshine), have wetter soils (more energy goes into evaporation) and usually come with Mediterranean depressions and cold fronts followed by cooler northerly air. The link is real but moderate: precipitation explains only ~16% of the year-to-year temperature variance, because the direction of the air flow (warm southerly vs. cold northerly advection) matters more. Rain in the warm sector of a depression can even come with warm air, as in the wet but mild Aprils of 2012 and 2014.

The relationship changes with the season; in 1991–2020 it is strongest in June and August, when even a little summer rain means a cloudier, cooler month:

![Correlation by month](figures/monthly_correlation.png)

## 🤖 Machine learning extension
Does machine learning beat the classical regression? `scripts/ml_extension.py` tests this in two ways ([full write-up](docs/ML_AND_FLOOD_MODELLING.md)):

1. **Small sample (April 1991–2020, N = 30), leave-one-out cross-validation.** Random forest, gradient boosting, kNN and polynomial models all have lower *training* error but higher *honest* error than OLS. The OLS slope is significant, yet it beats "always predict the mean" by only about 2% out of sample: significance is not predictive skill.
2. **Full record (1929–2026, 8 predictors), train 1929–2005 → test 2006–2026.** Adding persistence and season cuts the error from 2.05 °C (climatology) to 1.50 °C (+47% skill). Forests, boosting and a neural network are not better than multiple linear regression, and all models under-predict the recent warming (the test years are 1.44 °C warmer than the training climatology), because tree models cannot extrapolate a trend.

![ML comparison](figures/ml_full_record_comparison.png)

**Link to flood modelling.** The same toolkit (least-squares losses, cross-validation, prediction intervals, feature importance) underlies ML rainfall–runoff models (LSTMs), flood susceptibility mapping (random forest / XGBoost), CNN flood-depth emulators and ML bias correction of reanalysis rainfall. The write-up summarises the literature and lists next projects.

## 🔧 Methods
- Means and standard deviations (divisor N); Pearson r and its test `t = r√(N−2)/√(1−r²)`
- Least squares: `b = r·S_y/S_x`, `a = ȳ − b·x̄`; error variance `S_e² = Σe²/(N−2)`
- t-tests of a and b with `S_b = √(S_e²/Σ(x−x̄)²)`, `S_a = S_e·√(1/N + x̄²/Σ(x−x̄)²)`
- ANOVA: `SST = SSR + SSE`, `F = MSR/MSE = t_b²`, `R² = r²`
- Confidence bands: `ŷ ± t·S_e·√(1/N + (x−x̄)²/Σ(x−x̄)²)` for the mean, with an extra `1 +` under the root for a single value

All results are cross-checked against `scipy.stats.linregress`.

## 📊 Data
| | |
|---|---|
| Station | İzmir/Güzelyalı, GHCN ID TUM00017220 (WMO 17220), 38.43° N, 27.17° E |
| Variables | monthly total precipitation (mm), monthly mean air temperature (°C) |
| Coverage | 1,282 months with both variables, 1864–2026 (with gaps) |
| Temperature | [GHCNm v4 TAVG, unadjusted (QCU)](https://www.ncei.noaa.gov/pub/data/ghcn/v4/ghcnm.tavg.latest.qcu.tar.gz) |
| Precipitation | [GHCNm v4 precipitation, TUM00017220.csv](https://www.ncei.noaa.gov/data/ghcnm/v4/precipitation/access/TUM00017220.csv) |

The original measurements are made by the Turkish State Meteorological Service (MGM) and reach NOAA through WMO reports. Values with quality or missing-day flags are excluded. See [data/README.md](data/README.md).

## 📁 Repository structure
```
├── data/izmir_monthly_ghcnm_v4.csv   monthly precipitation + temperature (NOAA GHCNm v4)
├── src/regression_stats.py           regression, tests, ANOVA, confidence bands
├── scripts/fetch_data.py             re-download the data from NOAA
├── scripts/run_regression.py         April 1991–2020 case study → results/ and figures/
├── scripts/ml_extension.py           ML vs classical regression experiments
├── scripts/build_dashboard.py        embed the data into the dashboard
├── dashboard/template.html           dashboard source (plain HTML + JavaScript, no build tools)
├── docs/index.html                   built dashboard, served by GitHub Pages
├── docs/ML_AND_FLOOD_MODELLING.md    ML extension and links to flood modelling
├── results/                          summary, ANOVA and confidence-limit tables (CSV)
└── figures/                          figures
```

## ▶️ How to run
```bash
pip install -r requirements.txt
python scripts/fetch_data.py        # optional: refresh the data
python scripts/run_regression.py
python scripts/ml_extension.py
python scripts/build_dashboard.py   # rebuild docs/index.html
```
The dashboard is a single self-contained HTML file: open `docs/index.html` in a browser, no server needed.

## 🔭 Ideas for extension
ML bias correction of ERA5 rainfall against gauges, an LSTM rainfall–runoff model, a flood-depth emulator, prediction intervals by quantile regression or conformal prediction, circulation indices as predictors, and other stations (e.g. Sinop on the Black Sea coast).
