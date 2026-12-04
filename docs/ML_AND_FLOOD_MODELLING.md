# Machine learning extension and links to flood modelling

This note connects the classical regression in this repository to machine learning (ML) and to flood / catastrophe modelling. It has three parts: what the statistics mean in ML terms, what the experiments here show, and where the same ideas are used in flood risk work.

## 1. The regression toolkit in ML language

| Classical statistics (this repo) | ML equivalent | Why it matters |
|---|---|---|
| Least squares: minimise Σe² | Training with a mean-squared-error loss | Every regression network, boosted tree and forest minimises a loss of this kind |
| y = a + bx | Linear model, the baseline every ML model must beat | If a complex model cannot beat OLS out of sample, it is not worth deploying |
| S_e, prediction band | Predictive uncertainty (quantile regression, conformal prediction, ensembles) | Risk models need a distribution, not one number |
| R², ANOVA (SSR / SSE) | Explained variance, validation loss | R² on training data is optimistic; only held-out R² counts |
| t-test of b | Feature relevance (permutation importance, SHAP) | Significance ≠ predictive power (see Experiment 1) |
| Leverage, outliers | Robust losses (Huber), influence diagnostics | One extreme event can dominate a fit, which matters for floods |
| Standardised variables | Feature scaling (StandardScaler) | Required for ridge, kNN and neural networks |

## 2. What the experiments in this repo show

Run `python scripts/ml_extension.py`. Results are in `results/ml_*.csv` and `figures/ml_*.png`.

**Experiment 1 (April 1991–2020, N = 30, one predictor), leave-one-out cross-validation**

| Model | Training RMSE (°C) | LOOCV RMSE (°C) |
|---|---|---|
| Climatology (mean only) | 1.54 | 1.60 |
| OLS y = a + bx | 1.42 | 1.57 |
| Ridge | 1.42 | 1.57 |
| k-nearest neighbours (k = 3) | 1.16 | 1.63 |
| Random forest | 1.09 | 1.64 |
| Gradient boosting | 0.66 | 1.73 |
| Polynomial (degree 5) | 1.28 | 8.03 |

The flexible models have the lowest training error and the highest honest error: they memorise noise. The OLS slope is statistically significant (t = −2.30), yet its out-of-sample error is only about 2% lower than always predicting the mean. **A significant coefficient is not the same as useful predictive skill**, and with N = 30 the simplest model wins.

![Small-sample overfitting](../figures/ml_small_sample_overfitting.png)

**Experiment 2 (all months 1929–2026, eight predictors), temporal hold-out: train 1929–2005, test 2006–2026**

Target: monthly temperature anomaly. Predictors: standardised rain anomaly, last month's temperature anomaly (persistence), last month's rain anomaly, season (sin/cos of month), rain × season interactions, and years since 1929 (trend). Climatologies are computed on the training years only, so no information from the test years leaks into training.

| Model | Test RMSE (°C) | Skill vs climatology |
|---|---|---|
| Climatology (anomaly = 0) | 2.05 | 0% |
| OLS, rain only | 2.08 | −3% |
| Multiple linear regression | 1.50 | +47% |
| Ridge regression | 1.50 | +46% |
| Random forest | 1.53 | +44% |
| Gradient boosting | 1.54 | +43% |
| Neural network (MLP 16-8) | 1.59 | +40% |
| k-nearest neighbours (k = 25) | 1.61 | +38% |

Lessons:
- **More information beats more flexibility.** Adding physically meaningful predictors (persistence, season) cut the error by almost half; switching from linear regression to forests, boosting or a neural network did not help further.
- **Non-stationarity.** The test years are on average **1.44 °C warmer** than the 1929–2005 climatology. All models under-predict (cold bias). Tree-based models cannot extrapolate a trend beyond the training range; linear models can. This is the central problem of using ML for a changing climate.
- **Permutation importance** shows the model relies most on persistence (last month's anomaly) and on the rain anomaly in the cold season (rain × cos(month)). Rain cools the surface mainly in winter and spring, matching the physical interpretation.

![Full-record comparison](../figures/ml_full_record_comparison.png)

## 3. Where this is used in flood and catastrophe modelling

| Flood-modelling task | Statistical core (this course) | ML methods used in practice |
|---|---|---|
| Rainfall–runoff and river flow forecasting | Regression of discharge on rainfall, lagged predictors, persistence | LSTM networks; Google's global model now forecasts extreme floods in ungauged basins |
| Flood susceptibility / hazard mapping | Regression and classification on terrain predictors (slope, HAND, land use) | Random forest, gradient boosting (XGBoost), SVM |
| Fast flood-depth maps (emulators) | Regression of water depth on rainfall and terrain | Convolutional neural networks trained on hydrodynamic simulations |
| Bias correction and downscaling of rainfall (ERA5, climate models) | Regression of gauge rainfall on reanalysis rainfall | Quantile mapping, random forests, deep super-resolution (e.g. DeepSD) |
| Depth–damage and loss functions | Regression of loss on depth, building type and age | Gradient boosting and random forests on insurance claims |
| Extremes and return periods | Distribution fitting, GEV, confidence bands | Quantile regression forests, neural extreme-value models |

Key references:
- Mosavi, A., Ozturk, P. and Chau, K.-W. (2018). Flood prediction using machine learning models: literature review. *Water*, 10(11), 1536. https://doi.org/10.3390/w10111536
- Kratzert, F., Klotz, D., Brenner, C., Schulz, K. and Herrnegger, M. (2018). Rainfall–runoff modelling using Long Short-Term Memory (LSTM) networks. *Hydrology and Earth System Sciences*, 22, 6005–6022.
- Nearing, G. et al. (2024). Global prediction of extreme floods in ungauged watersheds. *Nature*, 627, 559–563. https://doi.org/10.1038/s41586-024-07145-1
- Guo, Z., Leitão, J. P., Simões, N. E. and Moosavi, V. (2021). Data-driven flood emulation: speeding up urban flood predictions by deep convolutional neural networks. *Journal of Flood Risk Management*, 14(1), e12684. https://doi.org/10.1111/jfr3.12684
- Vandal, T. et al. (2017). DeepSD: generating high-resolution climate change projections through single image super-resolution. *Proceedings of KDD 2017*.

## 4. Next steps I can build

1. **ML bias correction of reanalysis rainfall.** Train a random forest or gradient-boosting model to predict gauge rainfall from ERA5 rainfall, season and elevation. Compare it with linear regression and quantile mapping using cross-validation by year. This feeds directly into flood hazard models.
2. **Rainfall–runoff LSTM.** Use an open large-sample hydrology dataset (e.g. Caravan) to train an LSTM for river flow and compare it with a lagged linear regression baseline.
3. **Flood-depth emulator.** Train a small neural network or gradient-boosting model on the output of a hydrodynamic model (depth as a function of rainfall depth, duration and terrain) to replace slow simulations inside a stochastic event set.
4. **Uncertainty first.** For every ML model, report prediction intervals (quantile regression or conformal prediction) next to the classical confidence bands from this repo, since risk metrics such as AAL and 1-in-200 losses depend on the tails.
