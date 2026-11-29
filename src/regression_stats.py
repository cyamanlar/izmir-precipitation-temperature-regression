"""Simple linear regression y = a + b x with the classical hand-calculation formulas.

Conventions: standard deviations use the divisor N; the error variance uses N - 2.
"""
from dataclasses import dataclass, asdict
import numpy as np
from scipy import stats


@dataclass
class Regression:
    N: int
    x_mean: float
    y_mean: float
    S_x: float
    S_y: float
    r: float
    t_r: float
    t_crit: float
    p_r: float
    a: float
    b: float
    S_e: float
    S_a: float
    S_b: float
    t_a: float
    t_b: float
    SST: float
    SSR: float
    SSE: float
    F: float
    F_crit: float
    R2: float

    def as_dict(self):
        return asdict(self)


def fit(x, y, alpha=0.05) -> Regression:
    x, y = np.asarray(x, float), np.asarray(y, float)
    N = len(x)
    xm, ym = x.mean(), y.mean()
    Sx = np.sqrt(((x - xm) ** 2).sum() / N)
    Sy = np.sqrt(((y - ym) ** 2).sum() / N)
    r = ((x * y).sum() - N * xm * ym) / (N * Sx * Sy)
    v = N - 2
    t_r = r * np.sqrt(v) / np.sqrt(1 - r ** 2)
    t_crit = stats.t.ppf(1 - alpha / 2, v)
    b = r * Sy / Sx
    a = ym - b * xm
    e = y - (a + b * x)
    SSE = (e ** 2).sum()
    Se2 = SSE / v
    S_b = np.sqrt(Se2 / (N * Sx ** 2))
    S_a = np.sqrt(Se2) * np.sqrt(1 / N + xm ** 2 / (N * Sx ** 2))
    SST = ((y - ym) ** 2).sum()
    SSR = SST - SSE
    F = SSR / (SSE / v)
    return Regression(N, xm, ym, Sx, Sy, r, t_r, t_crit, 2 * stats.t.sf(abs(t_r), v), a, b,
                      np.sqrt(Se2), S_a, S_b, a / S_a, b / S_b, SST, SSR, SSE, F,
                      stats.f.ppf(1 - alpha, 1, v), SSR / SST)


def confidence_limits(R: Regression, x0):
    """Half-widths of the (1 - alpha) bands: mean response mu_Y|x and a single estimate."""
    x0 = np.asarray(x0, float)
    k = (x0 - R.x_mean) ** 2 / (R.N * R.S_x ** 2)
    half_mean = R.t_crit * R.S_e * np.sqrt(1 / R.N + k)
    half_single = R.t_crit * R.S_e * np.sqrt(1 + 1 / R.N + k)
    return R.a + R.b * x0, half_mean, half_single
