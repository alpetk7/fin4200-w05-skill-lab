"""Pure functions for the Skill or Luck Lab (no Streamlit): simulate monthly fund returns, plant skill, estimate alpha."""
from __future__ import annotations

import math

import numpy as np

N_FUNDS = 1000
MAX_YEARS = 40
MONTHS = MAX_YEARS * 12
MKT_RET = 0.08   # expected annual market return (shared by every fund)
MKT_VOL = 0.16   # annual market volatility


def draws(seed: int, n_funds: int = N_FUNDS, months: int = MONTHS):
    """Standard normal shocks: one market path, one firm-specific path per fund, and a random order that decides which funds are skilled.

    The shocks do not depend on any slider, so changing skill, tracking error or horizon re-uses the same simulated luck.
    """
    rng = np.random.default_rng(seed)
    z_mkt = rng.standard_normal(months)
    z_fund = rng.standard_normal((n_funds, months))
    order = rng.permutation(n_funds)
    return z_mkt, z_fund, order


def planted_alpha(ir: float, te: float) -> float:
    """True annual alpha of a skilled fund: information ratio x tracking error."""
    return ir * te


def skilled_ids(order: np.ndarray, k: int) -> np.ndarray:
    return np.sort(order[:k])


def active_returns(z_fund: np.ndarray, order: np.ndarray, k: int, ir: float, te: float, years: int) -> np.ndarray:
    """Monthly return of each fund in excess of the market (beta = 1): alpha/12 for skilled funds + firm-specific noise."""
    m = years * 12
    alpha = np.zeros(z_fund.shape[0])
    alpha[order[:k]] = planted_alpha(ir, te)
    return alpha[:, None] / 12 + te / math.sqrt(12) * z_fund[:, :m]


def estimate_alpha(active: np.ndarray):
    """Annualised estimated alpha, its standard error, and the t-statistic, for every fund."""
    m = active.shape[1]
    mean = active.mean(axis=1)
    se_month = active.std(axis=1, ddof=1) / math.sqrt(m)
    return 12 * mean, 12 * se_month, mean / se_month


def market_returns(z_mkt: np.ndarray, years: int) -> np.ndarray:
    m = years * 12
    return MKT_RET / 12 + MKT_VOL / math.sqrt(12) * z_mkt[:m]


def wealth(active: np.ndarray, r_mkt: np.ndarray):
    """Growth of $1 for every fund and for the market, with a leading column of 1.0 at month 0."""
    ones = np.ones((active.shape[0], 1))
    w_fund = np.hstack([ones, np.cumprod(1 + r_mkt[None, :] + active, axis=1)])
    w_mkt = np.concatenate([[1.0], np.cumprod(1 + r_mkt)])
    return w_fund, w_mkt


def norm_cdf(x: float) -> float:
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def years_to_detect(ir: float) -> float:
    """Years until a skilled fund's expected t-statistic reaches 2: (2 / IR)^2. Depends only on the information ratio."""
    return math.inf if ir <= 0 else (2 / ir) ** 2


def power(ir: float, years: float) -> float:
    """Chance that a skilled fund's estimated alpha has t > 2 after `years` (normal approximation)."""
    return 1 - norm_cdf(2 - ir * math.sqrt(years))


def se_alpha(te: float, years: float) -> float:
    """Standard error of the estimated annual alpha: tracking error / sqrt(years). More years help; more data points do not."""
    return te / math.sqrt(years)
