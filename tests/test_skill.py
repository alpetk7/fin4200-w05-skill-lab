import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pytest

from skill import (active_returns, draws, estimate_alpha, market_returns, planted_alpha, power, se_alpha, skilled_ids,
                   wealth, years_to_detect)


def test_planted_alpha_is_ir_times_te():
    assert planted_alpha(0.4, 0.05) == pytest.approx(0.02)


def test_years_to_detect_depends_only_on_ir():
    assert years_to_detect(0.4) == pytest.approx(25)
    assert years_to_detect(0.2) == pytest.approx(100)
    assert years_to_detect(0) == math.inf


def test_power_matches_formula():
    assert power(0.4, 10) == pytest.approx(0.2316, abs=1e-3)
    assert power(0.4, 40) == pytest.approx(0.7, abs=0.01)
    assert power(0.0, 10) == pytest.approx(0.0228, abs=1e-3)  # a zero-skill fund looks skilled 2.3% of the time


def test_se_alpha():
    assert se_alpha(0.05, 25) == pytest.approx(0.01)


def test_draws_are_reproducible_and_independent_of_sliders():
    a, b = draws(7), draws(7)
    assert all(np.array_equal(x, y) for x, y in zip(a, b))
    _, zf, order = a
    x1 = active_returns(zf, order, 1, 0.4, 0.05, 10)
    x2 = active_returns(zf, order, 1, 0.0, 0.05, 10)
    sk = skilled_ids(order, 1)[0]
    diff = x1 - x2
    assert diff[sk].mean() * 12 == pytest.approx(0.02)
    assert np.allclose(np.delete(diff, sk, axis=0), 0)  # only the skilled fund changes


def test_estimates_are_unbiased_and_se_is_right():
    _, zf, order = draws(11)
    act = active_returns(zf, order, 0, 0.0, 0.05, 40)
    a, se, t = estimate_alpha(act)
    assert abs(a.mean()) < 0.003
    assert se.mean() == pytest.approx(0.05 / math.sqrt(40), rel=0.03)
    assert 0.005 < (t > 2).mean() < 0.05  # about 2.3% of zero-skill funds look skilled


def test_skill_is_recovered_on_average():
    ests = []
    for s in range(200):
        _, zf, order = draws(s, n_funds=20)
        sk = skilled_ids(order, 1)
        a, _, _ = estimate_alpha(active_returns(zf, order, 1, 0.4, 0.05, 40))
        ests.append(a[sk[0]])
    assert np.mean(ests) == pytest.approx(0.02, abs=0.003)


def test_wealth_starts_at_one_and_matches_market_with_no_active_return():
    zm, zf, order = draws(3)
    r = market_returns(zm, 5)
    w_f, w_m = wealth(np.zeros((4, 60)), r)
    assert w_f[:, 0].tolist() == [1, 1, 1, 1] and w_m[0] == 1
    assert np.allclose(w_f, w_m)
