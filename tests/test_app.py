import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from streamlit.testing.v1 import AppTest

APP = str(ROOT / "app.py")


def metrics(at):
    return {m.label: m.value for m in at.metric}


def fresh(seed=123):
    at = AppTest.from_file(APP, default_timeout=120)
    at.session_state.seed = seed
    return at.run()


def test_app_runs_with_defaults():
    at = fresh()
    assert not at.exception
    m = metrics(at)
    assert m["True alpha of a skilled fund"] == "2.1%"
    assert m["Standard error of estimated alpha"] == "2.21%"  # 7% / sqrt(10)
    assert m["Years until skill is clearly visible"] == "44"
    assert m["Chance a skilled fund looks skilled now"] == "15%"
    assert 5 <= int(m["Funds that look skilled (t-stat above 2)"]) <= 60


def test_reveal_adds_the_truth_column():
    at = fresh()
    assert "Truly skilled?" not in at.dataframe[0].value.columns
    at.checkbox(key="reveal").check().run()
    assert not at.exception
    assert "Truly skilled?" in at.dataframe[0].value.columns


def test_zero_skill_never_detectable():
    at = fresh()
    ir = [s for s in at.slider if s.label.startswith("Information ratio")][0]
    ir.set_value(0.0).run()
    assert not at.exception
    m = metrics(at)
    assert m["Years until skill is clearly visible"] == "never"
    assert m["True alpha of a skilled fund"] == "0.0%"


def test_more_years_shrink_the_standard_error():
    at = fresh()
    [s for s in at.slider if s.label == "Years of history"][0].set_value(40).run()
    assert metrics(at)["Standard error of estimated alpha"] == "1.11%"
