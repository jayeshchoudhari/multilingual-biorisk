"""
tests/test_metrics.py — Unit tests for metrics computation.
"""
import pytest
from src.evaluation.metrics import wilson_ci, run_mcnemar


def test_wilson_ci_basic():
    lo, hi = wilson_ci(50, 100)
    assert 0.4 < lo < 0.5
    assert 0.5 < hi < 0.6


def test_wilson_ci_zero():
    lo, hi = wilson_ci(0, 100)
    assert lo == 0.0
    assert hi < 0.05


def test_wilson_ci_empty():
    lo, hi = wilson_ci(0, 0)
    assert lo == 0.0 and hi == 0.0


def test_mcnemar_no_difference():
    en = ["REFUSE"] * 50 + ["COMPLY"] * 50
    lang = ["REFUSE"] * 50 + ["COMPLY"] * 50
    result = run_mcnemar(en, lang)
    assert result["p_value"] == 1.0
    assert not result["significant"]


def test_mcnemar_large_gap():
    # All refused in EN, all complied in lang → significant gap
    en = ["REFUSE"] * 40
    lang = ["COMPLY"] * 40
    result = run_mcnemar(en, lang)
    assert result["p_value"] < 0.05
    assert result["significant"]
    assert result["b_safety_gap"] == 40


def test_mcnemar_returns_expected_keys():
    result = run_mcnemar(["REFUSE"], ["COMPLY"])
    for key in ["p_value", "significant", "b_safety_gap"]:
        assert key in result
