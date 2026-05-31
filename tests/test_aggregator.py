import pytest
from datetime import date, timedelta
from aggregator import daily_mean, daily_sum, baseline_mean, trend_pct, build_summary

TARGET = date(2026, 5, 29)


def _records(d: date, value: float) -> list:
    return [{"date": d, "value": value}]


def _week_records(target: date, value: float) -> list:
    return [{"date": target - timedelta(days=i), "value": value} for i in range(1, 8)]


# --- daily_mean ---

def test_daily_mean_single():
    assert daily_mean(_records(TARGET, 45.0), TARGET) == pytest.approx(45.0)


def test_daily_mean_averages_multiple():
    records = [{"date": TARGET, "value": 40.0}, {"date": TARGET, "value": 50.0}]
    assert daily_mean(records, TARGET) == pytest.approx(45.0)


def test_daily_mean_empty_returns_none():
    assert daily_mean([], TARGET) is None


def test_daily_mean_ignores_other_dates():
    records = _records(TARGET - timedelta(days=1), 99.0)
    assert daily_mean(records, TARGET) is None


# --- daily_sum ---

def test_daily_sum_adds_values():
    records = [{"date": TARGET, "value": 300.0}, {"date": TARGET, "value": 150.0}]
    assert daily_sum(records, TARGET) == pytest.approx(450.0)


def test_daily_sum_empty_returns_none():
    assert daily_sum([], TARGET) is None


# --- baseline_mean ---

def test_baseline_mean_averages_prior_days():
    records = _week_records(TARGET, 50.0)
    assert baseline_mean(records, TARGET, daily_mean) == pytest.approx(50.0)


def test_baseline_excludes_target_date():
    records = [{"date": TARGET, "value": 999.0}, *_week_records(TARGET, 50.0)]
    assert baseline_mean(records, TARGET, daily_mean) == pytest.approx(50.0)


def test_baseline_returns_none_when_no_prior_data():
    assert baseline_mean([], TARGET, daily_mean) is None


# --- trend_pct ---

def test_trend_pct_positive():
    assert trend_pct(55.0, 50.0) == pytest.approx(10.0)


def test_trend_pct_negative():
    assert trend_pct(45.0, 50.0) == pytest.approx(-10.0)


def test_trend_pct_none_today():
    assert trend_pct(None, 50.0) is None


def test_trend_pct_none_baseline():
    assert trend_pct(50.0, None) is None


def test_trend_pct_zero_baseline():
    assert trend_pct(50.0, 0.0) is None


def test_trend_pct_zero_change():
    assert trend_pct(50.0, 50.0) == pytest.approx(0.0)


# --- build_summary ---

def test_build_summary_returns_all_keys():
    parsed = {
        "hrv": [{"date": TARGET, "value": 44.0}, *_week_records(TARGET, 50.0)],
        "rhr": [{"date": TARGET, "value": 63.0}, *_week_records(TARGET, 59.0)],
        "sleep": [{"date": TARGET, "value": 6.0}, *_week_records(TARGET, 7.5)],
        "active_calories": [{"date": TARGET, "value": 200.0}, *_week_records(TARGET, 400.0)],
        "steps": [{"date": TARGET, "value": 4000.0}, *_week_records(TARGET, 8000.0)],
    }
    summary = build_summary(parsed, TARGET)
    expected_keys = {
        "date", "hrv_today", "hrv_baseline", "hrv_change",
        "rhr_today", "rhr_baseline", "sleep_hours",
        "active_calories", "calories_baseline", "steps", "steps_baseline",
    }
    assert set(summary.keys()) == expected_keys


def test_build_summary_values():
    parsed = {
        "hrv": [{"date": TARGET, "value": 44.0}, *_week_records(TARGET, 50.0)],
        "rhr": [{"date": TARGET, "value": 63.0}, *_week_records(TARGET, 59.0)],
        "sleep": [{"date": TARGET, "value": 6.0}, *_week_records(TARGET, 7.5)],
        "active_calories": [{"date": TARGET, "value": 200.0}, *_week_records(TARGET, 400.0)],
        "steps": [{"date": TARGET, "value": 4000.0}, *_week_records(TARGET, 8000.0)],
    }
    summary = build_summary(parsed, TARGET)
    assert summary["date"] == "2026-05-29"
    assert summary["hrv_today"] == 44.0
    assert summary["hrv_baseline"] == 50.0
    assert summary["hrv_change"] == pytest.approx(-12.0)
    assert summary["sleep_hours"] == 6.0
    assert summary["active_calories"] == 200
    assert summary["steps"] == 4000
    assert isinstance(summary["steps"], int)
    assert isinstance(summary["active_calories"], int)


def test_build_summary_none_when_metric_missing():
    parsed = {k: [] for k in ["hrv", "rhr", "sleep", "active_calories", "steps"]}
    summary = build_summary(parsed, TARGET)
    assert summary["hrv_today"] is None
    assert summary["hrv_change"] is None
