from datetime import date, timedelta
from typing import Optional, Callable


def _day_values(records: list, d: date) -> list:
    return [r["value"] for r in records if r["date"] == d]


def daily_mean(records: list, d: date) -> Optional[float]:
    vals = _day_values(records, d)
    return sum(vals) / len(vals) if vals else None


def daily_sum(records: list, d: date) -> Optional[float]:
    vals = _day_values(records, d)
    return sum(vals) if vals else None


def baseline_mean(
    records: list,
    target: date,
    agg_fn: Callable,
    days: int = 7,
) -> Optional[float]:
    """Mean of agg_fn applied to each of the `days` days prior to target."""
    daily_vals = [
        agg_fn(records, target - timedelta(days=i))
        for i in range(1, days + 1)
    ]
    valid = [v for v in daily_vals if v is not None]
    return sum(valid) / len(valid) if valid else None


def trend_pct(today: Optional[float], baseline: Optional[float]) -> Optional[float]:
    if today is None or baseline is None or baseline == 0:
        return None
    return round(((today - baseline) / baseline) * 100, 1)


def _fmt(v: Optional[float], decimals: int = 1):
    if v is None:
        return None
    rounded = round(v, decimals)
    return int(rounded) if decimals == 0 else rounded


def build_summary(parsed: dict, target_date: date) -> dict:
    hrv = daily_mean(parsed["hrv"], target_date)
    rhr = daily_mean(parsed["rhr"], target_date)
    sleep = daily_sum(parsed["sleep"], target_date)
    calories = daily_sum(parsed["active_calories"], target_date)
    steps = daily_sum(parsed["steps"], target_date)

    hrv_bl = baseline_mean(parsed["hrv"], target_date, daily_mean)
    rhr_bl = baseline_mean(parsed["rhr"], target_date, daily_mean)
    cal_bl = baseline_mean(parsed["active_calories"], target_date, daily_sum)
    steps_bl = baseline_mean(parsed["steps"], target_date, daily_sum)

    return {
        "date": target_date.isoformat(),
        "hrv_today": _fmt(hrv),
        "hrv_baseline": _fmt(hrv_bl),
        "hrv_change": trend_pct(hrv, hrv_bl),
        "rhr_today": _fmt(rhr),
        "rhr_baseline": _fmt(rhr_bl),
        "sleep_hours": _fmt(sleep),
        "active_calories": _fmt(calories, 0),
        "calories_baseline": _fmt(cal_bl, 0),
        "steps": _fmt(steps, 0),
        "steps_baseline": _fmt(steps_bl, 0),
    }
