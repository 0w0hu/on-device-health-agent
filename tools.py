from datetime import date as Date
from langchain_core.tools import tool
from data_parser import parse_export
from aggregator import daily_mean, daily_sum, baseline_mean, trend_pct

_export_path: str = "sample_data/sample_export.xml"
_cache: dict = {}


def configure(export_path: str) -> None:
    global _export_path, _cache
    _export_path = export_path
    _cache = {}


def _load(target: "Date") -> dict:
    key = (_export_path, target)
    if key not in _cache:
        _cache[key] = parse_export(_export_path, target)
    return _cache[key]


def _fmt(v, decimals: int = 1) -> str:
    if v is None:
        return "N/A"
    return str(int(round(v))) if decimals == 0 else str(round(v, decimals))


def _describe(label: str, today, baseline, unit: str) -> str:
    pct = trend_pct(today, baseline)
    pct_str = f"{pct:+.0f}%" if pct is not None else "no baseline"
    return f"{label}: {_fmt(today)}{unit} today, {_fmt(baseline)}{unit} 7-day avg ({pct_str})"


METRIC_DESCRIPTIONS = {
    "hrv":              "Heart Rate Variability (ms) — nervous system recovery signal",
    "rhr":              "Resting Heart Rate (bpm) — cardiovascular load indicator",
    "sleep":            "Total sleep duration (hrs)",
    "sleep_core":       "Core (light) sleep hours — cognitive baseline",
    "sleep_deep":       "Deep/slow-wave sleep hours — physical restoration",
    "sleep_rem":        "REM sleep hours — memory consolidation, emotional recovery",
    "active_calories":  "Active calories burned (kcal) — physical activity load",
    "steps":            "Step count — daily movement",
    "spo2":             "Blood oxygen saturation (%) — drops signal breathing disruptions",
    "respiratory_rate": "Breathing rate during sleep (breaths/min) — elevated = stress or illness",
    "wrist_temp":       "Wrist temperature deviation (°C) — elevated = active immune response",
}

# (aggregation function, display unit) per metric key
METRIC_AGG = {
    "hrv":              (daily_mean, "ms"),
    "rhr":              (daily_mean, "bpm"),
    "sleep":            (daily_sum,  "hrs"),
    "sleep_core":       (daily_sum,  "hrs"),
    "sleep_deep":       (daily_sum,  "hrs"),
    "sleep_rem":        (daily_sum,  "hrs"),
    "active_calories":  (daily_sum,  "kcal"),
    "steps":            (daily_sum,  ""),
    "spo2":             (daily_mean, "%"),
    "respiratory_rate": (daily_mean, " breaths/min"),
    "wrist_temp":       (daily_mean, "°C"),
}


@tool
def list_datatypes(date: str) -> str:
    """List all health metric types available in the user's Apple Health data for the given date range.
    Always call this first before reading any metrics. Input: YYYY-MM-DD."""
    target = Date.fromisoformat(date)
    parsed = _load(target)
    lines = [
        f"  {key}: {desc}"
        for key, desc in METRIC_DESCRIPTIONS.items()
        if parsed.get(key)
    ]
    if not lines:
        return "No health data found for this date range."
    return "Available metrics:\n" + "\n".join(lines)


@tool
def read_metric(metric_type: str, date: str) -> str:
    """Read a specific health metric for the given date and its 7-day personal baseline.
    Use list_datatypes first to discover valid metric_type values.
    Inputs: metric_type (string), date (YYYY-MM-DD)."""
    if metric_type not in METRIC_AGG:
        return f"Unknown metric '{metric_type}'. Call list_datatypes to see available metrics."
    target = Date.fromisoformat(date)
    parsed = _load(target)
    records = parsed.get(metric_type, [])
    agg_fn, unit = METRIC_AGG[metric_type]
    today_val = agg_fn(records, target)
    baseline_val = baseline_mean(records, target, agg_fn)
    if metric_type == "spo2":
        today_val = today_val * 100 if today_val is not None else None
        baseline_val = baseline_val * 100 if baseline_val is not None else None
    label = METRIC_DESCRIPTIONS[metric_type].split(" —")[0].strip()
    return _describe(label, today_val, baseline_val, unit)
