import xml.etree.ElementTree as ET
from datetime import datetime, date, timedelta

METRIC_TYPES = {
    "hrv": "HKQuantityTypeIdentifierHeartRateVariabilitySDNN",
    "rhr": "HKQuantityTypeIdentifierRestingHeartRate",
    "sleep": "HKCategoryTypeIdentifierSleepAnalysis",
    "active_calories": "HKQuantityTypeIdentifierActiveEnergyBurned",
    "steps": "HKQuantityTypeIdentifierStepCount",
}

SLEEP_ASLEEP_VALUES = {
    "HKCategoryValueSleepAnalysisAsleepUnspecified",
    "HKCategoryValueSleepAnalysisAsleepCore",
    "HKCategoryValueSleepAnalysisAsleepDeep",
    "HKCategoryValueSleepAnalysisAsleepREM",
}

_TYPE_TO_KEY = {v: k for k, v in METRIC_TYPES.items()}


def _parse_date(date_str: str) -> date:
    return datetime.strptime(date_str[:10], "%Y-%m-%d").date()


def _parse_dt(date_str: str) -> datetime:
    return datetime.strptime(date_str[:19], "%Y-%m-%d %H:%M:%S")


def parse_export(xml_path: str, target_date: date, days_back: int = 7) -> dict:
    """
    Parse Apple Health export XML.

    Returns dict with keys: hrv, rhr, sleep, active_calories, steps.
    Each value is a list of {date, value} dicts covering target_date
    and the days_back days prior to it.
    """
    start_date = target_date - timedelta(days=days_back)
    records: dict = {key: [] for key in METRIC_TYPES}

    tree = ET.parse(xml_path)  # raises FileNotFoundError if path is wrong
    root = tree.getroot()

    for record in root.findall("Record"):
        rec_type = record.get("type", "")
        if rec_type not in _TYPE_TO_KEY:
            continue

        key = _TYPE_TO_KEY[rec_type]

        try:
            if key == "sleep":
                value_str = record.get("value", "")
                if value_str not in SLEEP_ASLEEP_VALUES:
                    continue
                end_str = record.get("endDate", "")
                start_str = record.get("startDate", "")
                rec_date = _parse_date(end_str)
                hours = (_parse_dt(end_str) - _parse_dt(start_str)).total_seconds() / 3600
                if hours <= 0:
                    continue
                value = hours
            else:
                start_str = record.get("startDate", "")
                rec_date = _parse_date(start_str)
                raw = record.get("value")
                if raw is None:
                    continue
                value = float(raw)
        except (TypeError, ValueError):
            continue

        if start_date <= rec_date <= target_date:
            records[key].append({"date": rec_date, "value": value})

    return records
