import pytest
from datetime import date
from tools import list_datatypes, read_metric, configure, METRIC_DESCRIPTIONS

SAMPLE_XML = """<?xml version="1.0" encoding="UTF-8"?>
<HealthData locale="en_US">
  <Record type="HKQuantityTypeIdentifierHeartRateVariabilitySDNN"
          sourceName="Apple Watch" unit="ms"
          startDate="2026-05-29 07:30:00 +0800"
          endDate="2026-05-29 07:30:00 +0800"
          value="45.2"/>
  <Record type="HKCategoryTypeIdentifierSleepAnalysis"
          sourceName="Apple Watch"
          value="HKCategoryValueSleepAnalysisAsleepREM"
          startDate="2026-05-29 05:00:00 +0800"
          endDate="2026-05-29 07:00:00 +0800"/>
  <Record type="HKQuantityTypeIdentifierOxygenSaturation"
          sourceName="Apple Watch" unit="%"
          startDate="2026-05-29 03:00:00 +0800"
          endDate="2026-05-29 03:00:00 +0800"
          value="0.971"/>
</HealthData>"""


@pytest.fixture
def xml_file(tmp_path):
    f = tmp_path / "export.xml"
    f.write_text(SAMPLE_XML, encoding="utf-8")
    configure(str(f))
    return str(f)


# --- list_datatypes ---

def test_list_datatypes_returns_available_metrics(xml_file):
    result = list_datatypes.invoke({"date": "2026-05-29"})
    assert "hrv" in result
    assert "sleep_rem" in result
    assert "spo2" in result


def test_list_datatypes_excludes_missing_metrics(xml_file):
    result = list_datatypes.invoke({"date": "2026-05-29"})
    assert "steps" not in result
    assert "rhr" not in result


def test_list_datatypes_no_data_message(tmp_path):
    empty = tmp_path / "empty.xml"
    empty.write_text('<?xml version="1.0"?><HealthData locale="en_US"></HealthData>', encoding="utf-8")
    configure(str(empty))
    result = list_datatypes.invoke({"date": "2026-05-29"})
    assert "No health data" in result


def test_list_datatypes_includes_descriptions(xml_file):
    result = list_datatypes.invoke({"date": "2026-05-29"})
    assert "nervous system recovery" in result
    assert "REM sleep" in result


# --- read_metric ---

def test_read_metric_hrv(xml_file):
    result = read_metric.invoke({"metric_type": "hrv", "date": "2026-05-29"})
    assert "45.2" in result
    assert "ms" in result


def test_read_metric_spo2_converts_to_percentage(xml_file):
    result = read_metric.invoke({"metric_type": "spo2", "date": "2026-05-29"})
    assert "97.1" in result
    assert "%" in result


def test_read_metric_sleep_rem(xml_file):
    result = read_metric.invoke({"metric_type": "sleep_rem", "date": "2026-05-29"})
    assert "2.0" in result
    assert "hrs" in result


def test_read_metric_unknown_type_returns_error(xml_file):
    result = read_metric.invoke({"metric_type": "blood_glucose", "date": "2026-05-29"})
    assert "Unknown metric" in result
    assert "list_datatypes" in result


def test_read_metric_no_data_shows_na(xml_file):
    result = read_metric.invoke({"metric_type": "steps", "date": "2026-05-29"})
    assert "N/A" in result


# --- METRIC_DESCRIPTIONS coverage ---

def test_all_metric_agg_keys_have_descriptions():
    from tools import METRIC_AGG
    assert set(METRIC_AGG.keys()) == set(METRIC_DESCRIPTIONS.keys())
