import pytest
from datetime import date
from data_parser import parse_export

MINIMAL_XML = """<?xml version="1.0" encoding="UTF-8"?>
<HealthData locale="en_US">
  <Record type="HKQuantityTypeIdentifierHeartRateVariabilitySDNN"
          sourceName="Apple Watch" unit="ms"
          startDate="2026-05-29 07:30:00 +0800"
          endDate="2026-05-29 07:30:00 +0800"
          value="45.2"/>
  <Record type="HKQuantityTypeIdentifierRestingHeartRate"
          sourceName="Apple Watch" unit="count/min"
          startDate="2026-05-29 06:00:00 +0800"
          endDate="2026-05-29 06:00:00 +0800"
          value="58"/>
  <Record type="HKCategoryTypeIdentifierSleepAnalysis"
          sourceName="Apple Watch"
          value="HKCategoryValueSleepAnalysisAsleepUnspecified"
          startDate="2026-05-28 23:00:00 +0800"
          endDate="2026-05-29 07:00:00 +0800"/>
  <Record type="HKCategoryTypeIdentifierSleepAnalysis"
          sourceName="Apple Watch"
          value="HKCategoryValueSleepAnalysisInBed"
          startDate="2026-05-28 22:30:00 +0800"
          endDate="2026-05-29 07:15:00 +0800"/>
  <Record type="HKQuantityTypeIdentifierActiveEnergyBurned"
          sourceName="Apple Watch" unit="Cal"
          startDate="2026-05-29 08:00:00 +0800"
          endDate="2026-05-29 09:00:00 +0800"
          value="350"/>
  <Record type="HKQuantityTypeIdentifierStepCount"
          sourceName="Apple Watch" unit="count"
          startDate="2026-05-29 08:00:00 +0800"
          endDate="2026-05-29 09:00:00 +0800"
          value="5000"/>
</HealthData>"""

TARGET = date(2026, 5, 29)


@pytest.fixture
def xml_file(tmp_path):
    f = tmp_path / "export.xml"
    f.write_text(MINIMAL_XML, encoding="utf-8")
    return str(f)


def test_parses_hrv(xml_file):
    result = parse_export(xml_file, TARGET)
    assert len(result["hrv"]) == 1
    assert result["hrv"][0]["value"] == pytest.approx(45.2)
    assert result["hrv"][0]["date"] == TARGET


def test_parses_rhr(xml_file):
    result = parse_export(xml_file, TARGET)
    assert len(result["rhr"]) == 1
    assert result["rhr"][0]["value"] == pytest.approx(58.0)


def test_parses_sleep_asleep_only(xml_file):
    # InBed record must be excluded; only Asleep* records count
    result = parse_export(xml_file, TARGET)
    assert len(result["sleep"]) == 1
    assert result["sleep"][0]["value"] == pytest.approx(8.0)  # 23:00 -> 07:00 = 8h


def test_sleep_attributed_to_wake_date(xml_file):
    # Sleep spans 2026-05-28 -> 2026-05-29; must be attributed to 2026-05-29 (endDate)
    result = parse_export(xml_file, TARGET)
    assert result["sleep"][0]["date"] == TARGET


def test_parses_active_calories(xml_file):
    result = parse_export(xml_file, TARGET)
    assert result["active_calories"][0]["value"] == pytest.approx(350.0)


def test_parses_steps(xml_file):
    result = parse_export(xml_file, TARGET)
    assert result["steps"][0]["value"] == pytest.approx(5000.0)


def test_filters_records_outside_date_range(xml_file):
    # Request a date 30 days before the records — nothing should match
    result = parse_export(xml_file, date(2026, 4, 29))
    assert all(len(v) == 0 for v in result.values())


def test_file_not_found():
    with pytest.raises(FileNotFoundError):
        parse_export("does_not_exist.xml", TARGET)


def test_returns_all_five_metric_keys(xml_file):
    result = parse_export(xml_file, TARGET)
    assert set(result.keys()) == {"hrv", "rhr", "sleep", "active_calories", "steps"}


def test_skips_malformed_record(tmp_path):
    # A record missing endDate should be skipped, not crash
    xml = """<?xml version="1.0" encoding="UTF-8"?>
<HealthData locale="en_US">
  <Record type="HKQuantityTypeIdentifierHeartRateVariabilitySDNN"
          sourceName="Apple Watch" unit="ms"
          startDate="2026-05-29 07:30:00 +0800"
          endDate="2026-05-29 07:30:00 +0800"
          value="45.2"/>
  <Record type="HKQuantityTypeIdentifierHeartRateVariabilitySDNN"
          sourceName="Apple Watch" unit="ms"
          value="99.9"/>
</HealthData>"""
    f = tmp_path / "export.xml"
    f.write_text(xml, encoding="utf-8")
    result = parse_export(str(f), date(2026, 5, 29))
    # Only the valid record should be present; malformed one silently skipped
    assert len(result["hrv"]) == 1
    assert result["hrv"][0]["value"] == pytest.approx(45.2)
