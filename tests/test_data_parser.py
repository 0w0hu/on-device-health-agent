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
  <Record type="HKQuantityTypeIdentifierOxygenSaturation"
          sourceName="Apple Watch" unit="%"
          startDate="2026-05-29 03:00:00 +0800"
          endDate="2026-05-29 03:00:00 +0800"
          value="0.971"/>
  <Record type="HKQuantityTypeIdentifierRespiratoryRate"
          sourceName="Apple Watch" unit="count/min"
          startDate="2026-05-29 03:00:00 +0800"
          endDate="2026-05-29 03:00:00 +0800"
          value="15.8"/>
  <Record type="HKQuantityTypeIdentifierAppleSleepingWristTemperature"
          sourceName="Apple Watch" unit="degC"
          startDate="2026-05-29 03:00:00 +0800"
          endDate="2026-05-29 03:00:00 +0800"
          value="0.6"/>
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


def test_returns_all_metric_keys(xml_file):
    result = parse_export(xml_file, TARGET)
    assert set(result.keys()) == {"hrv", "rhr", "sleep", "sleep_core", "sleep_deep", "sleep_rem",
                                   "active_calories", "steps", "spo2", "respiratory_rate", "wrist_temp"}


STAGED_SLEEP_XML = """<?xml version="1.0" encoding="UTF-8"?>
<HealthData locale="en_US">
  <Record type="HKCategoryTypeIdentifierSleepAnalysis"
          sourceName="Apple Watch" value="HKCategoryValueSleepAnalysisAsleepCore"
          startDate="2026-05-28 23:00:00 +0800" endDate="2026-05-29 03:00:00 +0800"/>
  <Record type="HKCategoryTypeIdentifierSleepAnalysis"
          sourceName="Apple Watch" value="HKCategoryValueSleepAnalysisAsleepDeep"
          startDate="2026-05-29 03:00:00 +0800" endDate="2026-05-29 05:00:00 +0800"/>
  <Record type="HKCategoryTypeIdentifierSleepAnalysis"
          sourceName="Apple Watch" value="HKCategoryValueSleepAnalysisAsleepREM"
          startDate="2026-05-29 05:00:00 +0800" endDate="2026-05-29 07:00:00 +0800"/>
</HealthData>"""


@pytest.fixture
def staged_xml_file(tmp_path):
    f = tmp_path / "staged.xml"
    f.write_text(STAGED_SLEEP_XML, encoding="utf-8")
    return str(f)


def test_sleep_stages_sum_to_total(staged_xml_file):
    result = parse_export(staged_xml_file, TARGET)
    total = sum(r["value"] for r in result["sleep"])
    core = sum(r["value"] for r in result["sleep_core"])
    deep = sum(r["value"] for r in result["sleep_deep"])
    rem = sum(r["value"] for r in result["sleep_rem"])
    assert total == pytest.approx(core + deep + rem)
    assert total == pytest.approx(8.0)


def test_sleep_core_hours(staged_xml_file):
    result = parse_export(staged_xml_file, TARGET)
    assert sum(r["value"] for r in result["sleep_core"]) == pytest.approx(4.0)


def test_sleep_deep_hours(staged_xml_file):
    result = parse_export(staged_xml_file, TARGET)
    assert sum(r["value"] for r in result["sleep_deep"]) == pytest.approx(2.0)


def test_sleep_rem_hours(staged_xml_file):
    result = parse_export(staged_xml_file, TARGET)
    assert sum(r["value"] for r in result["sleep_rem"]) == pytest.approx(2.0)


def test_unspecified_sleep_not_in_stages(xml_file):
    result = parse_export(xml_file, TARGET)
    # MINIMAL_XML has AsleepUnspecified — goes to sleep total but not any stage bucket
    assert len(result["sleep"]) == 1
    assert len(result["sleep_rem"]) == 0
    assert len(result["sleep_deep"]) == 0
    assert len(result["sleep_core"]) == 0


def test_parses_spo2(xml_file):
    result = parse_export(xml_file, TARGET)
    assert len(result["spo2"]) == 1
    assert result["spo2"][0]["value"] == pytest.approx(0.971)
    assert result["spo2"][0]["date"] == TARGET


def test_parses_respiratory_rate(xml_file):
    result = parse_export(xml_file, TARGET)
    assert len(result["respiratory_rate"]) == 1
    assert result["respiratory_rate"][0]["value"] == pytest.approx(15.8)


def test_parses_wrist_temp(xml_file):
    result = parse_export(xml_file, TARGET)
    assert len(result["wrist_temp"]) == 1
    assert result["wrist_temp"][0]["value"] == pytest.approx(0.6)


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
