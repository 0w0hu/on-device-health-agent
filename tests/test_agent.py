import pytest
from unittest.mock import patch, MagicMock
from agent import analyze, HealthInsight

SAMPLE_SUMMARY = {
    "date": "2026-05-29",
    "hrv_today": 44.0,
    "hrv_baseline": 50.0,
    "hrv_change": -12.0,
    "rhr_today": 63.0,
    "rhr_baseline": 59.0,
    "sleep_hours": 6.0,
    "active_calories": 200,
    "calories_baseline": 400,
    "steps": 4000,
    "steps_baseline": 8000,
}

MOCK_INSIGHT = HealthInsight(
    recovery_score=45,
    recovery_level="low",
    hrv_signal="HRV is 12% below your 7-day average, indicating elevated stress or fatigue",
    sleep_quality="fair",
    recommended_intensity="light",
    flags=["HRV 12% below baseline", "RHR elevated by 7%", "Sleep 1.5h below typical"],
    summary="Low HRV, elevated resting HR, and short sleep point to insufficient recovery. Avoid hard training today.",
    one_recommendation="Take a 20-minute walk and prioritise 8 hours of sleep tonight.",
)


def test_analyze_returns_health_insight():
    with patch("agent.build_chain") as mock_builder:
        mock_chain = MagicMock()
        mock_chain.invoke.return_value = MOCK_INSIGHT
        mock_builder.return_value = mock_chain

        result = analyze(SAMPLE_SUMMARY)

        assert isinstance(result, HealthInsight)
        assert result.recovery_score == 45
        assert result.recovery_level == "low"
        assert result.recommended_intensity == "light"


def test_analyze_replaces_none_with_na():
    summary_with_none = {**SAMPLE_SUMMARY, "hrv_today": None, "hrv_change": None}

    with patch("agent.build_chain") as mock_builder:
        mock_chain = MagicMock()
        mock_chain.invoke.return_value = MOCK_INSIGHT
        mock_builder.return_value = mock_chain

        analyze(summary_with_none)

        call_kwargs = mock_chain.invoke.call_args[0][0]
        assert call_kwargs["hrv_today"] == "N/A"
        assert call_kwargs["hrv_change"] == "N/A"


def test_health_insight_schema_validation():
    # Pydantic should reject invalid recovery_level
    with pytest.raises(Exception):
        HealthInsight(
            recovery_score=50,
            recovery_level="excellent",  # not a valid Literal
            hrv_signal="normal",
            sleep_quality="good",
            recommended_intensity="moderate",
            flags=[],
            summary="OK",
            one_recommendation="Go for a run",
        )
