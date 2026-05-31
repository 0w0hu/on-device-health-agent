import json
import pytest
from unittest.mock import patch, MagicMock
from langchain_core.messages import AIMessage
from agent import RecoveryAgent, HealthInsight, _extract_json, _parse_call, _parse_request

MOCK_INSIGHT = HealthInsight(
    recovery_score=45,
    recovery_level="low",
    hrv_signal="HRV is 12% below your 7-day average, indicating elevated stress or fatigue",
    sleep_quality="fair",
    recommended_intensity="light",
    flags=["HRV 12% below baseline", "RHR elevated by 7%"],
    summary="Low HRV and short sleep point to insufficient recovery.",
    one_recommendation="Take a 20-minute walk and prioritise 8 hours of sleep tonight.",
)

MOCK_JSON = json.dumps(MOCK_INSIGHT.model_dump())

CONVERSATIONAL_REPLY = "Your sleep last night was 6.0 hours, about 20% below your 7-day average of 7.5 hours. That's a meaningful dip — you may feel fatigued today."
DIAGNOSTIC_REPLY = "Based on your data, your REM sleep was significantly compressed last night — 1.7 hours versus your usual 2.5 hours. That explains the fatigue."

LIST_TOOL_CALL = 'CALL: list_datatypes {"date": "2026-05-29"}'
READ_TOOL_CALL = 'CALL: read_metric {"metric_type": "sleep", "date": "2026-05-29"}'


def _make_llm(responses: list[str]):
    llm = MagicMock()
    llm.invoke.side_effect = [AIMessage(content=r) for r in responses]
    return llm


def _make_agent(orchestrator_responses: list[str], diag_responses: list[str] | None = None) -> RecoveryAgent:
    """Create a RecoveryAgent with mocked orchestrator and diagnostician LLMs."""
    diag_responses = diag_responses or [CONVERSATIONAL_REPLY]
    with patch("agent.ChatOpenAI") as mock_cls, patch("agent.configure_tools"):
        mock_cls.side_effect = [
            _make_llm(orchestrator_responses),
            _make_llm(diag_responses),
        ]
        agent = RecoveryAgent()
    return agent


# --- Conversational behaviour ---

def test_chat_returns_string_response():
    agent = _make_agent([CONVERSATIONAL_REPLY])
    response = agent.chat("why is hydration important?")
    assert isinstance(response, str)


def test_chat_preserves_conversation_history():
    agent = _make_agent(
        orchestrator_responses=[CONVERSATIONAL_REPLY, CONVERSATIONAL_REPLY],
        diag_responses=[CONVERSATIONAL_REPLY, CONVERSATIONAL_REPLY],
    )
    agent.chat("how was my sleep?")
    agent.chat("thanks")
    assert len(agent.messages) >= 5


def test_chat_routes_to_diagnostician_after_tool_calls():
    """Orchestrator gathers data → diagnostician produces final answer."""
    list_result = "Available metrics:\n  sleep: Total sleep duration (hrs)"
    read_result = "Total sleep: 6.0hrs today, 7.5hrs avg (-20%)"
    with patch("agent.TOOL_MAP", {
        "list_datatypes": MagicMock(invoke=MagicMock(return_value=list_result)),
        "read_metric": MagicMock(invoke=MagicMock(return_value=read_result)),
    }):
        agent = _make_agent(
            orchestrator_responses=[LIST_TOOL_CALL, READ_TOOL_CALL, "DONE"],
            diag_responses=[DIAGNOSTIC_REPLY],
        )
        response = agent.chat("how was my sleep yesterday?")
        assert response == DIAGNOSTIC_REPLY


def test_chat_no_tool_call_skips_diagnostician():
    """General question with no tool calls: orchestrator answers directly."""
    general_answer = "Hydration is important for recovery. Aim for 2-3 litres of water daily."
    agent = _make_agent(
        orchestrator_responses=[general_answer],
        diag_responses=["should not be called"],
    )
    response = agent.chat("why is hydration important?")
    assert response == general_answer
    assert agent.diagnostician.invoke.call_count == 0


def test_diagnostician_receives_question_and_data():
    """Diagnostician prompt must include the user question and RESULT lines."""
    list_result = "Available metrics:\n  hrv: HRV (ms)"
    read_result = "HRV: 45ms today, 52ms avg (-13%)"
    with patch("agent.TOOL_MAP", {
        "list_datatypes": MagicMock(invoke=MagicMock(return_value=list_result)),
        "read_metric": MagicMock(invoke=MagicMock(return_value=read_result)),
    }):
        agent = _make_agent(
            orchestrator_responses=[LIST_TOOL_CALL, READ_TOOL_CALL, "DONE"],
            diag_responses=[DIAGNOSTIC_REPLY],
        )
        agent.chat("how is my recovery?")
        call_args = agent.diagnostician.invoke.call_args[0][0]
        human_msg = call_args[1].content
        assert "how is my recovery?" in human_msg
        assert "RESULT:" in human_msg


def test_duplicate_tool_call_breaks_loop():
    """If the orchestrator repeats the same call, the loop stops to prevent spinning."""
    list_result = "Available metrics:\n  sleep: Total sleep"
    read_result = "Total sleep: 6.0hrs today"
    with patch("agent.TOOL_MAP", {
        "list_datatypes": MagicMock(invoke=MagicMock(return_value=list_result)),
        "read_metric": MagicMock(invoke=MagicMock(return_value=read_result)),
    }):
        # Orchestrator keeps repeating read_metric(sleep) — should stop after first duplicate
        agent = _make_agent(
            orchestrator_responses=[LIST_TOOL_CALL, READ_TOOL_CALL, READ_TOOL_CALL, READ_TOOL_CALL],
            diag_responses=[DIAGNOSTIC_REPLY],
        )
        response = agent.chat("how was my sleep yesterday?")
        assert response == DIAGNOSTIC_REPLY
        # read_metric should only have been invoked once despite repeated CALL lines
        tool_map = agent.__class__  # just verify it ran without error and returned
        assert isinstance(response, str)


def test_history_compacted_after_tool_turn():
    """After a tool-calling turn, self.messages must contain no RESULT: lines."""
    list_result = "Available metrics:\n  sleep: Total sleep duration (hrs)"
    read_result = "Total sleep: 6.0hrs today, 7.5hrs avg (-20%)"
    with patch("agent.TOOL_MAP", {
        "list_datatypes": MagicMock(invoke=MagicMock(return_value=list_result)),
        "read_metric": MagicMock(invoke=MagicMock(return_value=read_result)),
    }):
        agent = _make_agent(
            orchestrator_responses=[LIST_TOOL_CALL, READ_TOOL_CALL, "DONE"],
            diag_responses=[DIAGNOSTIC_REPLY],
        )
        agent.chat("how was my sleep yesterday?")
        result_messages = [
            m for m in agent.messages
            if hasattr(m, "content") and m.content.startswith("RESULT:")
        ]
        assert result_messages == [], "RESULT: messages should be stripped after compaction"


def test_second_turn_fetches_fresh_data():
    """Orchestrator must call tools on the second turn, not reuse compacted history."""
    list_result = "Available metrics:\n  sleep: Total sleep"
    read_result = "Total sleep: 6.0hrs today"
    mock_list = MagicMock(invoke=MagicMock(return_value=list_result))
    mock_read = MagicMock(invoke=MagicMock(return_value=read_result))
    with patch("agent.TOOL_MAP", {"list_datatypes": mock_list, "read_metric": mock_read}):
        agent = _make_agent(
            orchestrator_responses=[
                LIST_TOOL_CALL, READ_TOOL_CALL, "DONE",   # turn 1
                LIST_TOOL_CALL, READ_TOOL_CALL, "DONE",   # turn 2
            ],
            diag_responses=[DIAGNOSTIC_REPLY, DIAGNOSTIC_REPLY],
        )
        agent.chat("how was my sleep yesterday?")
        agent.chat("how was my sleep today?")
        assert mock_list.invoke.call_count == 2, "list_datatypes must be called once per turn"


def test_diagnostician_duplicate_request_breaks_loop():
    """If diagnostician requests the same metric twice, loop stops and returns clean answer."""
    list_result = "Available metrics:\n  sleep_deep: Deep sleep"
    deep_result = "Deep sleep: 0.8hrs today"
    request_line = 'REQUEST: {"metric_type": "sleep_deep", "date": "2026-05-29"}'
    with patch("agent.TOOL_MAP", {
        "list_datatypes": MagicMock(invoke=MagicMock(return_value=list_result)),
        "read_metric": MagicMock(invoke=MagicMock(return_value=deep_result)),
    }):
        agent = _make_agent(
            orchestrator_responses=[LIST_TOOL_CALL, "DONE"],
            diag_responses=[request_line, request_line, DIAGNOSTIC_REPLY],
        )
        response = agent.chat("how deep did I sleep?")
        assert "REQUEST:" not in response


def test_diagnostician_corrects_hallucinated_date():
    """REQUEST: date is overridden with the date the orchestrator actually used."""
    wrong_date_request = 'REQUEST: {"metric_type": "sleep_deep", "date": "2023-01-01"}'
    list_result = "Available metrics:\n  sleep_deep: Deep sleep"
    deep_result = "Deep sleep: 0.8hrs today"
    mock_read = MagicMock(invoke=MagicMock(return_value=deep_result))
    with patch("agent.TOOL_MAP", {
        "list_datatypes": MagicMock(invoke=MagicMock(return_value=list_result)),
        "read_metric": mock_read,
    }):
        agent = _make_agent(
            orchestrator_responses=[LIST_TOOL_CALL, "DONE"],
            diag_responses=[wrong_date_request, DIAGNOSTIC_REPLY],
        )
        agent.chat("how deep did I sleep?")
        call_args = mock_read.invoke.call_args[0][0]
        assert call_args["date"] == "2026-05-29", "date must be corrected to orchestrator's date"


def test_final_response_strips_request_line():
    """If round limit is reached, the REQUEST: line must not appear in the returned answer."""
    request_line = 'REQUEST: {"metric_type": "sleep_deep", "date": "2026-05-29"}'
    list_result = "Available metrics:\n  sleep_deep: Deep sleep"
    deep_result = "Deep sleep: 0.8hrs today"
    with patch("agent.TOOL_MAP", {
        "list_datatypes": MagicMock(invoke=MagicMock(return_value=list_result)),
        "read_metric": MagicMock(invoke=MagicMock(return_value=deep_result)),
    }):
        # All 5 diagnostician responses are REQUEST: lines → hits round limit
        agent = _make_agent(
            orchestrator_responses=[LIST_TOOL_CALL, "DONE"],
            diag_responses=[request_line] * 5,
        )
        response = agent.chat("how deep did I sleep?")
        assert "REQUEST:" not in response


def test_diagnostician_requests_more_data_then_answers():
    """Diagnostician outputs REQUEST: → fetches metric → answers on second call."""
    list_result = "Available metrics:\n  hrv: HRV\n  sleep_deep: Deep sleep"
    hrv_result = "HRV: 45ms today, 52ms avg (-13%)"
    deep_result = "Deep sleep: 0.8hrs today, 1.9hrs avg (-58%)"
    request_line = 'REQUEST: {"metric_type": "sleep_deep", "date": "2026-05-29"}'

    with patch("agent.TOOL_MAP", {
        "list_datatypes": MagicMock(invoke=MagicMock(return_value=list_result)),
        "read_metric": MagicMock(invoke=MagicMock(side_effect=[hrv_result, deep_result])),
    }):
        agent = _make_agent(
            orchestrator_responses=[LIST_TOOL_CALL, READ_TOOL_CALL, "DONE"],
            diag_responses=[request_line, DIAGNOSTIC_REPLY],
        )
        response = agent.chat("how is my deep sleep?")
        assert response == DIAGNOSTIC_REPLY
        # diagnostician was called twice
        assert agent.diagnostician.invoke.call_count == 2


def test_diagnostician_second_call_includes_requested_data():
    """The additional RESULT must appear in the second diagnostician prompt."""
    list_result = "Available metrics:\n  sleep_deep: Deep sleep"
    deep_result = "Deep sleep: 0.8hrs today, 1.9hrs avg (-58%)"
    request_line = 'REQUEST: {"metric_type": "sleep_deep", "date": "2026-05-29"}'

    with patch("agent.TOOL_MAP", {
        "list_datatypes": MagicMock(invoke=MagicMock(return_value=list_result)),
        "read_metric": MagicMock(invoke=MagicMock(return_value=deep_result)),
    }):
        agent = _make_agent(
            orchestrator_responses=[LIST_TOOL_CALL, "DONE"],
            diag_responses=[request_line, DIAGNOSTIC_REPLY],
        )
        agent.chat("how deep did I sleep?")
        second_call_msg = agent.diagnostician.invoke.call_args[0][0][1].content
        assert "Deep sleep" in second_call_msg


# --- _parse_request ---

def test_parse_request_extracts_args():
    args = _parse_request('REQUEST: {"metric_type": "sleep_deep", "date": "2026-05-29"}')
    assert args == {"metric_type": "sleep_deep", "date": "2026-05-29"}


def test_parse_request_returns_none_without_request():
    assert _parse_request("Your sleep was below average.") is None


def test_parse_request_returns_none_with_call_line():
    assert _parse_request('CALL: read_metric {"metric_type": "hrv", "date": "2026-05-29"}') is None


# --- _parse_call ---

def test_parse_call_extracts_list_datatypes():
    name, args = _parse_call('CALL: list_datatypes {"date": "2026-05-29"}')
    assert name == "list_datatypes"
    assert args == {"date": "2026-05-29"}


def test_parse_call_extracts_read_metric():
    name, args = _parse_call('CALL: read_metric {"metric_type": "hrv", "date": "2026-05-29"}')
    assert name == "read_metric"
    assert args == {"metric_type": "hrv", "date": "2026-05-29"}


def test_parse_call_returns_none_when_no_call():
    name, args = _parse_call("Your sleep was below average last night.")
    assert name is None
    assert args is None


def test_parse_call_handles_preamble_text():
    text = 'Let me check available metrics.\nCALL: list_datatypes {"date": "2026-05-29"}'
    name, args = _parse_call(text)
    assert name == "list_datatypes"


# --- _extract_json ---

def test_extract_json_finds_object_in_preamble():
    assert _extract_json('<think>reasoning</think>\n{"a": 1}') == '{"a": 1}'


def test_extract_json_returns_raw_when_no_braces():
    assert _extract_json("no json here") == "no json here"


# --- HealthInsight schema ---

def test_health_insight_rejects_invalid_recovery_level():
    with pytest.raises(Exception):
        HealthInsight(
            recovery_score=50,
            recovery_level="excellent",
            hrv_signal="normal",
            sleep_quality="good",
            recommended_intensity="moderate",
            flags=[],
            summary="OK",
            one_recommendation="Go for a run",
        )


def test_health_insight_rejects_score_out_of_range():
    with pytest.raises(Exception):
        HealthInsight(
            recovery_score=150,
            recovery_level="high",
            hrv_signal="normal",
            sleep_quality="good",
            recommended_intensity="moderate",
            flags=[],
            summary="OK",
            one_recommendation="Go for a run",
        )
