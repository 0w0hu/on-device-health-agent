import json
import re
from datetime import date, timedelta
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from pydantic import BaseModel, Field
from typing import Literal
from config import (
    MIMOE_BASE_URL, MIMOE_API_KEY, MODEL_NAME, TEMPERATURE,
    DIAGNOSTICIAN_BASE_URL, DIAGNOSTICIAN_API_KEY, DIAGNOSTICIAN_MODEL,
)
from tools import list_datatypes, read_metric, configure as configure_tools

# --- Orchestrator: collect data only, never answer ---

ORCHESTRATOR_SYSTEM = """/no_think
You are a data collection assistant. Your ONLY job is to gather health metrics.
Do NOT interpret results or answer — a specialist handles that.

Today is {today}. Yesterday was {yesterday}.

For EVERY new user question, follow these steps:
  1. Call list_datatypes first — always, even if you have seen data before.
  2. Call read_metric for ALL metrics relevant to the question.
     For each metric type, make a separate CALL. Do not skip any.
       sleep question  → sleep AND sleep_core AND sleep_deep AND sleep_rem AND spo2 AND hrv
       energy/fatigue  → hrv AND sleep AND sleep_rem AND spo2
       heart rate      → rhr AND hrv
       full recovery   → call every metric in the list_datatypes result
  3. Output exactly: DONE

To call a tool, output EXACTLY one line:
CALL: list_datatypes {{"date": "YYYY-MM-DD"}}
CALL: read_metric {{"metric_type": "...", "date": "YYYY-MM-DD"}}

Date rules:
  "yesterday" or "last night" → {yesterday}
  "today"                     → {today}
  "this week" / "lately" / "recently" → {yesterday}  (each metric already includes a 7-day baseline)
  Never call tools for multiple dates — one date per question is enough.

Never reuse data from earlier in the conversation. Always fetch fresh data.
Do NOT answer. Only call tools, then DONE."""

# --- Diagnostician: interpret collected data and answer ---

DIAGNOSTICIAN_SYSTEM = """/no_think
You are a health data interpreter. You have exactly two valid outputs:

  A) If relevant data is missing: output ONLY this line, nothing else —
     REQUEST: {"metric_type": "...", "date": "YYYY-MM-DD"}
     Use a metric_type listed in the available metrics (first RESULT).
     Request the single most important missing metric. The system fetches it automatically.

  B) If you have enough data: give the health assessment in plain language.

Rules:
  - NEVER ask the user if they want more data — request it automatically or answer.
  - NEVER say "I'll request that" or "Would you like me to check" — just output REQUEST:.
  - Only flag deviations greater than 10% from the user's 7-day baseline.
  - You are not a doctor — do not diagnose or prescribe medication."""

TOOLS = [list_datatypes, read_metric]
TOOL_MAP = {t.name: t for t in TOOLS}

_CALL_RE = re.compile(r'CALL:\s*(\w+)\s+(\{[^}]+\})', re.DOTALL)
_REQUEST_RE = re.compile(r'REQUEST:\s*(\{[^}]+\})', re.DOTALL)


class HealthInsight(BaseModel):
    recovery_score: int = Field(ge=0, le=100, description="Recovery score 0-100")
    recovery_level: Literal["low", "moderate", "high"]
    hrv_signal: str = Field(description="Plain-language HRV interpretation")
    sleep_quality: Literal["poor", "fair", "good", "excellent"]
    recommended_intensity: Literal["rest", "light", "moderate", "intense"]
    flags: list[str] = Field(description="Meaningful deviations from baseline (>10%)")
    summary: str = Field(description="1-2 sentence plain-language summary")
    one_recommendation: str = Field(description="Single specific action for today")


def _extract_json(text: str) -> str:
    start, end = text.find('{'), text.rfind('}')
    if start != -1 and end != -1 and end > start:
        return text[start:end + 1]
    return text


def _parse_call(text: str) -> tuple[str | None, dict | None]:
    m = _CALL_RE.search(text)
    if m:
        try:
            return m.group(1), json.loads(m.group(2))
        except json.JSONDecodeError:
            pass
    return None, None


def _parse_request(text: str) -> dict | None:
    """Parse a REQUEST: {"metric_type": "...", "date": "..."} line from the diagnostician."""
    m = _REQUEST_RE.search(text)
    if m:
        try:
            return json.loads(m.group(1))
        except json.JSONDecodeError:
            pass
    return None


class RecoveryAgent:
    def __init__(self, export_path: str = "sample_data/sample_export.xml"):
        configure_tools(export_path)
        today = date.today()
        yesterday = today - timedelta(days=1)
        orchestrator_system = ORCHESTRATOR_SYSTEM.format(
            today=today.isoformat(),
            yesterday=yesterday.isoformat(),
        )
        self.orchestrator = ChatOpenAI(
            base_url=MIMOE_BASE_URL,
            api_key=MIMOE_API_KEY,
            model=MODEL_NAME,
            temperature=TEMPERATURE,
            max_tokens=2048,
        )
        self.diagnostician = ChatOpenAI(
            base_url=DIAGNOSTICIAN_BASE_URL,
            api_key=DIAGNOSTICIAN_API_KEY,
            model=DIAGNOSTICIAN_MODEL,
            temperature=TEMPERATURE,
            max_tokens=2048,
        )
        self.messages = [SystemMessage(content=orchestrator_system)]
        self._current_question: str = ""
        self._collected_date: str = ""  # date used by the orchestrator this turn

    def chat(self, user_input: str) -> str:
        """Send a message and get a response. Conversation history is preserved."""
        self._current_question = user_input
        self._collected_date = ""
        self.messages.append(HumanMessage(content=user_input))
        return self._run()

    def _run(self) -> str:
        """Phase 1: orchestrator collects data. Phase 2: diagnostician answers."""
        tool_results: list[str] = []
        last_response = None

        seen_calls: set[str] = set()
        print(f"\n┌─ Orchestrator ({MODEL_NAME})")
        for _ in range(10):
            last_response = self.orchestrator.invoke(self.messages)
            self.messages.append(last_response)

            name, args = _parse_call(last_response.content)
            if name is None:
                break

            call_key = f"{name}:{json.dumps(args, sort_keys=True)}"
            if call_key in seen_calls:
                print(f"│  ⚠ duplicate call {name}({args.get('metric_type', args.get('date', ''))}) — stopping")
                break
            seen_calls.add(call_key)

            # Capture the date used so the diagnostician can reference it
            if not self._collected_date and "date" in args:
                self._collected_date = args["date"]

            tool_fn = TOOL_MAP.get(name)
            result = tool_fn.invoke(args) if tool_fn else f"Unknown tool: {name}"
            label = args.get("metric_type", args.get("date", ""))
            print(f"│  calling {name}({label})")
            result_msg = f"RESULT: {result}"
            tool_results.append(result_msg)
            self.messages.append(HumanMessage(content=result_msg))

        if tool_results:
            print(f"└─ collected {len(tool_results)} result(s), handing off to diagnostician")
            answer = self._diagnose(tool_results)
            self._compact_turn(answer)
            return answer

        print(f"└─ no data needed, answering directly")
        return last_response.content

    def _compact_turn(self, answer: str) -> None:
        """Replace all intermediate CALL/RESULT messages with the final Q&A pair.

        Prevents the orchestrator from seeing stale tool results in subsequent turns
        and mistakenly believing data has already been collected.
        """
        # Walk back to find the user's question (last non-RESULT HumanMessage)
        question_idx = next(
            (i for i in range(len(self.messages) - 1, -1, -1)
             if isinstance(self.messages[i], HumanMessage)
             and not self.messages[i].content.startswith("RESULT:")),
            None,
        )
        if question_idx is not None:
            self.messages = (
                self.messages[:question_idx]
                + [self.messages[question_idx], AIMessage(content=answer)]
            )

    def _diagnose(self, tool_results: list[str]) -> str:
        """Route collected data to the diagnostician. It may request additional metrics
        before giving a final answer — loop until it answers or the round limit is hit."""
        read_metric_fn = TOOL_MAP.get("read_metric")
        response = None
        seen_requests: set[str] = set()

        print(f"\n┌─ Diagnostician ({DIAGNOSTICIAN_MODEL})")
        for round_num in range(5):
            label = "analyzing..." if round_num == 0 else "re-analyzing with additional data..."
            print(f"│  {label}")
            data_summary = "\n".join(tool_results)
            diag_messages = [
                SystemMessage(content=DIAGNOSTICIAN_SYSTEM),
                HumanMessage(content=f"Question: {self._current_question}\n\nCollected health data:\n{data_summary}"),
            ]
            response = self.diagnostician.invoke(diag_messages)

            request_args = _parse_request(response.content)
            if request_args is None:
                print(f"└─ answer ready\n")
                return response.content

            metric_type = request_args.get("metric_type", "?")

            # Prevent requesting the same metric twice
            if metric_type in seen_requests:
                print(f"│  ⚠ duplicate request for {metric_type} — forcing answer")
                break
            seen_requests.add(metric_type)

            # Override any hallucinated date with the one actually used in data collection
            if self._collected_date:
                request_args["date"] = self._collected_date

            print(f"│  insufficient — requesting: {metric_type}")
            result = read_metric_fn.invoke(request_args) if read_metric_fn else f"Unknown metric: {metric_type}"
            tool_results.append(f"RESULT: {result}")

        # Strip any leftover REQUEST: line from the final response before returning
        print(f"└─ answer ready (round limit reached)\n")
        clean = _REQUEST_RE.sub("", response.content).strip()
        return clean or "I wasn't able to complete the analysis with available data. Please try again."
