# Apple Watch Recovery Agent

A privacy-first conversational health advisor that reads Apple Watch data and answers questions about your recovery — entirely on-device via mimOE Studio. No health data leaves your machine.

## What it does

Ask natural-language questions about your health data:

```
You: how was my sleep last night?

┌─ Orchestrator (qwen3-4b)
│  calling list_datatypes(2026-05-29)
│  calling read_metric(sleep)
│  calling read_metric(sleep_rem)
│  calling read_metric(sleep_deep)
│  calling read_metric(spo2)
│  calling read_metric(hrv)
└─ collected 6 result(s), handing off to diagnostician

┌─ Diagnostician (qwen3-4b)
│  analyzing...
└─ answer ready

Agent: Your total sleep last night was 6.0 hours — 27% below your 7-day average of
8.2 hours. REM sleep was particularly compressed at 1.7 hours (vs. your usual 2.5 hours,
-32%), which likely explains any grogginess. Your HRV is within normal range, so this
looks like an isolated poor night rather than accumulated fatigue. Prioritise an early
bedtime tonight.
```

---

## Architecture

Two models, two jobs:

```
User question
    │
    ▼
┌─────────────────────────────────┐
│  Orchestrator (lightweight LLM) │  discovers available metrics, selects and
│  e.g. qwen3-1.7b or qwen3-4b   │  fetches relevant ones via tool calls
└──────────────┬──────────────────┘
               │ collected data
               ▼
┌─────────────────────────────────┐
│  Diagnostician (capable LLM)    │  interprets data, requests additional
│  e.g. qwen3-4b or claude-haiku  │  metrics if needed, answers in plain language
└─────────────────────────────────┘
```

```
export.xml (Apple Health)
    ↓
data_parser.py   — stdlib XML parsing, keyword-based metric extraction
    ↓
tools.py         — list_datatypes / read_metric with 7-day personal baseline
    ↓
agent.py         — orchestrator loop → diagnostician loop → conversational answer
    ↓
main.py          — REPL entry point
```

**Tools the orchestrator can call:**

| Tool | What it does |
|---|---|
| `list_datatypes(date)` | Scans the XML and returns available metric types with descriptions |
| `read_metric(metric_type, date)` | Returns today's value + 7-day personal baseline + % change |

The orchestrator never answers — it only collects data. The diagnostician never calls tools — it only interprets. If the diagnostician decides the collected data is insufficient, it issues a `REQUEST:` for a specific metric; the agent fetches it and re-invokes the diagnostician automatically.

---

## Setup

### 1. Install Python dependencies

```bash
pip install -r requirements.txt
```

Requires Python 3.10+.

### 2. Start mimOE Studio

1. Download and install [mimOE Studio](https://developer.mimik.com/mimOE-studio-early-access-download-v2)
2. Open the app → **Model View** → select **Qwen3-4B** → click **Load**
3. Note the API base URL (e.g. `http://localhost:8083/mimik-ai/openai/v1`)
4. If the URL differs from the default, set: `MIMOE_BASE_URL=http://localhost:<port>/mimik-ai/openai/v1`

### 3. Run

```bash
# With sample data (no Apple Watch needed)
py -3.11 main.py

# With your real Apple Health export
py -3.11 main.py --export /path/to/apple_health_export/export.xml
```

To export from Apple Health: iPhone → Health app → Profile icon → Export All Health Data → unzip → `apple_health_export/export.xml`.

---

## Configuration

All settings are environment variables with sensible defaults:

| Variable | Default | Description |
|---|---|---|
| `MIMOE_BASE_URL` | `http://localhost:8083/mimik-ai/openai/v1` | mimOE endpoint |
| `MIMOE_API_KEY` | `1234` | mimOE API key |
| `MODEL_NAME` | `qwen3-4b` | Orchestrator model |
| `DIAGNOSTICIAN_MODEL` | same as `MODEL_NAME` | Diagnostician model |
| `DIAGNOSTICIAN_BASE_URL` | same as `MIMOE_BASE_URL` | Diagnostician endpoint (can be a different service) |
| `TEMPERATURE` | `0.0` | Inference temperature |

**Using two different models** (orchestrator lightweight, diagnostician capable):

```powershell
$env:MODEL_NAME          = "qwen3-1.7b"
$env:DIAGNOSTICIAN_MODEL = "qwen3-4b"
py -3.11 main.py
```

**Routing the diagnostician to a cloud model:**

```powershell
$env:DIAGNOSTICIAN_BASE_URL = "https://api.anthropic.com/v1"
$env:DIAGNOSTICIAN_API_KEY  = "sk-ant-..."
$env:DIAGNOSTICIAN_MODEL    = "claude-haiku-4-5-20251001"
py -3.11 main.py
```

---

## Supported metrics

Extracted from Apple Health XML via keyword-based type matching:

| Metric | Description |
|---|---|
| `hrv` | Heart Rate Variability (ms) — nervous system recovery signal |
| `rhr` | Resting Heart Rate (bpm) — cardiovascular load indicator |
| `sleep` | Total sleep duration (hrs) |
| `sleep_core` | Core (light) sleep hours |
| `sleep_deep` | Deep/slow-wave sleep hours — physical restoration |
| `sleep_rem` | REM sleep hours — memory consolidation, emotional recovery |
| `spo2` | Blood oxygen saturation (%) |
| `respiratory_rate` | Breathing rate during sleep (breaths/min) |
| `wrist_temp` | Wrist temperature deviation (°C) |
| `active_calories` | Active calories burned (kcal) |
| `steps` | Step count |

Each metric is compared against a **personal 7-day baseline** (the 7 days prior to the target date, target excluded) — not population norms.

---

## Design decisions

**Local inference = privacy by architecture**
Health data is sensitive. Running inference via mimOE means wearable metrics never touch a cloud API. This matches Zoara's on-device health intelligence model.

**Two-model pipeline**
The orchestrator (a smaller, faster model) handles tool selection — a mechanical task that doesn't require deep reasoning. The diagnostician (a larger model) handles interpretation — where reasoning quality matters. The split minimises cost without sacrificing answer quality, and makes each model's job simple enough to be reliable.

**Generic tools over hardcoded ones**
`list_datatypes` + `read_metric` replace five specific tools (`read_sleep`, `read_hrv`, etc.). The orchestrator discovers what data is available at runtime and decides what's relevant. New Apple Watch metrics appear automatically without code changes.

**Diagnostician can request more data**
If the orchestrator under-collects, the diagnostician issues a `REQUEST:` for a specific metric rather than apologising for missing data. The agent fetches it and the diagnostician re-analyzes. This recovers gracefully from orchestrator gaps.

**Personal 7-day baseline**
HRV of 45ms is normal for one person and low for another. All assessments are relative to the individual's own recent history, not population averages.

**Safety guards against model loops**
Both the orchestrator and diagnostician loops track seen calls/requests and break on duplicates. The diagnostician date is overridden with the orchestrator's actual date to prevent hallucinated dates in `REQUEST:` lines.

**LangChain only at the LLM layer**
Data parsing and aggregation are plain Python (`xml.etree.ElementTree`, `datetime`). LangChain is used only for `ChatOpenAI` — the minimum needed to speak OpenAI-compatible APIs.

---

## Running tests

```bash
py -3.11 -m pytest tests/ -v
```

70 tests covering the parser, aggregator, tools, and agent. All tests run without mimOE — the LLM is mocked.

---

## Project structure

```
recovery-agent/
├── README.md
├── requirements.txt
├── config.py              — endpoint URL, model names, temperature
├── data_parser.py         — Apple Health XML → metric records
├── aggregator.py          — daily values, 7-day baseline, trend %
├── tools.py               — list_datatypes + read_metric LangChain tools
├── agent.py               — RecoveryAgent (orchestrator + diagnostician loops)
├── main.py                — REPL entry point
├── sample_data/
│   └── sample_export.xml  — 8-day synthetic data for testing without Apple Watch
└── tests/
    ├── test_data_parser.py
    ├── test_aggregator.py
    ├── test_tools.py
    └── test_agent.py
```
