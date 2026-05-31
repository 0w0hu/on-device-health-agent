# Apple Watch Recovery Agent

A privacy-first recovery assessment agent that reads Apple Watch health data and uses a locally-running Qwen3-4B model (via mimOE Studio) to produce a structured daily recovery insight — no data leaves your device.

## Why local inference?

Health data is sensitive. Running inference locally via mimOE means your wearable metrics never touch a cloud API. This is the architecture Zoara uses for its on-device health intelligence platform.

## Setup

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

Requires **Python 3.10+**.

### 2. Start mimOE Studio

1. Download and install [mimOE Studio](https://developer.mimik.com/mimOE-studio-early-access-download-v2)
2. Open the app → Model View → select **Qwen3-4B** → click **Load**
3. Click the **API** button in the Model View
4. Copy the base URL (e.g. `http://localhost:8083/v1`)
5. If the port differs from `8083`, set the env var: `MIMOE_BASE_URL=http://localhost:<port>/v1`

### 3. Prepare Apple Watch data

**Option A — Use the included sample data (no Apple Watch needed):**
```bash
python main.py --date 2026-05-29
```

**Option B — Use your real Apple Health export:**
1. On your iPhone: Health app → Profile icon (top right) → Export All Health Data
2. Unzip the export → find `apple_health_export/export.xml`
3. Run:
```bash
python main.py --export /path/to/export.xml
```
(defaults to yesterday's date)

## Usage

```bash
# Analyse yesterday (default)
python main.py --export /path/to/export.xml

# Analyse a specific date
python main.py --date 2026-05-28 --export /path/to/export.xml

# Use sample data
python main.py --date 2026-05-29
```

## Example output

```json
{
  "recovery_score": 42,
  "recovery_level": "low",
  "hrv_signal": "HRV is 12% below your 7-day average, indicating elevated physiological stress",
  "sleep_quality": "fair",
  "recommended_intensity": "light",
  "flags": [
    "HRV 12% below 7-day baseline",
    "Resting HR 7% above baseline",
    "Sleep 1.5h below typical"
  ],
  "summary": "Insufficient recovery following a high-training day. HRV suppression and elevated resting HR are consistent with accumulated fatigue.",
  "one_recommendation": "Replace planned hard training with a 20-minute easy walk and prioritise getting to bed by 22:00 tonight."
}
```

## Architecture

```
export.xml
    ↓
data_parser.py     — stdlib XML parsing, no framework
    ↓
aggregator.py      — daily aggregation, 7-day personalised baseline
    ↓
agent.py           — LangChain ChatOpenAI → with_structured_output(HealthInsight)
    ↓
main.py            — CLI entry point
```

## Design decisions

| Decision | Rationale |
|----------|-----------|
| Local inference via mimOE | Health data never leaves the device — privacy by architecture |
| Personal 7-day baseline | HRV of 44ms is normal for one person, low for another — personalisation requires individual context |
| Pre-aggregation before inference | Small models degrade on large token inputs; clean summary dict is more reliable |
| LangChain only at the LLM layer | Plain Python for data, LangChain for structured LLM output — use the right tool for the right job |
| Pydantic schema as output contract | Type-safe, self-documenting, validated — the schema *is* the spec |
| `with_structured_output` over `json.loads` | More robust retry logic; fails loudly rather than silently returning garbage |

## Running tests

```bash
pytest tests/ -v
```

Tests run without mimOE — the LLM is mocked. All 31 tests cover the parser, aggregator, and agent schema.
