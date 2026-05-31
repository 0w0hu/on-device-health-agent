from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field
from typing import Literal
from config import MIMOE_BASE_URL, MODEL_NAME, TEMPERATURE

SYSTEM_PROMPT = """You are a personal health data analyst for wearable device data.
Your job is to assess recovery and recommend training intensity for today.

Rules:
- Base analysis on the user's personal 7-day baseline, not generic population norms
- Only flag deviations greater than 10% from baseline as meaningful
- You are not a doctor — do not diagnose or prescribe medication
- Be specific and data-driven, not generic"""

USER_TEMPLATE = """Analyze today's recovery from this Apple Watch data:

DATE: {date}

TODAY'S METRICS:
- HRV: {hrv_today} ms  (7-day avg: {hrv_baseline} ms, change: {hrv_change}%)
- Resting Heart Rate: {rhr_today} bpm  (7-day avg: {rhr_baseline} bpm)
- Sleep Duration: {sleep_hours} hrs
- Active Calories (yesterday): {active_calories} kcal  (7-day avg: {calories_baseline} kcal)
- Steps (yesterday): {steps}  (7-day avg: {steps_baseline})

Provide a recovery assessment and training recommendation for today."""


class HealthInsight(BaseModel):
    recovery_score: int = Field(ge=0, le=100, description="Recovery score 0-100")
    recovery_level: Literal["low", "moderate", "high"]
    hrv_signal: str = Field(description="Plain-language HRV interpretation")
    sleep_quality: Literal["poor", "fair", "good", "excellent"]
    recommended_intensity: Literal["rest", "light", "moderate", "intense"]
    flags: list[str] = Field(description="Meaningful deviations from baseline (>10%)")
    summary: str = Field(description="1-2 sentence plain-language summary")
    one_recommendation: str = Field(description="Single specific action for today")


def build_chain():
    llm = ChatOpenAI(
        base_url=MIMOE_BASE_URL,
        api_key="not-required",
        model=MODEL_NAME,
        temperature=TEMPERATURE,
    )
    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("human", USER_TEMPLATE),
    ])
    return prompt | llm.with_structured_output(HealthInsight)


def analyze(summary: dict) -> HealthInsight:
    """Run the recovery analysis chain against the mimOE local endpoint."""
    chain = build_chain()
    formatted = {k: (v if v is not None else "N/A") for k, v in summary.items()}
    return chain.invoke(formatted)
