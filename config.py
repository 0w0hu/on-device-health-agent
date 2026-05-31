import os

MIMOE_BASE_URL: str = os.getenv("MIMOE_BASE_URL", "http://localhost:8083/v1")
MODEL_NAME: str = os.getenv("MODEL_NAME", "qwen3-4b")
TEMPERATURE: float = float(os.getenv("TEMPERATURE", "0.0"))
BASELINE_DAYS: int = 7
