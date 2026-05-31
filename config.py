import os

MIMOE_BASE_URL: str = os.getenv("MIMOE_BASE_URL", "http://localhost:8083/mimik-ai/openai/v1")
MIMOE_API_KEY: str = os.getenv("MIMOE_API_KEY", "1234")
MODEL_NAME: str = os.getenv("MODEL_NAME", "qwen3-4b")
TEMPERATURE: float = float(os.getenv("TEMPERATURE", "0.0"))
BASELINE_DAYS: int = 7

# Diagnostician model — can point to a different (larger) model or endpoint.
# Defaults to the same local model; swap DIAGNOSTICIAN_MODEL / DIAGNOSTICIAN_BASE_URL
# to route diagnosis to a more capable model without changing any other code.
DIAGNOSTICIAN_BASE_URL: str = os.getenv("DIAGNOSTICIAN_BASE_URL", MIMOE_BASE_URL)
DIAGNOSTICIAN_API_KEY: str = os.getenv("DIAGNOSTICIAN_API_KEY", MIMOE_API_KEY)
DIAGNOSTICIAN_MODEL: str = os.getenv("DIAGNOSTICIAN_MODEL", MODEL_NAME)
