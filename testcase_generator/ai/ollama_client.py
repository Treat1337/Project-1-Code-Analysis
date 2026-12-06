from __future__ import annotations

import json
import urllib.request
from typing import Any

from app.services.ollama_client import OllamaError, generate


ANALYSIS_PROMPT = """Analyze this programming problem specification.
Return only valid JSON with these fields:
{
  "problem_type": "string",
  "input_structure": "string",
  "constraints": ["exactly stated constraints only"],
  "edge_cases": ["safe edge cases implied by constraints"],
  "insufficient_specification": true_or_false,
  "reason": "string"
}
Do not invent constraints or expected output.

PROBLEM:
"""


def analyze_specification(problem_text: str, timeout: int = 60) -> dict[str, Any]:
    response = generate(
        ANALYSIS_PROMPT + problem_text[:12000],
        timeout=timeout,
    )
    start = response.find("{")
    end = response.rfind("}")
    if start < 0 or end <= start:
        raise OllamaError("Ollama response did not contain JSON")
    data = json.loads(response[start : end + 1])
    if not isinstance(data, dict):
        raise OllamaError("Ollama JSON root is not an object")
    return data
