"""
LLM extraction: OCR text -> validated BillData JSON via local Ollama.

The prompt is generated from config.attributes so the attribute constants
remain the single source of truth.
"""

from __future__ import annotations

import json
import logging
import re

from core.tracing import trace_span, set_io
from schemas.bill import BillData

logger = logging.getLogger(__name__)

_OLLAMA_MODEL = "llama3.1:8b"  # override with env var OLLAMA_MODEL

_RULES = """You are a precise data-extraction engine for electricity bills
(Pakistani utilities: LESCO / IESCO / KESC).
Extract the values of the attributes listed below from the raw OCR text of one bill.

Rules:
- Use ONLY information present in the OCR text. Never guess or invent values.
- If an attribute cannot be found, use null.
- Numbers: output as plain JSON numbers without currency symbols or thousand separators.
- connection_type must be "NET-METERED" if the bill mentions net metering /
  solar buyback / green meter / export-import units; otherwise "STANDARD".
- Parse the 12-month "BILL HISTORY" table into bill_history: one object per
  row with keys month, status, units, bill_amount, payment_amount, ordered
  oldest month first. Copy month codes verbatim (e.g. "SEP25"). Use 0 for
  blank amounts. If no history table exists, use [].
- payment-like figures on the bill are in Rs.; strip commas.

Output attributes:
{schema}

Respond with a single JSON object and nothing else.
"""


def _get_llm():
    """Create a fresh ChatOllama in JSON mode (import kept local & defensive)."""
    import os

    from langchain_ollama import ChatOllama

    return ChatOllama(
        model=os.environ.get("OLLAMA_MODEL", _OLLAMA_MODEL),
        temperature=0.0,
        format="json",
    )


def _strip_json_fence(text: str) -> str:
    """Tolerate markdown fences / stray text around the JSON object."""
    text = text.strip()
    match = re.search(r"\{.*\}", text, re.DOTALL)
    return match.group(0) if match else text


def extract_bill(ocr_text: str) -> BillData:
    """
    Run the extraction LLM over raw OCR text and validate the result.

    Returns a BillData instance (all fields Optional).
    Raises RuntimeError if the LLM is unreachable or output never validates.
    """
    from config.attributes import schema_hint

    system = _RULES.format(schema=schema_hint())
    with trace_span("llm.extraction") as span:
        try:
            llm = _get_llm()
        except Exception as exc:
            raise RuntimeError(
                "Cannot reach Ollama. Start it with:  ollama serve  "
                f"and pull a model with:  ollama pull {_OLLAMA_MODEL}"
            ) from exc

        response = llm.invoke(
            [{"role": "system", "content": system}, {"role": "user", "content": ocr_text[:12000]}]
        )
        raw = response.content
        set_io(span, input_value=ocr_text, output_value=raw)

    parsed = json.loads(_strip_json_fence(raw))
    return BillData.model_validate(parsed)


def extract_with_retry(ocr_text: str, max_retries: int = 1) -> BillData:
    """extract_bill, with one retry that asks the LLM to fix validation errors."""
    for attempt in range(max_retries + 1):
        try:
            return extract_bill(ocr_text)
        except (json.JSONDecodeError, ValueError) as exc:
            logger.warning("Extraction attempt %d failed validation: %s", attempt + 1, exc)
            if attempt == max_retries:
                raise RuntimeError(f"Extraction failed after {attempt + 1} attempts: {exc}") from exc
            ocr_text = f"Previous attempt produced invalid JSON ({exc}). Try again.\n\n" + ocr_text
    raise RuntimeError("unreachable")
