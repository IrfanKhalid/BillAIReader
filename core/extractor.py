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
from schemas.bill import BillData, BillHistoryEntry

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
  oldest month first. Copy month codes verbatim (e.g. "SEP25"). Use null for
  unreadable cells. If no history table exists, use [].
- CRITICAL for bill_history: each row's month must be a 3-letter month code
  with a year (e.g. "Sep25", "Mar26"). NEVER include the table header row
  (labels like "MONTH", "UNITS", "BILL (RS.)", "PAYMENT (RS)") as a data row.
  Values must be pure numbers -- if a cell contains letters or is unreadable,
  use null instead of guessing. Ignore all Urdu text and any meter-photo
  fragments; they are not table data.
- payment-like figures on the bill are in Rs.; strip commas.

Output attributes:
{schema}

Respond with a single JSON object and nothing else.
"""


def _get_llm():
    """Create the configured chat model in JSON mode (provider-agnostic)."""
    from core.llm_factory import get_llm

    return get_llm(json_mode=True)


def _strip_json_fence(text: str) -> str:
    """Tolerate markdown fences / stray text around the JSON object."""
    text = text.strip()
    match = re.search(r"\{.*\}", text, re.DOTALL)
    return match.group(0) if match else text


def _invoke_llm(llm, system: str, user_text: str):
    """Invoke the chat model, translating 'model not found' into a clear fix."""
    import os

    try:
        return llm.invoke(
            [{"role": "system", "content": system}, {"role": "user", "content": user_text}]
        )
    except Exception as exc:
        if "not found" in str(exc) and "404" in str(exc):
            from config.settings import SETTINGS

            model = (SETTINGS.openai_model if SETTINGS.llm_provider == "openai"
                     else SETTINGS.ollama_model)
            raise RuntimeError(
                f"Model '{model}' is not available on the configured provider "
                f"({SETTINGS.llm_provider}).\n"
                + ("Fix: run  ollama pull " + SETTINGS.ollama_model
                   if SETTINGS.llm_provider == "ollama"
                   else "Fix: check OPENAI_MODEL in .env (e.g. gpt-4o-mini).")
            ) from exc
        if "401" in str(exc):
            raise RuntimeError(
                "The LLM API rejected the API key (401). Check OPENAI_API_KEY in .env."
            ) from exc
        raise


_MONTH_ROW = re.compile(r"^[A-Za-z]{3}\D*?\d{2,4}$")


def sanitize_history(rows: list) -> list[dict]:
    """
    Drop garbage bill_history rows produced from noisy OCR
    (header fragments, meter-photo text, rows without a real month code).
    A row is kept only if its month parses as MMMYY (e.g. 'Sep25') and it
    carries at least one numeric value.
    """
    from core.qa import _parse_month  # reuse the same month parser

    kept = []
    for row in rows or []:
        if hasattr(row, "model_dump"):          # BillHistoryEntry instance
            row = row.model_dump()
        if not isinstance(row, dict):
            continue
        month = str(row.get("month") or "").strip()
        if not _MONTH_ROW.match(month) or _parse_month(month) is None:
            continue
        numeric = [row.get(k) for k in ("units", "bill_amount", "payment_amount")]
        if not any(isinstance(v, (int, float)) for v in numeric):
            continue
        kept.append(row)
    return kept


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

        response = _invoke_llm(llm, system, ocr_text[:12000])
        raw = response.content
        set_io(span, input_value=ocr_text, output_value=raw)

    parsed = json.loads(_strip_json_fence(raw))
    bill = BillData.model_validate(parsed)
    cleaned = sanitize_history(bill.bill_history)
    if len(cleaned) != len(bill.bill_history):
        logger.warning("sanitize_history: dropped %d garbage rows (kept %d)",
                       len(bill.bill_history) - len(cleaned), len(cleaned))
    bill.bill_history = [BillHistoryEntry(**r) for r in cleaned]
    return bill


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
