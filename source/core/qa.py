"""
Natural-language Q&A over the extracted bill data (grounded answers only).

Trend/arithmetic questions (highest month, averages, summer vs winter,
predictions) are answered from ANALYTICS COMPUTED IN PYTHON, not by the LLM
-- LLMs are unreliable at arithmetic. The analytics are derived from the
extracted 12-month bill_history and injected into the prompt as facts.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any

from core.tracing import trace_span, set_io

logger = logging.getLogger(__name__)

_MONTHS = ["JAN", "FEB", "MAR", "APR", "MAY", "JUN",
           "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"]
_MONTH_INDEX = {m: i for i, m in enumerate(_MONTHS)}

_SUMMER = {"JUN", "JUL", "AUG"}
_WINTER = {"DEC", "JAN", "FEB"}

_QA_PROMPT = """You are an assistant answering questions about an electricity bill.
Answer ONLY from the bill data and pre-computed analytics provided below.
If the answer is not contained in either, say "I cannot find that information on the bill."
For any arithmetic (totals, averages, comparisons, predictions) ALWAYS use the
PRE-COMPUTED ANALYTICS figures -- do not do math yourself. Quote exact numbers.

Answer rules:
- Answer in plain English. NEVER include personal identifiers (consumer name,
  address, reference number, consumer/account ID) -- say "the consumer".
- Use ONLY the bill data and analytics above. Never use outside tariff or
  rate knowledge, and never guess: if a needed value is not on the bill, say
  "The bill does not show ...".
- Label any estimate as an estimate and explain how it was calculated.
- If a question has more than one reasonable interpretation, state which one
  you answered (or answer both).
- Always answer in English, even when parts of the bill are in Urdu.

CURRENT BILL DATA (JSON):
{bill}

PRE-COMPUTED ANALYTICS (JSON):
{analytics}

Question: {question}
Answer:"""


def _parse_month(code: str) -> tuple[int, int] | None:
    """'SEP25' / 'Sep-2026' -> (month 1-12, year). Returns None if unparseable."""
    if not isinstance(code, str):
        return None
    match = re.match(r"^([A-Za-z]{3})\D*(\d{2,4})$", code.strip())
    if not match:
        return None
    mon = _MONTH_INDEX.get(match.group(1).upper())
    if mon is None:
        return None
    year = int(match.group(2))
    if year < 100:
        year += 2000
    return mon + 1, year  # 1-based month (JAN=1 ... DEC=12)


def _row_month(row: dict[str, Any]) -> tuple[int, int] | None:
    return _parse_month(row.get("month") or "")


def compute_analytics(bill: dict[str, Any]) -> dict[str, Any]:
    """Deterministic figures over the extracted bill + its 12-month history."""
    history = [r for r in (bill.get("bill_history") or []) if isinstance(r, dict)]
    history = sorted(history, key=lambda r: (_row_month(r) or (0, 0))[::-1])
    units_series = [r.get("units") for r in history if isinstance(r.get("units"), (int, float))]

    analytics: dict[str, Any] = {
        "current_bill_month": bill.get("bill_month"),
        "current_units": bill.get("units_consumed"),
        "history_months_parsed": len(units_series),
    }

    if units_series:
        analytics["avg_monthly_units_12m"] = round(sum(units_series) / len(units_series), 1)
        peak = max(history, key=lambda r: r.get("units") or 0)
        analytics["highest_units_month"] = {"month": peak.get("month"), "units": peak.get("units")}
        analytics["total_units_12m"] = sum(units_series)

        if bill.get("units_consumed") is not None and analytics["avg_monthly_units_12m"]:
            analytics["current_vs_avg_pct"] = round(
                (bill["units_consumed"] - analytics["avg_monthly_units_12m"])
                / analytics["avg_monthly_units_12m"] * 100, 1)

        def season_units(season: set[str]) -> list[float]:
            return [r["units"] for r in history
                    if isinstance(r.get("units"), (int, float))
                    and _row_month(r) and _MONTHS[_row_month(r)[0] - 1] in season]

        summer, winter = season_units(_SUMMER), season_units(_WINTER)
        if summer and winter:
            analytics["summer_units_total"] = sum(summer)
            analytics["winter_units_total"] = sum(winter)
            analytics["summer_vs_winter_avg_diff"] = round(
                sum(summer) / len(summer) - sum(winter) / len(winter), 1)

        if len(units_series) >= 4:
            last3 = units_series[-3:]
            prev3 = units_series[-4:-1]
            analytics["last3_months_avg"] = round(sum(last3) / 3, 1)
            analytics["previous3_months_avg"] = round(sum(prev3) / 3, 1)
            analytics["trend_last3"] = ("UP" if last3[-1] > last3[0]
                                        else "DOWN" if last3[-1] < last3[0] else "FLAT")

        cur = _parse_month(bill.get("bill_month") or "")
        if cur:
            target = (cur[0], cur[1] - 1)
            for row in history:
                if _row_month(row) == target and isinstance(row.get("units"), (int, float)):
                    analytics["same_month_last_year"] = {
                        "month": row["month"], "units": row["units"]}
                    if bill.get("units_consumed") is not None:
                        analytics["current_vs_same_month_last_year"] = round(
                            bill["units_consumed"] - row["units"], 1)

        if len(units_series) >= 3:
            analytics["next_month_units_estimate"] = round(sum(units_series[-3:]) / 3, 1)

    if history:
        unpaid = [r.get("month") for r in history
                  if not isinstance(r.get("payment_amount"), (int, float))
                  or r["payment_amount"] == 0]
        analytics["unpaid_months"] = unpaid
        analytics["all_12_months_paid"] = not unpaid

    totals = [r.get("bill_amount") for r in history
              if isinstance(r.get("bill_amount"), (int, float))]
    if totals:
        analytics["total_billed_12m"] = sum(totals)
        analytics["even_monthly_budget"] = round(sum(totals) / 12, 1)

    if bill.get("grand_total") and bill.get("units_consumed"):
        analytics["effective_cost_per_unit"] = round(
            bill["grand_total"] / bill["units_consumed"], 2)

    return analytics


def _get_llm():
    """Create the configured chat model (provider-agnostic)."""
    from core.llm_factory import get_llm

    return get_llm()


def answer_question(question: str, bill_data: dict[str, Any],
                    history: list[dict[str, Any]] | None = None) -> str:
    """
    Answer a natural-language question using the extracted bill JSON.

    bill_data: current bill record (from BillData.model_dump()).
    history:   optional list of previously processed bills from the store.
    """
    analytics = compute_analytics(bill_data)
    prompt = _QA_PROMPT.format(
        bill=_dumps(bill_data),
        analytics=_dumps(analytics),
        question=question.strip(),
    )
    with trace_span("llm.qa", attributes={"qa.question": question}) as span:
        try:
            response = _get_llm().invoke([{"role": "user", "content": prompt}])
        except Exception as exc:
            from core.llm_factory import (connection_error_message,
                                          is_connection_error)

            if is_connection_error(exc):
                raise RuntimeError(connection_error_message()) from exc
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
        answer = response.content.strip()
        set_io(span, input_value=prompt, output_value=answer)
    return answer


def _dumps(data: Any) -> str:
    return json.dumps(data, indent=2, default=str, ensure_ascii=False)
