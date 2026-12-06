"""
End-to-end smoke test of the pipeline plumbing WITHOUT needing Ollama running:
real PaddleOCR on the sample bill, then a mocked LLM for extraction and Q&A.

Useful to verify the OCR / schema / storage / tracing layers in isolation.
For the full audit including LLM quality, use eval_extraction.py / eval_qa.py
once Ollama + a model are installed.

Usage:
    python -m evaluation.smoke_test
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core import store  # noqa: E402
from core.ocr import run_ocr  # noqa: E402
from schemas.bill import BillData  # noqa: E402

SAMPLE_IMAGE = Path(__file__).resolve().parent / "golden_dataset" / "sample_bill.png"

# Canned LLM response representing what Ollama would return for this OCR text
# (mirrors the LESCO layout in golden_dataset/sample_bill.png).
CANNED_EXTRACTION = {
    "bill_month": "SEP 26",
    "issue_date": "18 SEP 26",
    "reading_date": "15 SEP 26",
    "due_date": "28 SEP 26",
    "reference_no": "11-2223334-01",
    "consumer_id": "55-6677889-02",
    "consumer_name": "Muhammad Irfan",
    "consumer_address": "42-C, Model Town, Lahore",
    "category": "Unprotected",
    "tariff_category": "Domestic",
    "tariff": "A-1A(01)",
    "san_load": 3,
    "meter_no": "MT-88991234",
    "meter_factor": 1,
    "previous_reading": 9919,
    "present_reading": 10107,
    "units_consumed": 188,
    "total_electricity_charges": 7348,
    "subsidies": 566,
    "net_electricity_charges": 6782,
    "taxes": 1314,
    "current_bill": 8096,
    "arrears": 0,
    "installment": 0,
    "adjustments": 0,
    "we_credit": 0,
    "lock_open_credit": 0,
    "total_fpa": 471,
    "grand_total": 8567,
    "lp_surcharge": "339 / 678",
    "payable_within_due_date": 8567,
    "payable_after_due_date_till_ct": 8906,
    "payable_after_due_date_after_ct": 9245,
    "connection_type": "STANDARD",
    "bill_history": [
        {"month": "SEP25", "status": "EX", "units": 179, "bill_amount": 2179, "payment_amount": 2179},
        {"month": "OCT25", "status": "EX", "units": 192, "bill_amount": 2377, "payment_amount": 2476},
        {"month": "NOV25", "status": "EX", "units": 191, "bill_amount": 2547, "payment_amount": 2547},
        {"month": "DEC25", "status": "EX", "units": 189, "bill_amount": 2780, "payment_amount": 2780},
        {"month": "JAN26", "status": "EX", "units": 182, "bill_amount": 2705, "payment_amount": 2705},
        {"month": "FEB26", "status": "EX", "units": 182, "bill_amount": 2871, "payment_amount": 2871},
        {"month": "MAR26", "status": "EX", "units": 201, "bill_amount": 10410, "payment_amount": 10410},
        {"month": "APR26", "status": None, "units": 165, "bill_amount": 7783, "payment_amount": 0},
        {"month": "MAY26", "status": None, "units": 192, "bill_amount": 8520, "payment_amount": 0},
        {"month": "JUN26", "status": "EX", "units": 179, "bill_amount": 8026, "payment_amount": 8026},
        {"month": "JUL26", "status": "EX", "units": 191, "bill_amount": 8027, "payment_amount": 8027},
        {"month": "AUG26", "status": "EX", "units": 185, "bill_amount": 7895, "payment_amount": 7895},
    ],
}


class _FakeResponse:
    def __init__(self, content: str) -> None:
        self.content = content


class _FakeLLM:
    """Stands in for ChatOllama; records prompts and returns canned answers."""

    def __init__(self, **kwargs) -> None:
        self.kwargs = kwargs
        self.prompts: list[str] = []

    def invoke(self, messages, **kwargs):  # noqa: ANN001, ANN003
        self.prompts.append(messages[-1]["content"])
        last = messages[-1]["content"]
        if "Question:" in last:
            return _FakeResponse("Payable within due date is Rs 8567 by 28 SEP 26 "
                                 "(after due date: 8906, then 9245).")
        return _FakeResponse(json.dumps(CANNED_EXTRACTION))


def main() -> None:
    import core.extractor as extractor
    import core.qa as qa

    # ---- 1. real OCR ----
    ocr = run_ocr(SAMPLE_IMAGE)
    print(f"[1] OCR: {len(ocr['lines'])} lines, "
          f"mean confidence {sum(ocr['confidences']) / len(ocr['confidences']):.3f}")
    ocr_text = "\n".join(ocr["lines"])

    # ---- 2. extraction through the real prompt/validation path, mocked LLM ----
    fake_llm = _FakeLLM()
    original_get_llm = extractor._get_llm
    extractor._get_llm = lambda **kwargs: fake_llm
    try:
        bill = extractor.extract_with_retry(ocr_text)
    finally:
        extractor._get_llm = original_get_llm
    record = bill.model_dump()
    assert record["grand_total"] == 8567, record
    assert record["units_consumed"] == 188, record
    assert len(record["bill_history"]) == 12, record
    print(f"[2] Extraction: validated BillData for {record['bill_month']} "
          f"({len(record['bill_history'])} history rows)")

    # ---- 3. deterministic analytics over the extracted data ----
    analytics = qa.compute_analytics(record)
    assert analytics["highest_units_month"] == {"month": "MAR26", "units": 201}, analytics
    assert analytics["avg_monthly_units_12m"] == 185.7, analytics  # 2228 units / 12
    assert analytics["same_month_last_year"] == {"month": "SEP25", "units": 179}, analytics
    assert analytics["current_vs_same_month_last_year"] == 9, analytics  # 188 - 179
    assert analytics["summer_units_total"] == 555 and analytics["winter_units_total"] == 553, analytics
    assert analytics["trend_last3"] == "UP", analytics           # 179 -> 191 -> 185
    assert analytics["next_month_units_estimate"] == 185.0, analytics
    assert analytics["unpaid_months"] == ["APR26", "MAY26"], analytics
    assert analytics["all_12_months_paid"] is False, analytics
    assert analytics["even_monthly_budget"] == 5510.0, analytics  # 66120 / 12
    assert analytics["effective_cost_per_unit"] == 45.57, analytics  # 8567 / 188
    print("[3] Analytics: all 10 deterministic trend figures correct")

    # ---- 4. persistence ----
    store.init_db()
    bill_id = store.save_bill("sample_bill.png", record)
    fetched = store.get_bill(bill_id)
    assert fetched["meter_no"] == "MT-88991234"
    print(f"[4] Storage: saved & reloaded bill #{bill_id} from SQLite")

    # ---- 5. Q&A through the real prompt path, mocked LLM ----
    fake_qa_llm = _FakeLLM()
    original_qa_llm = qa._get_llm
    qa._get_llm = lambda **kwargs: fake_qa_llm
    try:
        answer = qa.answer_question("How much do I have to pay, and by when?",
                                    record, store.list_bills())
        # the analytics must be part of the prompt sent to the LLM
        prompt_sent = fake_qa_llm.prompts[-1]
    finally:
        qa._get_llm = original_qa_llm
    assert "7397" not in prompt_sent and "8567" in prompt_sent
    assert "PRE-COMPUTED ANALYTICS" in prompt_sent
    assert "MAR26" in prompt_sent  # history-derived analytics present
    print(f"[5] Q&A: '{answer}' (analytics injected into prompt)")

    print("\nSMOKE TEST PASSED — OCR, extraction, validation, analytics, "
          "storage and Q&A plumbing all OK.")


if __name__ == "__main__":
    main()
