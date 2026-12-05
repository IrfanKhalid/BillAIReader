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

# Canned LLM response representing what Ollama would return for this OCR text.
CANNED_EXTRACTION = {
    "bill_number": "KWH-2026-001842",
    "bill_date": "2026-02-05",
    "due_date": "2026-02-25",
    "billing_period": "01/01/2026 to 31/01/2026",
    "consumer_name": "Muhammad Irfan",
    "consumer_address": "42-C, Model Town, Lahore",
    "meter_number": "MT-88991234",
    "previous_reading": 12045,
    "current_reading": 12390,
    "units_consumed": 345,
    "tariff_rate": 18.50,
    "energy_charge": 6382.50,
    "tax_amount": 1015.00,
    "total_amount_due": 7397.50,
    "payment_status": "UNPAID",
    "provider_name": "NATIONAL POWER SUPPLY COMPANY",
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
            return _FakeResponse("The total amount due is 7397.50 by 2026-02-25 (UNPAID).")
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
    extractor._get_llm = lambda: fake_llm
    try:
        bill = extractor.extract_with_retry(ocr_text)
    finally:
        extractor._get_llm = original_get_llm
    record = bill.model_dump()
    assert record["total_amount_due"] == 7397.5, record
    assert record["units_consumed"] == 345.0, record
    print(f"[2] Extraction: validated BillData for bill {record['bill_number']}")

    # ---- 3. persistence ----
    store.init_db()
    bill_id = store.save_bill("sample_bill.png", record)
    fetched = store.get_bill(bill_id)
    assert fetched["meter_number"] == "MT-88991234"
    print(f"[3] Storage: saved & reloaded bill #{bill_id} from SQLite")

    # ---- 4. Q&A through the real prompt path, mocked LLM ----
    fake_qa_llm = _FakeLLM()
    original_qa_llm = qa._get_llm
    qa._get_llm = lambda: fake_qa_llm
    try:
        answer = qa.answer_question("How much do I have to pay, and by when?",
                                    record, store.list_bills())
    finally:
        qa._get_llm = original_qa_llm
    print(f"[4] Q&A: '{answer}'")
    assert "7397.50" in answer

    print("\nSMOKE TEST PASSED — OCR, extraction, validation, storage and Q&A plumbing all OK.")


if __name__ == "__main__":
    main()
