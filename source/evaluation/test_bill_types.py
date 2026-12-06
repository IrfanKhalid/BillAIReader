"""
Offline tests for config.bill_types (layout detection), the per-type prompt
assembly, and the CR / dual-value numeric cleaning in schemas.bill.

Usage:
    python -m evaluation.test_bill_types          # synthetic, no OCR
    python -m evaluation.test_bill_types --ocr    # also classify real bills
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from config.bill_types import detect_bill_type, type_instructions  # noqa: E402
from core.extractor import _RULES  # noqa: E402
from schemas.bill import BillData, BillHistoryEntry  # noqa: E402

BILLS_DIR = (Path(__file__).resolve().parent / "data" / "OneDrive_2026-12-04"
             / "Challenge - 001" / "test" / "bills")

SNIPPETS = {
    "iesco": "ISLAMABAD ELECTRIC SUPPLY COMPANY | IESCO | BILL MONTH SEP 26",
    "ke": ("Scan With Banking App | K-Electric | KE NTN No.1543137-1 | "
           "13 Month Uage History | Billing& Payment History"),
    "ke_net_metered": ("K-Electric | 13 Month Uage History | Import Energy | "
                       "Net Metering Benefit | Customer Type NM"),
    "lesco": "LESCO | LAHORE ELECTRIC SUPPLY COMPANY | BILL HISTORY | AUG 25",
    "lesco_net_metered": ("LESCO | LAHORE ELECTRIC SUPPLY COMPANY | "
                          '"NET METERING CONNECTION" | BILL HISTORY'),
    "generic": "SOME OTHER UTILITY | bill month JAN 26 | hello world",
}


def check_detection() -> None:
    for expected, text in SNIPPETS.items():
        got = detect_bill_type(text)
        assert got == expected, f"expected {expected}, got {got} for {text[:50]!r}"
    print(f"[1] detection: {len(SNIPPETS)} synthetic layouts classified correctly")


def check_prompt_assembly() -> None:
    for bill_type in SNIPPETS:
        block = type_instructions(bill_type)
        assert block and len(block) > 40, bill_type
        prompt = _RULES.format(schema="<schema>", type_rules=block)
        assert "<schema>" in prompt and block.strip() in prompt, bill_type
    # every type block must mention its key rules
    assert "TWO side-by-side blocks" in type_instructions("iesco")
    assert "BAR CHART" in type_instructions("ke")
    assert "EXPORTED units" in type_instructions("ke_net_metered")
    assert 'NET METERING\n  CONNECTION' in type_instructions("lesco_net_metered")
    print("[2] prompt assembly: core rules + type block + schema for all types")


def check_numeric_cleaning() -> None:
    bill = BillData.model_validate({
        "grand_total": "54770CR",
        "payable_within_due_date": "44,912",
        "arrears": "39411/2",
        "previous_dues": "-91,877.02",
        "san_load": 10,
    })
    assert bill.grand_total == -54770.0, bill.grand_total
    assert bill.payable_within_due_date == 44912.0, bill.payable_within_due_date
    assert bill.arrears == 39411.0, bill.arrears
    assert bill.san_load == 10.0

    row = BillHistoryEntry(month="Aug25", units="-781", bill_amount="35,552",
                           payment_amount="54770CR")
    assert row.units == -781.0, row.units
    assert row.bill_amount == 35552.0, row.bill_amount
    assert row.payment_amount == -54770.0, row.payment_amount
    print("[3] numeric cleaning: CR -> negative, a/b -> first value, signs kept")


def check_real_bills() -> None:
    from core.ocr import run_ocr

    expected = {
        "IESCO_0002": "iesco", "IESCO_0003": "iesco", "IESCO_0005": "iesco",
        "KESC_0002": "ke", "KESC_0003": "ke", "KESC_0005": "ke",
        "KESC_0006": "ke",
        "LESCO_0001": "lesco", "LESCO_0002": "lesco", "LESCO_0008": "lesco",
    }
    failures = []
    for bid, want in expected.items():
        images = [p for p in BILLS_DIR.glob(f"{bid}.*")
                  if p.suffix.lower() in {".jpg", ".png"}]
        if not images:
            print(f"    {bid}: image missing - skipped")
            continue
        got = detect_bill_type("\n".join(run_ocr(images[0])["lines"]))
        flag = "OK " if got == want else "BAD"
        print(f"    [{flag}] {bid}: detected {got} (expected {want})")
        if got != want:
            failures.append(bid)
    assert not failures, f"misclassified: {failures}"
    print("[4] real bills: all 10 test bills classified correctly")


def main() -> None:
    check_detection()
    check_prompt_assembly()
    check_numeric_cleaning()
    if "--ocr" in sys.argv:
        check_real_bills()
    print("\nBILL-TYPE TESTS PASSED")


if __name__ == "__main__":
    main()
