"""
Generate a synthetic electricity-bill image for testing and build a small
golden dataset from it.

Usage:
    python evaluation/make_sample_bill.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

OUT_DIR = Path(__file__).resolve().parent / "golden_dataset"

LINES = [
    "LAHORE ELECTRIC SUPPLY COMPANY",
    "ELECTRICITY CONSUMER BILL",
    "",
    "CONSUMER DETAIL",
    "REFERENCE NO:      11-2223334-01",
    "CONSUMER ID:       55-6677889-02",
    "NAME:              Muhammad Irfan",
    "ADDRESS:           42-C, Model Town, Lahore",
    "CATEGORY:          Unprotected",
    "TARIFF CATEGORY:   Domestic",
    "TARIFF:            A-1A(01)",
    "SAN LOAD:          3 kW",
    "",
    "METER INFO",
    "METER NO:          MT-88991234",
    "MF:                1",
    "READING DATE:      15 SEP 26",
    "ISSUE DATE:        18 SEP 26",
    "",
    "BILL MONTH:        SEP 26",
    "DUE DATE:          28 SEP 26",
    "",
    "PREVIOUS READING:  9919",
    "PRESENT READING:   10107",
    "UNITS:             188",
    "",
    "BILL CHARGES BREAKDOWN (RS.)",
    "Total Electricity Charges: 7348",
    "Subsidies:                 566",
    "Net Electricity Charges:   6782",
    "Taxes:                     1314",
    "Current Bill:              8096",
    "Arrears:                   0",
    "Installment:               0",
    "Adjustments:               0",
    "W.E Credit:                0",
    "Lock Open Credit:          0",
    "Total FPA:                 471",
    "Grand Total:               8567",
    "",
    "PAYABLE WITHIN DUE DATE:   8567",
    "L.P SURCHARGE:             339 / 678",
    "PAYABLE AFTER DUE DATE (Till 01--CT):    8906",
    "PAYABLE AFTER DUE DATE (After 01--CT):   9245",
    "",
    "BILL HISTORY  (MONTH | STATUS | UNITS | BILL (RS.) | PAYMENT (RS.))",
    "SEP25 EX 179 2179 2179",
    "OCT25 EX 192 2377 2476",
    "NOV25 EX 191 2547 2547",
    "DEC25 EX 189 2780 2780",
    "JAN26 EX 182 2705 2705",
    "FEB26 EX 182 2871 2871",
    "MAR26 EX 201 10410 10410",
    "APR26   165 7783 7783",
    "MAY26   192 8520 8520",
    "JUN26 EX 179 8026 8026",
    "JUL26 EX 191 8027 8027",
    "AUG26 EX 185 7895 7895",
]


def make_bill(path: Path) -> None:
    img = Image.new("RGB", (900, 1100), "white")
    draw = ImageDraw.Draw(img)
    y = 40
    for line in LINES:
        size = 26 if line.isupper() and "COMPANY" in line else 20
        draw.text((60, y), line, fill="black", font_size=size)
        y += 42 if line == "" else 36
    draw.rectangle([40, 20, 860, 1080], outline="black", width=3)
    img.save(path)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    img_path = OUT_DIR / "sample_bill.png"
    make_bill(img_path)
    print(f"Sample bill image written: {img_path}")

    labels = {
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
    labels_path = OUT_DIR / "sample_bill.labels.json"
    labels_path.write_text(json.dumps(labels, indent=2), encoding="utf-8")
    print(f"Ground-truth labels written: {labels_path}")


if __name__ == "__main__":
    main()
