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
    "NATIONAL POWER SUPPLY COMPANY",
    "ELECTRICITY BILL - JANUARY 2026",
    "",
    "Bill No:        KWH-2026-001842",
    "Bill Date:      05/02/2026",
    "Due Date:       25/02/2026",
    "Billing Period: 01/01/2026 to 31/01/2026",
    "",
    "Consumer Name:    Muhammad Irfan",
    "Consumer Address: 42-C, Model Town, Lahore",
    "Meter Number:     MT-88991234",
    "",
    "Previous Reading:  12045 kWh",
    "Current Reading:   12390 kWh",
    "Units Consumed:    345 kWh",
    "Tariff Rate:       18.50 per kWh",
    "Energy Charge:     6382.50",
    "Tax Amount:        1015.00",
    "",
    "TOTAL AMOUNT DUE:  7397.50",
    "Payment Status:    UNPAID",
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
        "bill_number": "KWH-2026-001842",
        "bill_date": "05/02/2026",
        "due_date": "25/02/2026",
        "billing_period": "01/01/2026 to 31/01/2026",
        "consumer_name": "Muhammad Irfan",
        "consumer_address": "42-C, Model Town, Lahore",
        "meter_number": "MT-88991234",
        "previous_reading": 12045.0,
        "current_reading": 12390.0,
        "units_consumed": 345.0,
        "tariff_rate": 18.5,
        "energy_charge": 6382.5,
        "tax_amount": 1015.0,
        "total_amount_due": 7397.5,
        "payment_status": "UNPAID",
        "provider_name": "NATIONAL POWER SUPPLY COMPANY",
    }
    labels_path = OUT_DIR / "sample_bill.labels.json"
    labels_path.write_text(json.dumps(labels, indent=2), encoding="utf-8")
    print(f"Ground-truth labels written: {labels_path}")


if __name__ == "__main__":
    main()
