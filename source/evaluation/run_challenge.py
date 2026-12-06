"""
Batch runner for the AI App Challenge deliverables.

1. OCR + LLM-extract every test bill (images whose filename matches a
   bill_id row in output/level1.csv) and write each bill's JSON into
   output/level1.csv as one single-line, quote-doubled CSV row.
2. Answer every question in output/level2.csv using the matching bill's
   JSON, writing the answer into the answer column of the same row
   (idempotent: already-answered rows are never repeated).

Usage:
    python -m evaluation.run_challenge                  # full run
    python -m evaluation.run_challenge --skip-extract   # only level-2 answers
    python -m evaluation.run_challenge --force          # re-extract everything
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.settings import SETTINGS  # noqa: E402
from core import batch  # noqa: E402
from core.extractor import extract_with_retry  # noqa: E402
from core.ocr import run_ocr  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BILLS_DIR = (PROJECT_ROOT / "evaluation" / "data" / "OneDrive_2026-12-04"
                     / "Challenge - 001" / "test" / "bills")


def _resolve(path_str: str) -> Path:
    """Delegate to core.batch.resolve_path (output/* lives at the submission root)."""
    return batch.resolve_path(path_str)


def _bill_ids(level1_path: Path) -> list[str]:
    ids: list[str] = []
    with level1_path.open("r", newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            bid = (row.get("bill_id") or "").strip()
            if bid:
                ids.append(bid)
    return ids


def main() -> None:
    parser = argparse.ArgumentParser(description="Fill level1.csv + level2.csv")
    parser.add_argument("--bills-dir", default=os.environ.get(
        "CHALLENGE_BILLS_DIR", str(DEFAULT_BILLS_DIR)))
    parser.add_argument("--skip-extract", action="store_true",
                        help="skip extraction, only fill level-2 answers")
    parser.add_argument("--force", action="store_true",
                        help="re-extract even bills already in level1.csv")
    parser.add_argument("--bills", default="",
                        help="comma-separated bill_ids to limit processing "
                             "(e.g. KESC_0002,KESC_0003)")
    parser.add_argument("--redo-answers", action="store_true",
                        help="blank existing level-2 answers for the selected "
                             "bills so they are regenerated from fresh data")
    args = parser.parse_args()

    bills_dir = Path(args.bills_dir)
    level1_path = _resolve(SETTINGS.level1_csv)
    level2_path = _resolve(SETTINGS.level2_csv)
    existing = batch.load_level1(str(level1_path))
    only = {b.strip().upper() for b in args.bills.split(",") if b.strip()}

    if not args.skip_extract:
        todo = []
        for bid in _bill_ids(level1_path):
            if only and bid.upper() not in only:
                continue
            if existing.get(bid) and not args.force:
                print(f"[skip] {bid}: level1 row already filled")
                continue
            images = [p for p in bills_dir.glob(f"{bid}.*")
                      if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
            if not images:
                print(f"[warn] {bid}: no bill image found in {bills_dir}")
                continue
            todo.append((bid, images[0]))

        for i, (bid, image) in enumerate(todo, 1):
            print(f"[{i}/{len(todo)}] {bid}: OCR ({image.name}) + extraction ...",
                  flush=True)
            try:
                ocr = run_ocr(image)
                bill = extract_with_retry("\n".join(ocr["lines"]))
                batch.append_level1(str(level1_path), bid, bill.model_dump())
                print(f"        OK  grand_total={bill.grand_total}  "
                      f"units={bill.units_consumed}", flush=True)
            except Exception as exc:  # noqa: BLE001 - keep going on failures
                print(f"        FAILED: {exc}", flush=True)

    if args.redo_answers:
        print("[redo] regenerating all answers (existing answers overwritten)")

    answered = batch.answer_level2(str(level2_path), str(level1_path),
                                   redo=args.redo_answers)
    counts: dict[str, int] = {}
    for bid, _qid, _answer in answered:
        counts[bid] = counts.get(bid, 0) + 1
    for bid, n in sorted(counts.items()):
        print(f"[answers] {bid}: {n} question(s) answered")
    print(f"\nLevel-2: {len(answered)} answers written to {level2_path.name}")


if __name__ == "__main__":
    main()
