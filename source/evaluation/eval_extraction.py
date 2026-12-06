"""
Extraction-quality audit: run the extractor over a golden dataset and report
per-field accuracy / precision, writing results to Phoenix as evaluation spans.

Golden dataset layout:
    evaluation/golden_dataset/<bill-name>.txt   raw OCR text (or .json with "ocr_text")
    evaluation/golden_dataset/<bill-name>.labels.json   ground-truth attribute values

Usage:
    python -m evaluation.eval_extraction
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from schemas.bill import BillData  # noqa: E402
from core.tracing import trace_span  # noqa: E402

GOLDEN_DIR = Path(__file__).resolve().parent / "golden_dataset"


def _load_case(case_stem: str) -> tuple[str, dict]:
    text_file = GOLDEN_DIR / f"{case_stem}.txt"
    label_file = GOLDEN_DIR / f"{case_stem}.labels.json"

    if text_file.exists():
        ocr_text = text_file.read_text(encoding="utf-8")
    else:
        blob = json.loads((GOLDEN_DIR / f"{case_stem}.json").read_text(encoding="utf-8"))
        ocr_text = blob.get("ocr_text", json.dumps(blob))

    return ocr_text, json.loads(label_file.read_text(encoding="utf-8"))


def score_case(predicted: dict, expected: dict) -> dict:
    """Per-field comparison. Exact match for strings; 1% relative tolerance for floats."""
    per_field = {}
    for key, truth in expected.items():
        got = predicted.get(key)
        if isinstance(truth, (int, float)) and isinstance(got, (int, float)):
            ok = abs(got - truth) <= max(abs(truth) * 0.01, 0.01)
        else:
            ok = str(got).strip().lower() == str(truth).strip().lower() if truth is not None else got is None
        per_field[key] = {"expected": truth, "predicted": got, "correct": ok}
    return per_field


def main() -> None:
    from core.extractor import extract_with_retry  # local import: heavy deps

    cases = sorted({p.stem for p in GOLDEN_DIR.glob("*.labels.json")})
    if not cases:
        print(f"No golden cases found in {GOLDEN_DIR}. See module docstring for layout.")
        return

    all_scores: dict[str, dict] = {}
    for case in cases:
        print(f"\n=== {case} ===")
        ocr_text, expected = _load_case(case)
        with trace_span("eval.extraction", attributes={"eval.case": case}) as span:
            try:
                bill = extract_with_retry(ocr_text)
                predicted = bill.model_dump()
            except RuntimeError as exc:
                print(f"  EXTRACTION FAILED: {exc}")
                all_scores[case] = {"error": str(exc)}
                continue
            scores = score_case(predicted, expected)
            all_scores[case] = scores
            correct = sum(1 for v in scores.values() if v["correct"])
            print(f"  fields correct: {correct}/{len(scores)}")
            for key, v in scores.items():
                mark = "OK " if v["correct"] else "MISS"
                print(f"  [{mark}] {key:20s} expected={v['expected']!r:25} got={v['predicted']!r}")
            if span:
                span.set_attribute("eval.correct", correct)
                span.set_attribute("eval.total", len(scores))

    # aggregate
    total_fields, correct_fields = 0, 0
    for scores in all_scores.values():
        if "error" in scores:
            continue
        total_fields += len(scores)
        correct_fields += sum(1 for v in scores.values() if v["correct"])
    accuracy = correct_fields / total_fields if total_fields else 0.0
    print("\n================ SUMMARY ================")
    print(f"Extraction field accuracy: {correct_fields}/{total_fields} = {accuracy:.1%}")

    out = Path(__file__).resolve().parent / "last_eval_extraction.json"
    out.write_text(json.dumps(
        {"accuracy": accuracy, "correct": correct_fields, "total": total_fields,
         "cases": all_scores}, indent=2, default=str), encoding="utf-8")
    print(f"Detailed results written to {out}")


if __name__ == "__main__":
    main()
