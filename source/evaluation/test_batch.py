"""
Offline test for core.batch: a mocked LLM, real CSV and Excel round-trips.

Verifies that:
- append_bill() writes the extracted attributes as a CSV row
- answer_questions() answers only the rows whose image column matches the
  processed filename and writes answers back into the right columns/cells

Usage:
    python -m evaluation.test_batch
"""

from __future__ import annotations

import csv
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import core.batch as batch  # noqa: E402
from config.attributes import empty_bill  # noqa: E402


def main() -> None:
    # Mock the LLM so the test runs fully offline (no Ollama / no API key).
    import core.qa

    core.qa.answer_question = lambda q, b, h=None: f"MOCK ANSWER to: {q}"

    record = empty_bill()
    record.update({"bill_month": "SEP26", "grand_total": 12345.0,
                   "connection_type": "STANDARD"})

    with tempfile.TemporaryDirectory() as tmp:
        # ---- 1. bill CSV append ------------------------------------------
        bill_csv = str(Path(tmp) / "extracted_bills.csv")
        path = batch.append_bill(bill_csv, "bill1.jpg", record)
        text = path.read_text(encoding="utf-8-sig")
        assert "bill1.jpg" in text, text
        assert "SEP26" in text and "12345.0" in text, text
        assert "bill_history" in text and "extracted_at" in text, text
        # second append must not duplicate the header
        batch.append_bill(bill_csv, "bill2.jpg", record)
        lines = text.count("\n")  # not used, just keep header assertion below
        full = path.read_text(encoding="utf-8-sig")
        assert full.count("image,bill_month") == 1, full
        print("[1] append_bill: JSON row appended, single header")

        # ---- 2. CSV questions round-trip ----------------------------------
        qa_csv = Path(tmp) / "questions.csv"
        qa_csv.write_text(
            "image,question,answer,question2,answer2\n"
            "bill1.jpg,What is the grand total?,,When is the due date?,\n"
            "other.jpg,Unrelated question?,,,\n",
            encoding="utf-8")
        results = batch.answer_questions(str(qa_csv), "bill1.jpg", record)
        assert len(results) == 2, results
        assert results[0][0] == "What is the grand total?", results
        out = qa_csv.read_text(encoding="utf-8-sig").strip().splitlines()
        assert "MOCK ANSWER to: What is the grand total?" in out[1], out
        assert "MOCK ANSWER to: When is the due date?" in out[1], out
        assert "MOCK" not in out[2], f"answered the wrong row: {out[2]}"
        print("[2] CSV questions: matched only bill1.jpg, answers written back")

        # ---- 3. Excel questions round-trip ---------------------------------
        from openpyxl import Workbook, load_workbook

        xlsx = Path(tmp) / "questions.xlsx"
        wb = Workbook()
        ws = wb.active
        ws.append(["image", "question", "answer"])
        ws.append(["bill1.jpg", "What is the grand total?", None])
        ws.append(["other.jpg", "Unrelated question?", None])
        wb.save(xlsx)

        results = batch.answer_questions(str(xlsx), "bill1.jpg", record)
        assert len(results) == 1, results
        wb2 = load_workbook(xlsx)
        ws2 = wb2.active
        assert ws2.cell(row=2, column=3).value == "MOCK ANSWER to: What is the grand total?"
        assert ws2.cell(row=3, column=3).value is None, "answered the wrong row"
        print("[3] Excel questions: answer written into the matching cell")

        # ---- 4. challenge level1 CSV (bill_id,json with doubled quotes) ------
        l1 = Path(tmp) / "level1.csv"
        batch.append_level1(str(l1), "KESC_0008",
                            {"provider": "KE", "grand_total": 100})
        # re-extracting the same bill must UPDATE its row, not duplicate it
        batch.append_level1(str(l1), "KESC_0008",
                            {"provider": "KE", "grand_total": 200})
        batch.append_level1(str(l1), "IESCO_0002",
                            {"provider": "IESCO", "grand_total": 300})
        lines = l1.read_text(encoding="utf-8-sig").strip().splitlines()
        assert lines[0] == "bill_id,json", lines
        assert lines[1] == ('KESC_0008,"{""provider"":""KE"",'
                            '""grand_total"":200}"'), lines
        assert len(lines) == 3, f"duplicate row not replaced: {lines}"
        # and it must parse back into the exact JSON
        with l1.open("r", newline="", encoding="utf-8-sig") as handle:
            parsed = {r["bill_id"]: r["json"] for r in csv.DictReader(handle)}
        import json as _json
        assert _json.loads(parsed["KESC_0008"])["grand_total"] == 200
        assert _json.loads(parsed["IESCO_0002"])["provider"] == "IESCO"
        print("[4] level1 CSV: exact bill_id,json format, updates on re-extract")

        # ---- 5. missing image column fails loudly ---------------------------
        bad = Path(tmp) / "bad.csv"
        bad.write_text("foo,question,answer\n", encoding="utf-8")
        try:
            batch.answer_questions(str(bad), "bill1.jpg", record)
        except ValueError as exc:
            assert "image column" in str(exc)
            print("[5] Missing image column: clear error raised")
        else:
            raise AssertionError("expected ValueError for missing image column")


        # ---- 6. level-2 challenge answering ---------------------------------

        # ---- 6. level-2 challenge answering ---------------------------------
        l1 = Path(tmp) / "l1.csv"
        batch.append_level1(str(l1), "KESC_0008", {"grand_total": 500})
        batch.append_level1(str(l1), "IESCO_0002", {"grand_total": 100})
        l2 = Path(tmp) / "l2.csv"
        l2.write_text(
            "bill_id,question_id,question,answer\n"
            "KESC_0008,Q1,How much is the bill?,\n"
            "IESCO_0002,Q1,How much is the bill?,\n"
            "IESCO_0002,Q2,How many units?,pre-filled\n"
            "UNKNOWN_0001,Q1,Orphan question?,\n",
            encoding="utf-8")

        import core.qa as _qa

        original = _qa.answer_question
        calls: list[str] = []

        def _mock_qa(q, b, h=None):  # noqa: ANN001, ANN003
            calls.append(q)
            return f"ANSWER({q}|{b.get('grand_total')})"

        _qa.answer_question = _mock_qa
        try:
            results = batch.answer_level2(str(l2), str(l1))
        finally:
            _qa.answer_question = original
        assert len(results) == 2, results
        assert results[0][0] == "KESC_0008" and results[1][0] == "IESCO_0002"
        rows = list(csv.DictReader(l2.open(encoding="utf-8-sig")))
        assert rows[0]["answer"] == "ANSWER(How much is the bill?|500)", rows[0]
        assert rows[1]["answer"] == "ANSWER(How much is the bill?|100)", rows[1]
        assert rows[2]["answer"] == "pre-filled", "answered row was redone!"
        assert rows[3]["answer"] == "", "orphan bill row was answered!"
        print("[6] level2 CSV: right rows answered, answered rows kept")

        # idempotent: re-running with no unanswered rows makes zero LLM calls
        batch.answer_level2(str(l2), str(l1))
        assert calls  # sanity: the mock was actually invoked in the first run
        n_before = len(calls)
        batch.answer_level2(str(l2), str(l1))
        assert len(calls) == n_before, "re-run repeated LLM calls!"
        print("[7] level2 CSV idempotency: re-run makes zero LLM calls")

    print("\nBATCH TEST PASSED — bill CSV append, level1 submission CSV, "
      "CSV/Excel Q&A round-trips all OK.")


if __name__ == "__main__":
    main()