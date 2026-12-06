"""
CSV / Excel plumbing for batch Q&A.

1. append_bill()      - appends one extracted bill (flat attributes + the
                        bill_history array as a JSON string), Inside the quoted CSV cell, every quotation mark is doubled, as a new row of
                        the bill CSV configured via BILL_CSV in .env.
2. answer_questions() - reads the questions file configured via QA_CSV in .env
                        (CSV or Excel), finds every row whose image column
                        matches the processed bill image, asks the configured
                        LLM (provider chosen by LLM_PROVIDER in .env) every
                        question found in that row, and writes each answer
                        back into the matching answer column of that row.

Question columns are any header starting with "question" (e.g. "question",
"question1", "question_due_date"); the answer is written to the same header
with "question" replaced by "answer" (the answer column is created on save
if it does not exist yet).
"""

from __future__ import annotations

import csv
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent      # .../source/
SUBMISSION_ROOT = PROJECT_ROOT.parent                      # submission root

# header names accepted for the image-matching column
_IMAGE_HEADERS = {"image", "image_file", "image_name", "filename", "file",
                  "bill_image", "bill_image_name"}


def resolve_path(path_str: str) -> Path:
    """
    Resolve a configured path.

    Absolute paths are kept. Relative paths starting with 'output/' resolve
    against the submission root (../ from source/), so the deliverables stay
    at <submission>/output/; everything else resolves against the source
    folder (code, data/, uploads/).
    """
    path = Path(path_str)
    if path.is_absolute():
        return path
    if path.parts and path.parts[0] == "output":
        return SUBMISSION_ROOT / path
    return PROJECT_ROOT / path


def _resolve(path_str: str) -> Path:
    """Internal alias kept for readability inside this module."""
    return resolve_path(path_str)


def _image_header(headers: list[str]) -> str:
    for header in headers:
        if header.strip().lower() in _IMAGE_HEADERS:
            return header
    raise ValueError(
        "Questions file has no image column - add one of these headers: "
        + ", ".join(sorted(_IMAGE_HEADERS))
    )


def _question_answer_pairs(headers: list[str]) -> list[tuple[str, str]]:
    """[(question_header, answer_header), ...] for every question column."""
    pairs = []
    for header in headers:
        if header.strip().lower().startswith("question"):
            answer_header = (header.replace("question", "answer")
                                   .replace("Question", "Answer"))
            pairs.append((header, answer_header))
    return pairs


# ------------------------------------------------------------------ bill CSV
def append_bill(bill_csv: str, filename: str, record: dict[str, Any]) -> Path:
    """Append one extracted bill as a CSV row; returns the CSV path."""
    from config.attributes import ATTRIBUTE_KEYS

    path = _resolve(bill_csv)
    path.parent.mkdir(parents=True, exist_ok=True)

    row: dict[str, Any] = {"image": filename}
    row.update({key: record.get(key) for key in ATTRIBUTE_KEYS})
    row["bill_history"] = json.dumps(record.get("bill_history") or [],
                                     default=str, ensure_ascii=False)
    row["extracted_at"] = datetime.now().isoformat(timespec="seconds")

    fieldnames = ["image", *ATTRIBUTE_KEYS, "bill_history", "extracted_at"]
    is_new = not path.exists() or path.stat().st_size == 0
    with path.open("a", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        if is_new:
            writer.writeheader()
        writer.writerow(row)
    logger.info("Appended extracted bill for %s to %s", filename, path.name)
    return path


def write_csv_atomic(path: Path, fieldnames: list[str], rows: list[dict]) -> Path:
    """
    Write a CSV safely: build a temp file, then swap it in. If the target is
    locked (open in Excel / LibreOffice), fall back to '<stem>.updated<suffix>'
    next to it instead of failing the whole run. Returns the path actually
    written.
    """
    import os

    tmp = path.with_name(path.stem + ".tmp" + path.suffix)
    with tmp.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames,
                                extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    try:
        os.replace(tmp, path)
        return path
    except PermissionError:
        fallback = path.with_name(path.stem + ".updated" + path.suffix)
        os.replace(tmp, fallback)
        logger.warning(
            "%s is locked (open in Excel / LibreOffice?) - wrote %s instead; "
            "close the app and copy it over %s when convenient",
            path.name, fallback.name, path.name)
        return fallback


# ------------------------------------------------------- challenge level 1 CSV
def append_level1(level1_csv: str, bill_id: str, record: dict[str, Any]) -> Path:
    """
    Write (or replace) one bill in the challenge submission CSV:

        bill_id,json
        KESC_0008,"{""provider"":""KE"",""grand_total"":100,...}"

    Each bill's full JSON goes into a single quoted cell; the csv module
    doubles every quotation mark inside the cell automatically. The JSON is
    compact (no spaces). Re-extracting a bill_id updates its row instead of
    adding a duplicate. Returns the CSV path.
    """
    path = _resolve(level1_csv)
    path.parent.mkdir(parents=True, exist_ok=True)

    rows: dict[str, str] = {}                 # dict preserves insertion order
    if path.exists():
        with path.open("r", newline="", encoding="utf-8-sig") as handle:
            for row in csv.DictReader(handle):
                key = (row.get("bill_id") or "").strip()
                if key:
                    rows[key] = row.get("json") or ""
    rows[bill_id] = json.dumps(record, ensure_ascii=False, separators=(",", ":"))

    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(["bill_id", "json"])
        for key, payload in rows.items():
            writer.writerow([key, payload])
    logger.info("Wrote %s to %s (%d bills in file)", bill_id, path.name, len(rows))
    return path


# ----------------------------------------------------------------- Q&A file
def answer_questions(qa_csv: str, image_name: str, record: dict[str, Any],
                     history: list[dict[str, Any]] | None = None
                     ) -> list[tuple[str, str]]:
    """
    Answer every question in the questions file whose image column matches
    image_name, writing the answers back into the file.

    Returns [(question, answer), ...] in file order.
    """
    path = _resolve(qa_csv)
    if not path.exists():
        logger.warning("Questions file %s does not exist - skipping", path)
        return []
    if path.suffix.lower() in {".xlsx", ".xlsm"}:
        return _answer_excel(path, image_name, record, history)
    return _answer_csv(path, image_name, record, history)


def _answer_csv(path: Path, image_name: str, record: dict[str, Any],
                history: list[dict[str, Any]] | None) -> list[tuple[str, str]]:
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        headers = list(reader.fieldnames or [])
        rows = [{k: v for k, v in row.items() if k is not None}
                for row in reader]

    image_header = _image_header(headers)
    pairs = _question_answer_pairs(headers)
    target = Path(image_name).name.strip().lower()
    tasks: list[tuple[dict, str, str]] = []   # (row, question, answer_header)

    for row in rows:
        cell = str(row.get(image_header) or "").strip()
        if Path(cell).name.lower() != target:
            continue
        for question_header, answer_header in pairs:
            question = str(row.get(question_header) or "").strip()
            if not question:
                continue
            tasks.append((row, question, answer_header))

    if not tasks:
        return []

    # answer in parallel (LLM calls are I/O-bound); results stay in file order
    answers = _ask_many([t[1] for t in tasks], record, history)
    results: list[tuple[str, str]] = []
    for (row, question, answer_header), answer in zip(tasks, answers):
        row[answer_header] = answer
        results.append((question, answer))

    for _, answer_header in pairs:
        if answer_header not in headers:
            headers.append(answer_header)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=headers,
                                extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    logger.info("Wrote %d answer(s) back to %s", len(results), path.name)
    return results


def _answer_excel(path: Path, image_name: str, record: dict[str, Any],
                  history: list[dict[str, Any]] | None) -> list[tuple[str, str]]:
    try:
        from openpyxl import load_workbook
    except ImportError as exc:
        raise RuntimeError(
            "openpyxl is not installed (needed for Excel question files).\n"
            "Fix: pip install openpyxl"
        ) from exc

    workbook = load_workbook(path)
    sheet = workbook.active
    grid = list(sheet.iter_rows(values_only=True))
    if not grid:
        return []

    headers = ["" if cell is None else str(cell).strip() for cell in grid[0]]
    image_header = _image_header(headers)
    pairs = _question_answer_pairs(headers)
    image_idx = headers.index(image_header)
    target = Path(image_name).name.strip().lower()
    tasks: list[tuple[int, int, str]] = []    # (row_number, answer_col, question)

    for row_number, row in enumerate(grid[1:], start=2):
        cell = row[image_idx] if image_idx < len(row) else None
        if cell is None or Path(str(cell).strip()).name.lower() != target:
            continue
        for question_header, answer_header in pairs:
            q_idx = headers.index(question_header)
            raw = row[q_idx] if q_idx < len(row) else None
            if raw is None or not str(raw).strip():
                continue
            if answer_header not in headers:          # grow the header row
                headers.append(answer_header)
                sheet.cell(row=1, column=len(headers), value=answer_header)
            a_col = headers.index(answer_header) + 1  # openpyxl is 1-based
            tasks.append((row_number, a_col, str(raw).strip()))

    if not tasks:
        return []

    # answer in parallel (LLM calls are I/O-bound); results stay in file order
    answers = _ask_many([t[2] for t in tasks], record, history)
    results: list[tuple[str, str]] = []
    for (row_number, a_col, question), answer in zip(tasks, answers):
        sheet.cell(row=row_number, column=a_col, value=answer)
        results.append((question, answer))

    workbook.save(path)
    logger.info("Wrote %d answer(s) back to %s", len(results), path.name)
    return results


def _ask_many(questions: list[str], record: dict[str, Any],
              history: list[dict[str, Any]] | None) -> list[str]:
    """Answer questions concurrently (single question -> straight call)."""
    if len(questions) <= 1:
        return [_ask(questions[0], record, history)] if questions else []
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=min(8, len(questions))) as pool:
        return list(pool.map(lambda q: _ask(q, record, history), questions))


# --------------------------------------------------------- level-2 challenge
def load_level1(level1_csv: str) -> dict[str, dict[str, Any]]:
    """bill_id -> parsed bill JSON from the level-1 CSV (empty rows skipped)."""
    path = _resolve(level1_csv)
    bills: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return bills
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            key = (row.get("bill_id") or "").strip()
            raw = (row.get("json") or "").strip()
            if not key or not raw:
                continue
            try:
                bills[key] = json.loads(raw)
            except json.JSONDecodeError:
                logger.warning("level1.csv: unparseable JSON for %s - skipped", key)
    return bills


def answer_level2(level2_csv: str, level1_csv: str,
                  only_bill_id: str | None = None,
                  history: list[dict[str, Any]] | None = None,
                  redo: bool = False
                  ) -> list[tuple[str, str, str]]:
    """
    Answer the level-2 challenge questions, writing into the answer column
    of the same row.

    Columns: bill_id, question_id, question, answer. Every row whose answer
    is empty is answered using the bill JSON whose bill_id matches the row
    (loaded from the level-1 CSV). Already-answered rows are kept untouched,
    so re-running never repeats an LLM call; pass redo=True to regenerate
    every row. only_bill_id limits the run to one bill (used right after that
    bill's extraction). Returns [(bill_id, question_id, answer), ...].
    """
    path = _resolve(level2_csv)
    if not path.exists():
        logger.warning("Level-2 file %s does not exist - skipping", path)
        return []

    bills = load_level1(level1_csv)
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        headers = list(reader.fieldnames or [])
        rows = list(reader)
    for column in ("bill_id", "question", "answer"):
        if column not in headers:
            raise ValueError(f"Level-2 file {path.name} has no '{column}' column")

    tasks: list[tuple[dict, str, str, str]] = []   # (row, bill_id, qid, question)
    skipped_bills: set[str] = set()
    for row in rows:
        if not redo and (row.get("answer") or "").strip():
            continue                                # already answered -> keep
        bid = (row.get("bill_id") or "").strip()
        question = (row.get("question") or "").strip()
        if not bid or not question:
            continue
        if bid not in bills:
            skipped_bills.add(bid)
            continue
        if only_bill_id and bid != only_bill_id:
            continue
        tasks.append((row, bid, (row.get("question_id") or "").strip(), question))

    if skipped_bills:
        logger.warning("Level-2: no bill JSON (yet) for %s - rows left unanswered",
                       ", ".join(sorted(skipped_bills)))
    if not tasks:
        return []

    # LLM calls are I/O bound -> answer a few in parallel, order preserved
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=min(6, len(tasks))) as pool:
        answers = list(pool.map(lambda t: _ask(t[3], bills[t[1]], history), tasks))

    results: list[tuple[str, str, str]] = []
    for (row, bid, qid, question), answer in zip(tasks, answers):
        row["answer"] = answer
        results.append((bid, qid, answer))
    written = write_csv_atomic(path, headers, rows)
    logger.info("Level-2: wrote %d answer(s) to %s", len(results), written.name)
    return results


def _ask(question: str, record: dict[str, Any],
         history: list[dict[str, Any]] | None = None) -> str:
    """Answer one question via the configured LLM (Ollama or OpenAI)."""
    from core import qa

    return qa.answer_question(question, record, history)