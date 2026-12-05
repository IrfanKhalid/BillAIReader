"""SQLite persistence for extracted bills (used for history + Q&A + auditing)."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

DB_PATH = Path(__file__).resolve().parent.parent / "data" / "bills.db"


def _connect() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    with _connect() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS bills (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                filename TEXT NOT NULL,
                bill_number TEXT,
                bill_date TEXT,
                total_amount_due REAL,
                payment_status TEXT,
                data_json TEXT NOT NULL,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
            """
        )


def save_bill(filename: str, data: dict[str, Any]) -> int:
    with _connect() as conn:
        cur = conn.execute(
            """
            INSERT INTO bills (filename, bill_number, bill_date, total_amount_due,
                               payment_status, data_json)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                filename,
                data.get("bill_number"),
                data.get("bill_date"),
                data.get("total_amount_due"),
                data.get("payment_status"),
                json.dumps(data, default=str),
            ),
        )
        return int(cur.lastrowid)


def list_bills(limit: int = 50) -> list[dict[str, Any]]:
    with _connect() as conn:
        rows = conn.execute(
            "SELECT * FROM bills ORDER BY created_at DESC, id DESC LIMIT ?", (limit,)
        ).fetchall()
    return [
        {
            "id": r["id"],
            "filename": r["filename"],
            "created_at": r["created_at"],
            **json.loads(r["data_json"]),
        }
        for r in rows
    ]


def get_bill(bill_id: int) -> dict[str, Any] | None:
    with _connect() as conn:
        row = conn.execute("SELECT * FROM bills WHERE id = ?", (bill_id,)).fetchone()
    if row is None:
        return None
    return {"id": row["id"], "filename": row["filename"], **json.loads(row["data_json"])}
