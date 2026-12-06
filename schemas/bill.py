"""
Pydantic schema for the extracted electricity-bill JSON.

Fields mirror config.attributes.ATTRIBUTE_LIST one-to-one; if you add an
attribute there, add the field here (the extractor UI renders dynamically,
but Pydantic fields must be declared explicitly for validation).
"""

from __future__ import annotations

import re
from typing import Any, ClassVar, Optional

from pydantic import BaseModel, Field, field_validator


class BillHistoryEntry(BaseModel):
    """One row of the 12-month BILL HISTORY table printed on the bill.

    Values are cleaned tolerantly: LLM/OCR junk like 'B654', 'PAYMENT (RS)' or
    '1,234 Rs' must never fail validation -- unparseable cells become None and
    the row is filtered out later by core.extractor.sanitize_history.
    """

    model_config = {"extra": "ignore", "str_strip_whitespace": True}

    month: Optional[str] = None
    status: Optional[str] = None
    units: Optional[float] = None
    bill_amount: Optional[float] = None
    payment_amount: Optional[float] = None

    NUMERIC: ClassVar[frozenset[str]] = frozenset({"units", "bill_amount", "payment_amount"})

    # words that legitimately accompany numbers on bills
    _UNIT_WORDS: ClassVar[re.Pattern] = re.compile(
        r"\b(rs|pkr|kwh|units?|amount|bill|payment|total)\b\.?", re.IGNORECASE)

    @field_validator("*", mode="before")
    @classmethod
    def _clean(cls, v: Any, info) -> Any:  # noqa: ANN001
        if info.field_name in cls.NUMERIC:
            if v is None:
                return None
            if isinstance(v, (int, float)):
                return float(v)
            s = str(v).replace(",", "").strip()
            credit = s.upper().endswith("CR")     # e.g. '54770CR' = credit
            if credit:
                s = s[:-2]
            cleaned = cls._UNIT_WORDS.sub(" ", s)
            if re.search(r"[A-Za-z]", cleaned):
                # stray letters (e.g. 'B654', 'MP26', 'G4(RS)') => OCR junk
                return None
            match = re.search(r"-?\d+(?:\.\d+)?", cleaned)
            if not match:
                return None
            value = float(match.group(0))
            return -abs(value) if credit else value
        if isinstance(v, str):
            v = v.strip()
            return v or None
        return v


class BillData(BaseModel):
    """Validated record of one electricity bill."""

    model_config = {"extra": "ignore", "str_strip_whitespace": True}

    # ---------- header / dates ----------
    bill_month: Optional[str] = Field(default=None, description="Billing month, e.g. SEP 26")
    issue_date: Optional[str] = Field(default=None, description="Bill issue date")
    reading_date: Optional[str] = Field(default=None, description="Meter reading date")
    due_date: Optional[str] = Field(default=None, description="Payment due date")
    # ---------- consumer block ----------
    reference_no: Optional[str] = None
    consumer_id: Optional[str] = None
    consumer_name: Optional[str] = None
    consumer_address: Optional[str] = None
    category: Optional[str] = None
    tariff_category: Optional[str] = None
    tariff: Optional[str] = None
    san_load: Optional[float] = None
    # ---------- meter block ----------
    meter_no: Optional[str] = None
    meter_factor: Optional[float] = None
    previous_reading: Optional[float] = None
    present_reading: Optional[float] = None
    units_consumed: Optional[float] = None
    # ---------- charges breakdown (Rs.) ----------
    total_electricity_charges: Optional[float] = None
    subsidies: Optional[float] = None
    net_electricity_charges: Optional[float] = None
    taxes: Optional[float] = None
    current_bill: Optional[float] = None
    arrears: Optional[float] = None
    installment: Optional[float] = None
    adjustments: Optional[float] = None
    we_credit: Optional[float] = None
    lock_open_credit: Optional[float] = None
    total_fpa: Optional[float] = None
    grand_total: Optional[float] = None
    # ---------- payable block ----------
    lp_surcharge: Optional[str] = None
    payable_within_due_date: Optional[float] = None
    payable_after_due_date_till_ct: Optional[float] = None
    payable_after_due_date_after_ct: Optional[float] = None
    # ---------- connection type ----------
    connection_type: Optional[str] = None
    # ---------- 12-month history table ----------
    bill_history: list[BillHistoryEntry] = Field(default_factory=list)

    NUMERIC_FIELDS: ClassVar[set[str]] = {
        "san_load", "meter_factor", "previous_reading", "present_reading",
        "units_consumed", "total_electricity_charges", "subsidies",
        "net_electricity_charges", "taxes", "current_bill", "arrears",
        "installment", "adjustments", "we_credit", "lock_open_credit",
        "total_fpa", "grand_total", "payable_within_due_date",
        "payable_after_due_date_till_ct", "payable_after_due_date_after_ct",
    }

    @field_validator("*", mode="before")
    @classmethod
    def _clean(cls, v: Any, info) -> Any:  # noqa: ANN001
        if v is None:
            return None
        if isinstance(v, str):
            v = v.strip()
            if v.lower() in {"", "na", "n/a", "null", "none", "-", "not stated"}:
                return None
        if info.field_name in cls.NUMERIC_FIELDS:
            if isinstance(v, (int, float)):
                return float(v)
            s = str(v).replace(",", "").strip()
            credit = s.upper().endswith("CR")     # '54770CR' = credit
            if credit:
                s = s[:-2].strip()
            for token in ("kwh", "rs", "usd", "$", "€", "£", "pkr", "inr"):
                s = s.replace(token, "").strip()
            if "/" in s:                          # '39411/2' = two stacked values
                s = s.split("/")[0].strip()
            try:
                value = float(s)
            except ValueError:
                return v  # leave as-is; not numeric -> stays None via type coercion
            return -abs(value) if credit else value
        return v

