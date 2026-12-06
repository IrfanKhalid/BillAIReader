"""
Single source of truth for the electricity-bill attributes we extract
(schema aligned with the AI App Challenge level-1 JSON, based on real
Pakistani utility bills: LESCO / IESCO / KESC).

The non-scalar BILL HISTORY table (12 monthly rows) is defined separately
below (BILL_HISTORY_ATTRS) because it is an array, not a flat field.
"""

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Attribute:
    name: str          # canonical key in the output JSON
    label: str         # human readable label for the UI
    type: type         # python type used for the JSON schema hint
    description: str   # tells the LLM what to look for on the bill
    required: bool = True


ATTRIBUTE_LIST = [
    # ---------- header / dates ----------
    Attribute("bill_month", "Bill Month", str,
              "Billing month printed on the bill, e.g. 'SEP 26' or 'Sep-2026'."),
    Attribute("issue_date", "Issue Date", str,
              "Date the bill was printed/issued (e.g. '18 SEP 26')."),
    Attribute("reading_date", "Reading Date", str,
              "Date the meter was read (e.g. '15 SEP 26')."),
    Attribute("due_date", "Due Date", str,
              "Last date to pay without late surcharge (e.g. '28 SEP 26')."),
    # ---------- consumer block ----------
    Attribute("reference_no", "Reference No", str,
              "Consumer reference number, labeled 'REFERENCE NO' or 'Ref No'."),
    Attribute("consumer_id", "Consumer ID", str,
              "Consumer account id, labeled 'CONSUMER ID' or 'Consumer No'."),
    Attribute("consumer_name", "Consumer Name", str,
              "Name of the consumer the bill is addressed to."),
    Attribute("consumer_address", "Consumer Address", str,
              "Consumer's service/mailing address."),
    Attribute("category", "Category", str,
              "Bill category such as 'Protected' / 'Unprotected'."),
    Attribute("tariff_category", "Tariff Category", str,
              "Usage class such as 'Domestic', 'Commercial', 'Industrial'."),
    Attribute("tariff", "Tariff", str,
              "Tariff code printed on the bill, e.g. 'A-1A(01)'."),
    Attribute("san_load", "SAN Load", float,
              "Sanctioned load in kW, labeled 'SAN LOAD'."),
    Attribute("meter_no", "Meter No", str,
              "Meter number, labeled 'METER NO' / 'MTR No' (copy as printed)."),
    Attribute("meter_factor", "Meter Factor (MF)", float,
              "Meter multiplication factor, labeled 'MF' / 'METER FACTOR'."),
    Attribute("previous_reading", "Previous Reading", float,
              "Previous meter reading, labeled 'PREVIOUS READING'."),
    Attribute("present_reading", "Present Reading", float,
              "Current meter reading, labeled 'PRESENT READING'."),
    Attribute("units_consumed", "Units Consumed", float,
              "Units consumed this month in kWh, labeled 'UNITS' "
              "(present minus previous reading when not stated directly)."),
    # ---------- charges breakdown (Rs.) ----------
    Attribute("total_electricity_charges", "Total Electricity Charges", float,
              "Labeled 'Total Electricity Charges' in the charges breakdown."),
    Attribute("subsidies", "Subsidies", float,
              "Government subsidy amount in the charges breakdown."),
    Attribute("net_electricity_charges", "Net Electricity Charges", float,
              "Labeled 'Net Electricity Charges' (after subsidies)."),
    Attribute("taxes", "Taxes", float,
              "Total taxes in the charges breakdown (often with a % figure)."),
    Attribute("current_bill", "Current Bill", float,
              "Labeled 'Current Bill' in the charges breakdown."),
    Attribute("arrears", "Arrears", float,
              "Outstanding amount carried from previous bills."),
    Attribute("installment", "Installment", float,
              "Installment amount on this bill."),
    Attribute("adjustments", "Adjustments", float,
              "Adjustment amounts on this bill."),
    Attribute("we_credit", "W.E Credit", float,
              "Water & Environment credit, labeled 'W.E Credit'."),
    Attribute("lock_open_credit", "Lock Open Credit", float,
              "Credit labeled 'Lock Open Credit' (usually 0)."),
    Attribute("total_fpa", "Total FPA", float,
              "Fuel Price Adjustment total, labeled 'Total FPA' or 'FPA/FCA' "
              "(the Urdu note above the breakdown also states it)."),
    Attribute("grand_total", "Grand Total", float,
              "Final total of the charges breakdown, labeled 'Grand Total'."),
    # ---------- payable block ----------
    Attribute("lp_surcharge", "L.P Surcharge", str,
              "Late payment surcharge figures shown with the payable amounts, "
              "e.g. '339 / 678' (Till CT / After CT)."),
    Attribute("payable_within_due_date", "Payable Within Due Date", float,
              "Amount payable if paid by the due date."),
    Attribute("payable_after_due_date_till_ct", "Payable After Due Date (Till 01-CT)", float,
              "Amount payable after due date but before the next reading, "
              "labeled 'Till 01--CT'."),
    Attribute("payable_after_due_date_after_ct", "Payable After Due Date (After 01-CT)", float,
              "Amount payable after the next reading, labeled 'After 01--CT'."),
    # ---------- connection type ----------
    Attribute("connection_type", "Connection Type", str,
              "'NET-METERED' if the bill shows net metering (solar buyback, "
              "green meter, N/M remarks, export/import units); otherwise "
              "'STANDARD'."),
]

# Frozen dict-like constant: {key: Attribute}
ATTRIBUTES: dict[str, Attribute] = {a.name: a for a in ATTRIBUTE_LIST}

# Ordered list of keys, used everywhere iteration is needed.
ATTRIBUTE_KEYS: list[str] = [a.name for a in ATTRIBUTE_LIST]


# ---------------------------------------------------------------- bill history
@dataclass(frozen=True)
class HistoryAttribute:
    name: str
    description: str


# The 12-month "BILL HISTORY" table printed on LESCO/IESCO/KESC bills.
# Keys mirror the columns: MONTH | STATUS | UNITS | BILL (RS.) | PAYMENT (RS.)
BILL_HISTORY_ATTRS = [
    HistoryAttribute("month", "Billing month code, e.g. 'SEP25' ... 'AUG26' (oldest first)"),
    HistoryAttribute("status", "Status code as printed, e.g. 'EX' (paid/exempt), blank = unpaid"),
    HistoryAttribute("units", "Units consumed that month (kWh)"),
    HistoryAttribute("bill_amount", "Bill amount in Rs. for that month"),
    HistoryAttribute("payment_amount", "Amount paid in Rs. for that month (0 if unpaid)"),
]

BILL_HISTORY_DESCRIPTION = (
    "Parse the 12-month 'BILL HISTORY' table printed on the bill into the "
    "'bill_history' array, one object per row with keys "
    f"{[a.name for a in BILL_HISTORY_ATTRS]}, oldest month first. "
    "Copy month codes verbatim (e.g. 'SEP25'). Use 0 for blank amounts."
)


def _history_row_hint() -> str:
    return "{ " + ", ".join(f'"{a.name}": <value>' for a in BILL_HISTORY_ATTRS) + " }"


def schema_hint() -> str:
    """Human-readable JSON schema fragment injected into the extraction prompt."""
    lines = ["{"]
    for a in ATTRIBUTE_LIST:
        t = "number" if a.type in (int, float) else "string"
        lines.append(f'  "{a.name}": <{t}>   // {a.description}')
    lines.append(f'  "bill_history": [   // {BILL_HISTORY_DESCRIPTION}')
    lines.append(f"    {_history_row_hint()},")
    lines.append("    ... 12 rows total, oldest month first")
    lines.append("  ]")
    lines.append("}")
    return "\n".join(lines)


def empty_bill() -> dict[str, Any]:
    """Blank record matching the schema (handy for UI/tests)."""
    record = {a.name: None for a in ATTRIBUTE_LIST}
    record["bill_history"] = []
    return record
