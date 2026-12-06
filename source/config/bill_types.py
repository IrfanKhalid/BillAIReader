"""
Per-utility extraction instructions for the five Pakistani bill layouts the
pipeline handles:

    iesco              IESCO printed bill, 12-month table in two side-by-side
                       blocks
    ke                 K-Electric standard bill: 13-month usage BAR CHART +
                       3-row MM/YY payment table
    ke_net_metered     K-Electric NM (solar prosumer): same charts plus
                       Import Energy rows and Net Metering Benefit
    lesco              LESCO printed/photographed bill, standard table
                       (also commercial tariffs)
    lesco_net_metered  LESCO "NET METERING CONNECTION": negative (export)
                       history units, multiple meter rows, CR credit totals
    generic            anything we cannot classify

detect_bill_type() classifies from OCR keywords - deterministic and free,
so each prompt stays short and focused instead of one mega-prompt.
"""

from __future__ import annotations

_IESCO = """
This is an IESCO bill.
- The BILL HISTORY table is printed as TWO side-by-side blocks of 6 months.
  Read the LEFT block top-to-bottom first (e.g. Sep25..Feb26), then continue
  with the RIGHT block (Mar26..Aug26). The final row must be the current
  bill month. STATUS "EX" means paid; a blank PAYMENT cell means 0.
- Rows after the history ("Deferred Amount", "Outstanding Installments") are
  NOT months - never include them.
- "Category" (Protected / Unprotected) is the bill category; "STATUS CURR"
  in the consumer block is the account status, not a payment status.
"""

_KE = """
This is a K-Electric (KE) bill.
- "13 Month Usage History" is a BAR CHART, not a table. The number printed
  at each bar is that month's units (kWh); month labels under the bars have
  NO year. The chart is headed by two year labels (e.g. "2025" and "2026"):
  months up to the divider belong to the earlier year, months after it to
  the later year. Convert every month to MMMYY (e.g. "Sep25"). The LAST bar
  (current month) must equal the "X units =" figure on the bill - use that
  to sanity-check neighbouring bars; if one bar looks garbled (e.g. a merged
  four-digit number), prefer the value consistent with its neighbours.
- "Billing & Payment History" is a table (MM/YY | Billed Amount | Pay-Date |
  Payment). Convert MM/YY to MMMYY (08/26 -> "Aug26"); set bill_amount and
  payment_amount from it and null for units and status. Pay-Dates may fall
  in the previous year - copy them as printed.
- If a month appears in both the chart and the payment table, output both
  rows - they are merged automatically afterwards.
- There is NO "Grand Total" label: grand_total and current_bill are the
  "Electricity Charges for current month" amount; payable_within_due_date is
  the "Amount Due". "Previous Dues" is arrears. "Opening Balance" must NOT
  be used (it is cleared by Payments/Adjustment). LPS 5% -> Till-CT payable,
  LPS 10% -> After-CT payable; lp_surcharge is the "5% / 10%" pair.
"""

_KE_NM = """
- This is a NET-METERED (solar prosumer) KE connection: Customer Type "NM",
  or a Net Metering Benefit / Import Energy section is present. Set
  connection_type to "NET-METERED".
- units_consumed is the "X units =" total (Energy Off Peak + Energy Peak).
  The "Import Energy" rows are EXPORTED units - never use them as
  consumption and never as bill_history units (chart bars are consumption).
- If Amount Due is Rs. 0 the payable_within_due_date is 0 (not null). The
  Net Metering Benefit and Outstanding Balance lines are not part of the
  schema - ignore them.
"""

_LESCO = """
This is a LESCO bill (domestic or commercial).
- BILL HISTORY may be photographed or creased: parse only fully readable
  rows; use null for unreadable cells and never invent rows. STATUS "EX"
  means paid; blank PAYMENT means 0.
- Stamp / watermark fragments (bank stamps, OCR noise like "Need" or
  "Standi") are not bill data - ignore them.
- A cell like "39411/2" holds two stacked values: arrears = 39411,
  installment = 2 (numeric fields take the first value).
"""

_LESCO_NM = """
- This is a LESCO NET-METERED connection (the bill states "NET METERING
  CONNECTION"). Set connection_type to "NET-METERED".
- BILL HISTORY units can be NEGATIVE (exported units): keep the minus sign.
- METER INFO may list several meter rows with MF. previous_reading and
  present_reading come from the row with the largest UNITS value;
  units_consumed is the SUM of the UNITS values of all rows.
- Amounts may end in "CR" (credit): they are negative (54770CR -> -54770).
  "NOT TO BE PAID" means the payable amounts are null.
"""

_GENERIC = """
Unrecognised layout: parse any bill-history table or chart that is present
using the general rules above; use null for anything uncertain.
"""

_INSTRUCTIONS = {
    "iesco": _IESCO,
    "ke": _KE,
    "ke_net_metered": _KE + _KE_NM,
    "lesco": _LESCO,
    "lesco_net_metered": _LESCO + _LESCO_NM,
    "generic": _GENERIC,
}


_NM_MARKERS = ("net metering", "net-metering", "import energy",
               "net metering benefit", "net metering connection")

# (marker, weight): full utility names outweigh bare acronyms so that stray
# OCR noise like a "www.lesco.com.pk" footer on an IESCO bill cannot
# out-vote "ISLAMABAD ELECTRIC SUPPLY COMPANY".
_MARKERS: dict[str, tuple[tuple[str, int], ...]] = {
    "ke": (("k-electric", 4), ("k electric", 3), ("ke ntn", 3),
           ("scan with banking app", 2), ("13 month", 1)),
    "lesco": (("lahore electric", 4), ("lesco", 1)),
    "iesco": (("islamabad electric", 4), ("iesco", 1)),
}


def detect_bill_type(ocr_text: str) -> str:
    """Classify the bill layout from OCR keywords (deterministic, no LLM)."""
    text = (ocr_text or "").lower()
    scores = {name: sum(weight * text.count(marker) for marker, weight in markers)
              for name, markers in _MARKERS.items()}
    provider = max(scores, key=lambda name: scores[name])
    if scores[provider] == 0:
        return "generic"

    net_metered = any(marker in text for marker in _NM_MARKERS)
    if provider == "ke":
        return "ke_net_metered" if net_metered else "ke"
    if provider == "lesco":
        return "lesco_net_metered" if net_metered else "lesco"
    return "iesco"


def type_instructions(bill_type: str) -> str:
    """Instruction block for the given bill type (falls back to generic)."""
    return _INSTRUCTIONS.get(bill_type, _GENERIC)
