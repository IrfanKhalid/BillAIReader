"""
Single source of truth for the electricity-bill attributes we extract.

Every attribute is declared here as a constant. The extractor builds its
prompt from these definitions, the schema validator checks the output,
and the UI renders the results dynamically -- so adding a new attribute
only requires adding one ATTRIBUTES entry.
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
    Attribute("bill_number", "Bill Number", str,
              "Unique invoice/bill reference number printed on the bill, "
              "often labeled 'Bill No', 'Invoice No' or 'Account No'."),
    Attribute("bill_date", "Bill Date", str,
              "Date the bill was issued, usually labeled 'Bill Date' or "
              "'Issue Date'. Format as YYYY-MM-DD if possible."),
    Attribute("due_date", "Due Date", str,
              "Last date to pay without a late fee, labeled 'Due Date' or "
              "'Pay Before'. Format as YYYY-MM-DD if possible."),
    Attribute("billing_period", "Billing Period", str,
              "The period the bill covers, e.g. '01-Jan-2026 to 31-Jan-2026'."),
    Attribute("consumer_name", "Consumer Name", str,
              "Full name of the customer/consumer the bill is addressed to."),
    Attribute("consumer_address", "Consumer Address", str,
              "Service/mailing address of the consumer."),
    Attribute("meter_number", "Meter Number", str,
              "Meter serial number on the bill."),
    Attribute("previous_reading", "Previous Reading", float,
              "Previous meter reading in kWh."),
    Attribute("current_reading", "Current Reading", float,
              "Current meter reading in kWh."),
    Attribute("units_consumed", "Units Consumed", float,
              "Electricity units consumed in kWh (current minus previous reading "
              "when not stated directly)."),
    Attribute("tariff_rate", "Tariff Rate", float,
              "Price per unit/kWh applied on the bill."),
    Attribute("energy_charge", "Energy Charge", float,
              "Charge for consumed energy before taxes and surcharges."),
    Attribute("tax_amount", "Tax Amount", float,
              "Total taxes applied (VAT/GST/electricity duty etc.)."),
    Attribute("total_amount_due", "Total Amount Due", float,
              "Final payable amount including all charges and taxes."),
    Attribute("payment_status", "Payment Status", str,
              "One of: PAID, UNPAID, PARTIALLY PAID, or NOT STATED if no status "
              "is visible on the bill."),
    Attribute("provider_name", "Provider Name", str,
              "Name of the electricity utility/company that issued the bill."),
]

# Frozen dict-like constant: {key: Attribute}
ATTRIBUTES: dict[str, Attribute] = {a.name: a for a in ATTRIBUTE_LIST}

# Ordered list of keys, used everywhere iteration is needed.
ATTRIBUTE_KEYS: list[str] = [a.name for a in ATTRIBUTE_LIST]


def schema_hint() -> str:
    """Human-readable JSON schema fragment injected into the extraction prompt."""
    lines = ["{"]
    for a in ATTRIBUTE_LIST:
        t = "number" if a.type in (int, float) else "string"
        lines.append(f'  "{a.name}": <{t}>   // {a.description}')
    lines.append("}")
    return "\n".join(lines)


def empty_bill() -> dict[str, Any]:
    """Blank record matching the schema (handy for UI/tests)."""
    return {a.name: (None if a.required else None) for a in ATTRIBUTE_LIST}
