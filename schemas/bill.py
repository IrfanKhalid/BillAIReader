"""
Pydantic schema for the extracted electricity-bill JSON.

Fields mirror config.attributes.ATTRIBUTE_LIST one-to-one; if you add an
attribute there, add the field here (the extractor UI renders dynamically,
but Pydantic fields must be declared explicitly for validation).
"""

from __future__ import annotations

from typing import Any, ClassVar, Optional

from pydantic import BaseModel, Field, field_validator


class BillData(BaseModel):
    """Validated record of one electricity bill."""

    model_config = {"extra": "ignore", "str_strip_whitespace": True}

    bill_number: Optional[str] = Field(default=None, description="Bill/invoice reference number")
    bill_date: Optional[str] = Field(default=None, description="Date bill was issued (YYYY-MM-DD)")
    due_date: Optional[str] = Field(default=None, description="Payment due date (YYYY-MM-DD)")
    billing_period: Optional[str] = Field(default=None, description="Period the bill covers")
    consumer_name: Optional[str] = Field(default=None, description="Consumer full name")
    consumer_address: Optional[str] = Field(default=None, description="Service address")
    meter_number: Optional[str] = Field(default=None, description="Meter serial number")
    previous_reading: Optional[float] = Field(default=None, description="Previous meter reading kWh")
    current_reading: Optional[float] = Field(default=None, description="Current meter reading kWh")
    units_consumed: Optional[float] = Field(default=None, description="Units consumed in kWh")
    tariff_rate: Optional[float] = Field(default=None, description="Rate per kWh")
    energy_charge: Optional[float] = Field(default=None, description="Energy charge before taxes")
    tax_amount: Optional[float] = Field(default=None, description="Total taxes")
    total_amount_due: Optional[float] = Field(default=None, description="Total payable amount")
    payment_status: Optional[str] = Field(default=None, description="PAID / UNPAID / PARTIALLY PAID / NOT STATED")
    provider_name: Optional[str] = Field(default=None, description="Utility company name")

    NUMERIC_FIELDS: ClassVar[set[str]] = {
        "previous_reading", "current_reading", "units_consumed",
        "tariff_rate", "energy_charge", "tax_amount", "total_amount_due",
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
            s = str(v).replace(",", "")
            for token in ("kwh", "rs", "usd", "$", "€", "£", "pkr", "inr"):
                s = s.replace(token, "").strip()
            try:
                return float(s)
            except ValueError:
                return v  # leave as-is; not numeric -> stays None via type coercion
        return v
