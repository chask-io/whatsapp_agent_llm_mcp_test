"""Compatibility boundary for persisted orchestration event payloads.

The pinned foundation layer models ``Customer.email`` as a required string,
but WhatsApp contacts can legitimately have no email. Keep the persisted
absence as ``None`` without changing any identity or routing fields.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Type


_MISSING_EMAIL = object()


def validate_orchestration_event(
    event_data: dict[str, Any],
    event_model: Type[Any],
) -> Any:
    """Validate an event while preserving contact-only customer records.

    Only the foundation model's required ``customer.email`` boundary is
    adapted. All other fields use the foundation model's normal validation.
    A non-null email, including an invalid email-shaped string, is passed
    through unchanged so this boundary does not invent identity data or add a
    new email policy. The empty string is an explicit compatibility value for
    the old foundation contract. It is not a guessed address.
    """
    customer_data = event_data.get("customer", _MISSING_EMAIL)
    if not isinstance(customer_data, dict):
        return event_model.model_validate(event_data)

    email = customer_data.get("email", _MISSING_EMAIL)
    if email is not _MISSING_EMAIL and email is not None:
        return event_model.model_validate(event_data)

    # The pinned foundation bridge requires ``email: str`` even for WhatsApp
    # contacts. Normalize only this copied nested field. Never mutate the
    # persisted event dictionary or derive an email from another identity.
    event_for_validation = deepcopy(event_data)
    event_for_validation["customer"]["email"] = ""
    return event_model.model_validate(event_for_validation)
