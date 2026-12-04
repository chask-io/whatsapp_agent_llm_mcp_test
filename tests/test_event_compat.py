"""Tests for contact-only WhatsApp event compatibility."""

from copy import deepcopy
import importlib.util
import sys
from pathlib import Path

import pytest
from pydantic import BaseModel, ValidationError

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

_EVENT_COMPAT_PATH = Path(__file__).resolve().parents[1] / "src/backend/event_compat.py"
_EVENT_COMPAT_SPEC = importlib.util.spec_from_file_location(
    "event_compat_under_test", _EVENT_COMPAT_PATH
)
_EVENT_COMPAT = importlib.util.module_from_spec(_EVENT_COMPAT_SPEC)
_EVENT_COMPAT_SPEC.loader.exec_module(_EVENT_COMPAT)
validate_orchestration_event = _EVENT_COMPAT.validate_orchestration_event


class _Customer(BaseModel):
    uuid: str
    name: str
    email: str
    phone: str | None = None


class _Organization(BaseModel):
    organization_id: str
    organization_name: str


class _Event(BaseModel):
    event_id: str
    event_type: str
    connection_key: str
    organization: _Organization
    customer: _Customer | None = None
    source: str
    target: str | None = None
    prompt: str | None = None
    extra_params: dict = {}


def _event(*, customer="absent"):
    payload = {
        "event_id": "event-1",
        "event_type": "received_whatsapp_message",
        "connection_key": "connection-1",
        "organization": {
            "organization_id": "org-1",
            "organization_name": "Transportes Negrete",
        },
        "source": "whatsapp",
        "target": "orchestrator",
        "prompt": "Hola",
        "extra_params": {},
    }
    if customer != "absent":
        payload["customer"] = customer
    return payload


def test_null_email_preserves_contact_and_identity_fields():
    payload = _event(
        customer={
            "uuid": "customer-1",
            "name": "Contacto WhatsApp",
            "email": None,
            "phone": "+56900000000",
        }
    )

    event = validate_orchestration_event(payload, _Event)

    assert event.customer.email == ""
    assert event.customer.uuid == "customer-1"
    assert event.customer.phone == "+56900000000"
    assert event.organization.organization_id == "org-1"


def test_absent_email_preserves_contact_and_absence_truth():
    event = validate_orchestration_event(
        _event(
            customer={
                "uuid": "customer-1",
                "name": "Contacto WhatsApp",
                "phone": "+56900000000",
            }
        ),
        _Event,
    )

    assert event.customer.email == ""
    assert event.customer.name == "Contacto WhatsApp"


def test_valid_email_passes_through_without_normalization():
    payload = _event(
        customer={
            "uuid": "customer-1",
            "name": "Contacto",
            "email": "person@example.com",
            "phone": "+56900000000",
        }
    )
    original = deepcopy(payload)

    event = validate_orchestration_event(payload, _Event)

    assert event.customer.email == "person@example.com"
    assert payload == original


def test_invalid_email_shaped_string_is_not_faked_or_rewritten():
    payload = _event(
        customer={
            "uuid": "customer-1",
            "name": "Contacto",
            "email": "not-an-email",
            "phone": "+56900000000",
        }
    )

    event = validate_orchestration_event(payload, _Event)

    assert event.customer.email == "not-an-email"


@pytest.mark.parametrize("email", [123, False, [], {}])
def test_invalid_non_string_email_is_rejected(email):
    with pytest.raises(ValidationError):
        validate_orchestration_event(
            _event(
                customer={
                    "uuid": "customer-1",
                    "name": "Contacto",
                    "email": email,
                    "phone": "+56900000000",
                }
            ),
            _Event,
        )


def test_missing_required_customer_identity_still_fails():
    with pytest.raises(ValidationError):
        validate_orchestration_event(
            _event(customer={"email": None, "phone": "+56900000000"}),
            _Event,
        )
