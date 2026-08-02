import json
from uuid import UUID

from test_form_tool_contract import can_resubmit


def _response():
    return {
        "created_at": "2",
        "event_type": "function_call_response",
        "prompt": json.dumps({
            "status": "needs_input",
            "accepted": {},
            "missing": [
                {"field_id": "customer_phone", "label": "Teléfono", "type": "phone"},
                {"field_id": "product_photos", "label": "Fotos del producto", "type": "files"},
            ],
            "invalid": [],
            "repeated_submission": True,
        }),
        "extra_params": {"tool_name": "SendPipelineDataFn"},
    }


def test_unrelated_message_does_not_unlock():
    inbound = {"created_at": "3", "event_type": "received_email", "extra_params": {"body": "Muchas gracias"}}
    assert can_resubmit([_response(), inbound], "received_email") is False


def test_phone_and_attachment_unlock_as_relevant_updates():
    phone = {"created_at": "3", "event_type": "received_email", "extra_params": {"body": "+56 9 1234 5678"}}
    attachment = {"created_at": "3", "event_type": "received_email", "extra_params": {"attachments": ["file-1"]}}
    assert can_resubmit([_response(), phone], "received_email") is True
    assert can_resubmit([_response(), attachment], "received_email") is True


def test_confirmation_requires_matching_preceding_outbound_question():
    confirmation = {"created_at": "4", "event_type": "received_email", "extra_params": {"body": "Sí"}}
    assert can_resubmit([_response(), confirmation], "received_email") is False

    question = {
        "created_at": "3",
        "event_type": "email_to_user",
        "extra_params": {"body": "¿Confirmas el teléfono y las fotos del producto?"},
    }
    assert can_resubmit([_response(), question, confirmation], "received_email") is True


def test_single_missing_field_unrelated_thanks_stays_blocked():
    response = _response()
    result = json.loads(response["prompt"])
    result["missing"] = [{"field_id": "quantity", "label": "Cantidad", "type": "number"}]
    response["prompt"] = json.dumps(result)
    inbound = {"created_at": "3", "event_type": "received_email", "extra_params": {"body": "Gracias"}}
    assert can_resubmit([response, inbound], "received_email") is False


def test_multiple_requested_fields_retain_question_for_natural_numeric_reply():
    response = _response()
    result = json.loads(response["prompt"])
    result["missing"] = [
        {"field_id": "quantity", "label": "Cantidad", "type": "number", "question": "¿Cuántas unidades?"},
        {"field_id": "resolution", "label": "Resolución", "type": "selection", "options": ["CAMBIO", "DEVOLUCION"]},
    ]
    response["prompt"] = json.dumps(result)
    inbound = {"created_at": "3", "event_type": "received_email", "extra_params": {"body": "12 unidades"}}
    assert can_resubmit([response, inbound], "received_email") is True


def test_watermark_requires_later_relevant_persisted_inbound():
    watermark_id = UUID("11111111-1111-4111-8111-111111111111")
    watermark = {"created_at": "5", "event_type": "received_email", "event_id": watermark_id, "extra_params": {"body": "11 unidades"}}
    state = {
        "status": "needs_input",
        "user_event_watermark": watermark_id,
        "missing": [{"field_id": "quantity", "label": "Cantidad", "type": "number"}],
        "repeated_submission": True,
    }
    assert can_resubmit([watermark], "received_email", state) is False
    newer = {"created_at": "6", "event_type": "received_email", "event_uuid": "user-6", "extra_params": {"body": "12 unidades"}}
    assert can_resubmit([watermark, newer], "received_email", state) is True
    assert can_resubmit([newer], "received_email", state) is False


def test_empty_watermark_allows_initial_form_submission():
    state = {
        "status": "needs_input",
        "user_event_watermark": "",
        "missing": [{"field_id": "quantity", "label": "Cantidad", "type": "number"}],
        "repeated_submission": False,
    }

    assert can_resubmit([], "received_whatsapp_message", state) is True

    state["repeated_submission"] = True
    assert can_resubmit([], "received_whatsapp_message", state) is False

    state["repeated_submission"] = False
    state["user_event_watermark"] = {}
    assert can_resubmit([], "received_whatsapp_message", state) is False
