"""Trusted-input retry policy and prompt-safe form-state projection."""

import re
import unicodedata
from typing import Any, Dict, List, Optional


PLACEHOLDER_VALUES = {"pendiente", "pending", "n/a", "na", "null", "none", "desconocido"}


def safe_form_result(result: Any) -> Optional[Dict[str, Any]]:
    """Remove customer values before placing form state in a system message."""
    if not isinstance(result, dict):
        return None
    accepted = result.get("accepted") or {}
    if isinstance(accepted, dict):
        accepted_ids = list(accepted)
    else:
        accepted_ids = [
            item if isinstance(item, str) else item.get("field_id")
            for item in accepted
            if isinstance(item, str) or isinstance(item, dict)
        ]
        accepted_ids = [field_id for field_id in accepted_ids if field_id]
    safe = {
        "status": result.get("status"),
        "accepted_field_ids": accepted_ids,
        "missing": safe_requested_descriptors({"missing": result.get("missing")}),
        "invalid": safe_requested_descriptors({"invalid": result.get("invalid")}),
        "repeated_submission": bool(result.get("repeated_submission")),
    }
    return {key: value for key, value in safe.items() if value not in (None, [], {})}


def safe_requested_descriptors(result: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Project requested fields into a prompt-safe descriptor list."""
    return [
        {key: value for key, value in item.items() if key != "question"}
        for item in requested_descriptors(result)
    ]


def requested_descriptors(result: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Keep normalized descriptors used internally to match trusted replies."""
    descriptors = []
    for key in ("missing", "invalid"):
        for item in result.get(key) or []:
            if not isinstance(item, dict):
                continue
            descriptors.append({
                name: item.get(name)
                for name in ("field_id", "label", "type", "options", "question")
                if item.get(name) is not None
            })
    return descriptors


def is_relevant_inbound(
    events: List[Dict[str, Any]],
    index: int,
    requested: List[Dict[str, Any]],
    inbound_event_type: str,
) -> bool:
    """Accept only a trusted inbound that plausibly answers the requested form state."""
    event = events[index]
    content = event_content(event, inbound_event_type).strip()
    if not requested:
        return False
    if has_attachments(event):
        return any(is_file_descriptor(item) for item in requested)
    if not content or is_placeholder(content):
        return False

    requested_tokens = descriptor_tokens(requested)
    if tokens(content) & requested_tokens:
        return True
    if any(type_evidence_matches(content, item) for item in requested):
        return True
    return preceding_question_matches(events, index, requested_tokens) and (
        is_confirmation(content) or natural_answer(content)
    )


def event_content(event: Dict[str, Any], inbound_event_type: str) -> str:
    extra = event.get("extra_params") or {}
    if inbound_event_type == "received_email" or event.get("event_type") == "email_to_user":
        return str(extra.get("body") or event.get("prompt") or "")
    return str(event.get("prompt") or event.get("content") or event.get("message") or "")


def preceding_question_matches(events: List[Dict[str, Any]], index: int, requested_tokens: set) -> bool:
    for event in reversed(events[:index]):
        if event.get("event_type") not in {"email_to_user", "response_to_whatsapp_message"}:
            continue
        content = event_content(event, "")
        return "?" in content and bool(tokens(content) & requested_tokens)
    return False


def has_attachments(event: Dict[str, Any]) -> bool:
    extra = event.get("extra_params") or {}
    return any(extra.get(key) for key in ("attachments", "files", "file_uuids", "attachment_uuids"))


def tokens(value: Any) -> set:
    normalized = unicodedata.normalize("NFKD", str(value or ""))
    normalized = "".join(char for char in normalized if not unicodedata.combining(char))
    return {token for token in re.findall(r"[a-z0-9]+", normalized.lower()) if len(token) >= 3}


def descriptor_tokens(requested: List[Dict[str, Any]]) -> set:
    return set().union(*(
        tokens(item.get("field_id")) | tokens(item.get("label")) | tokens(item.get("question"))
        for item in requested
    ), set())


def type_evidence_matches(value: str, descriptor: Dict[str, Any]) -> bool:
    field_type = str(descriptor.get("type") or "").lower()
    identity = tokens(descriptor.get("field_id")) | tokens(descriptor.get("label"))
    if field_type in {"number", "numero", "integer", "entero"}:
        return bool(re.search(r"(?<!\w)[+-]?(?:\d+(?:[.,]\d+)?)(?!\w)", value))
    if "email" in identity or field_type == "email":
        return bool(re.search(r"\b[^\s@]+@[^\s@]+\.[^\s@]+\b", value))
    if {"phone", "telefono"} & identity or field_type in {"phone", "telefono"}:
        return len(re.sub(r"\D", "", value)) >= 7
    if field_type in {"boolean", "booleano"}:
        return is_confirmation(value) or value.strip().lower() in {"no", "false"}
    options = descriptor.get("options") or []
    option_values = [item.get("value", item.get("id")) if isinstance(item, dict) else item for item in options]
    return any(tokens(option) and tokens(option) <= tokens(value) for option in option_values)


def is_file_descriptor(descriptor: Dict[str, Any]) -> bool:
    return str(descriptor.get("type") or "").lower() in {"file", "files", "archivo", "archivos"}


def natural_answer(value: str) -> bool:
    return bool(re.search(r"[a-zA-Z0-9]", value)) and not is_placeholder(value)


def is_confirmation(value: str) -> bool:
    normalized = unicodedata.normalize("NFKD", value.lower())
    normalized = "".join(char for char in normalized if not unicodedata.combining(char))
    normalized = " ".join(re.findall(r"[a-z0-9]+", normalized))
    return normalized == "si" or any(
        phrase in normalized for phrase in ("confirmo", "correcto", "esos son", "asi es")
    )


def is_placeholder(value: Any) -> bool:
    return str(value or "").strip().lower() in PLACEHOLDER_VALUES
