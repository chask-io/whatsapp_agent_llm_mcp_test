import json
from types import SimpleNamespace
from unittest.mock import patch

from test_auth_rematch_system_prompt import function_logic


def _tool(name):
    return {"type": "function", "function": {"name": name, "parameters": {}}}


def _context():
    return function_logic.parse_form_context(
        {"active_pipeline": {"id": 77457}},
        {
            "form_schema": {
                "schema_version": "77457-v2",
                "fields": [
                    {"field_id": "customer_full_name", "label": "Nombre", "type": "text"},
                    {"field_id": "quantity", "label": "Cantidad", "type": "number"},
                ],
            }
        },
    )


def test_collecting_whatsapp_uses_same_exact_canonical_envelope():
    wrapper = SimpleNamespace(
        orchestration_event=SimpleNamespace(extra_params={}, event_type="received_whatsapp_message"),
        function_schemas=[
            _tool("IniciarRequerimientoFn"),
            _tool("WhatsappAlUsuarioFn"),
            _tool("SendPipelineDataFn"),
            _tool("EnviarMensajeAlRequerimientoFn"),
        ],
        _collection_status=lambda: True,
        _get_form_context=_context,
        _raw_events=[],
        _history_available=True,
    )

    tools = function_logic._WhatsAppAgentWrapper._tools_for_current_event(wrapper)

    assert [tool["function"]["name"] for tool in tools] == [
        "WhatsappAlUsuarioFn", "SendPipelineDataFn"
    ]
    params = tools[1]["function"]["parameters"]
    assert params["additionalProperties"] is False
    assert params["properties"]["pipeline_id"]["const"] == "77457"
    assert params["properties"]["schema_version"]["const"] == "77457-v2"
    assert params["properties"]["data"]["additionalProperties"] is False
    assert set(params["properties"]["data"]["properties"]) == {
        "customer_full_name", "quantity"
    }


def test_whatsapp_no_retry_until_new_genuine_inbound_message():
    response = {
        "created_at": "2",
        "event_type": "function_call_response",
        "prompt": json.dumps(
            {
                "status": "needs_input",
                "accepted": {"customer_full_name": "Isidora"},
                "missing": [{"field_id": "quantity", "label": "Cantidad", "type": "number"}],
                "invalid": [],
                "unknown": [],
                "repeated_submission": False,
            }
        ),
        "extra_params": {"tool_name": "SendPipelineDataFn"},
    }
    assert function_logic.can_resubmit([response], "received_whatsapp_message") is False

    natural_reply = {
        "created_at": "3",
        "event_type": "received_whatsapp_message",
        "prompt": "12 unidades",
    }
    assert function_logic.can_resubmit(
        [response, natural_reply], "received_whatsapp_message"
    ) is True


def _stalled_response_event():
    return {
        "created_at": "2",
        "event_type": "function_call_response",
        "prompt": json.dumps(
            {
                "status": "needs_input",
                "accepted": {"customer_full_name": "Isidora"},
                "missing": [{"field_id": "quantity", "label": "Cantidad", "type": "number"}],
                "invalid": [],
                "unknown": [],
                "repeated_submission": False,
            }
        ),
        "extra_params": {"tool_name": "SendPipelineDataFn"},
    }


def _nudge_event(created_at, marker=True):
    return {
        "created_at": created_at,
        "event_type": "operator_nudge",
        "extra_params": {"collection_remedy_recovery": marker},
    }


def _successful_response_event(created_at):
    return {
        "created_at": created_at,
        "event_type": "function_call_response",
        "prompt": json.dumps({"status": "completed", "repeated_submission": False}),
        "extra_params": {"tool_name": "SendPipelineDataFn"},
    }


def _wrapper_with_events(raw_events):
    return SimpleNamespace(
        orchestration_event=SimpleNamespace(extra_params={}, event_type="received_whatsapp_message"),
        function_schemas=[
            _tool("WhatsappAlUsuarioFn"),
            _tool("SendPipelineDataFn"),
        ],
        _collection_status=lambda: True,
        _get_form_context=_context,
        _raw_events=raw_events,
        _history_available=True,
    )


def test_marker_absent_preserves_todays_behavior_tool_still_withheld():
    """Backward compatibility: no operator_nudge means can_resubmit()=False still strips the tool."""
    wrapper = _wrapper_with_events([_stalled_response_event()])

    tools = function_logic._WhatsAppAgentWrapper._tools_for_current_event(wrapper)

    assert [tool["function"]["name"] for tool in tools] == ["WhatsappAlUsuarioFn"]
    assert "SendPipelineDataFn" in wrapper._withheld_tools


def test_marker_present_retains_send_pipeline_tool_despite_can_resubmit_false():
    """A recovery nudge event AFTER the last submission response keeps the tool equipped."""
    wrapper = _wrapper_with_events([_stalled_response_event(), _nudge_event("3")])

    tools = function_logic._WhatsAppAgentWrapper._tools_for_current_event(wrapper)

    names = [tool["function"]["name"] for tool in tools]
    assert "SendPipelineDataFn" in names
    assert "SendPipelineDataFn" not in wrapper._withheld_tools


def test_marker_falsy_values_do_not_bypass_the_guard():
    for falsy in (False, None, ""):
        wrapper = _wrapper_with_events(
            [_stalled_response_event(), _nudge_event("3", marker=falsy)]
        )
        tools = function_logic._WhatsAppAgentWrapper._tools_for_current_event(wrapper)
        assert [tool["function"]["name"] for tool in tools] == ["WhatsappAlUsuarioFn"]


def test_nudge_before_last_response_does_not_bypass_the_guard():
    """A stale nudge that precedes the latest submission response is not exempt."""
    wrapper = _wrapper_with_events([_nudge_event("1"), _stalled_response_event()])

    tools = function_logic._WhatsAppAgentWrapper._tools_for_current_event(wrapper)

    assert [tool["function"]["name"] for tool in tools] == ["WhatsappAlUsuarioFn"]
    assert "SendPipelineDataFn" in wrapper._withheld_tools


def test_recovery_self_clears_after_a_new_submission_response():
    """Guardrail #1: once the recovery submit succeeds, the NEXT turn is back to guarded."""
    events = [
        _stalled_response_event(),
        _nudge_event("3"),
        _successful_response_event("4"),
    ]
    assert function_logic._is_collection_remedy_recovery(events) is False

    wrapper = _wrapper_with_events(events)
    tools = function_logic._WhatsAppAgentWrapper._tools_for_current_event(wrapper)
    assert [tool["function"]["name"] for tool in tools] == ["WhatsappAlUsuarioFn"]


def test_ordinary_turn_still_blocks_identical_resubmit_regardless_of_marker():
    """The guard itself (can_resubmit) is untouched: only equipping is exempted."""
    assert function_logic.can_resubmit(
        [_stalled_response_event()], "received_whatsapp_message"
    ) is False


def test_collection_directive_suppresses_no_resubmit_instruction_on_recovery_turn():
    context = _context()
    events = [_stalled_response_event()]

    default_directive = function_logic.build_collection_directive(
        context, events, "received_whatsapp_message"
    )
    assert "NO vuelvas a llamar SendPipelineDataFn" in default_directive

    recovery_directive = function_logic.build_collection_directive(
        context, events, "received_whatsapp_message", remedy_recovery=True
    )
    assert "NO vuelvas a llamar SendPipelineDataFn" not in recovery_directive


def test_whatsapp_schema_fetch_failure_disables_submit_but_keeps_user_tool():
    wrapper = SimpleNamespace(
        orchestration_event=SimpleNamespace(extra_params={}, event_type="received_whatsapp_message"),
        function_schemas=[_tool("WhatsappAlUsuarioFn"), _tool("SendPipelineDataFn")],
        _collection_status=lambda: True,
        _get_form_context=lambda: None,
        _raw_events=[],
        _history_available=True,
    )

    tools = function_logic._WhatsAppAgentWrapper._tools_for_current_event(wrapper)

    assert tools == [_tool("WhatsappAlUsuarioFn")]


def _form_context_wrapper():
    wrapper = object.__new__(function_logic._WhatsAppAgentWrapper)
    wrapper.orchestration_event = SimpleNamespace(
        orchestration_session_uuid="session-1",
        access_token="token",
        organization=SimpleNamespace(organization_id="org-1"),
    )
    wrapper._form_context_loaded = False
    wrapper._form_context = None
    wrapper._active_requirement_response = {"active_pipeline": {"id": 77457}}
    wrapper._collection_status = lambda: True
    return wrapper


def test_runtime_collection_loads_runtime_form_instead_of_empty_static_form():
    wrapper = _form_context_wrapper()
    calls = []

    def api_call(name, **kwargs):
        calls.append((name, kwargs))
        if name == "get_active_runtime_required_data_request":
            return {"active": True, "required_data_request_uuid": "request-1"}
        if name == "get_runtime_required_data_form":
            return {
                "pipeline_id": 77457,
                "schema_version": "runtime-v1",
                "fields": [
                    {"field_id": "sku_1", "label": "SKU 1", "type": "texto"},
                    {"field_id": "sku_3", "label": "SKU 3", "type": "texto"},
                ],
                "status": "needs_input",
                "missing": [{"field_id": "sku_1"}, {"field_id": "sku_3"}],
            }
        raise AssertionError(f"Unexpected API call: {name}")

    registered = {
        "get_active_runtime_required_data_request": object(),
        "get_runtime_required_data_form": object(),
        "get_required_data_form": object(),
    }
    with (
        patch.object(function_logic.pipeline_api_manager, "call", side_effect=api_call),
        patch.object(function_logic.pipeline_api_manager, "endpoints", registered),
    ):
        context = wrapper._get_form_context()

    assert context.schema_version == "runtime-v1"
    assert [field["field_id"] for field in context.fields] == ["sku_1", "sku_3"]
    assert [name for name, _ in calls] == [
        "get_active_runtime_required_data_request",
        "get_runtime_required_data_form",
    ]
    assert calls[1][1]["required_data_request_uuid"] == "request-1"


def test_static_collection_keeps_static_form_fallback():
    wrapper = _form_context_wrapper()
    calls = []

    def api_call(name, **kwargs):
        calls.append(name)
        if name == "get_active_runtime_required_data_request":
            return {"active": False}
        if name == "get_required_data_form":
            return {
                "schema_version": "static-v1",
                "fields": [{"field_id": "name", "label": "Name", "type": "texto"}],
            }
        raise AssertionError(f"Unexpected API call: {name}")

    registered = {
        "get_active_runtime_required_data_request": object(),
        "get_runtime_required_data_form": object(),
        "get_required_data_form": object(),
    }
    with (
        patch.object(function_logic.pipeline_api_manager, "call", side_effect=api_call),
        patch.object(function_logic.pipeline_api_manager, "endpoints", registered),
    ):
        context = wrapper._get_form_context()

    assert context.schema_version == "static-v1"
    assert calls == [
        "get_active_runtime_required_data_request",
        "get_required_data_form",
    ]
