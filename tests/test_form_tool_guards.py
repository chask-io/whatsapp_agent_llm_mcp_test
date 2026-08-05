from types import SimpleNamespace

from test_auth_rematch_system_prompt import function_logic
from backend.form_tool_contract import FormContext


def _tool(name):
    return {"type": "function", "function": {"name": name, "parameters": {}}}


def test_unknown_collection_status_fails_closed_to_whatsapp_user_tool():
    wrapper = SimpleNamespace(
        orchestration_event=SimpleNamespace(
            event_type="received_whatsapp_message", extra_params={}
        ),
        function_schemas=[
            _tool("WhatsappAlUsuarioFn"),
            _tool("SendPipelineDataFn"),
            _tool("IniciarRequerimientoFn"),
        ],
        _collection_status=lambda: None,
    )
    tools = function_logic._WhatsAppAgentWrapper._tools_for_current_event(wrapper)
    assert tools == [_tool("WhatsappAlUsuarioFn")]


def test_operator_directive_exposes_and_forces_only_whatsapp_user_tool():
    class Client:
        def chat(self, **kwargs):
            self.kwargs = kwargs
            return {"success": True, "content": "", "tool_calls": []}

    client = Client()
    wrapper = SimpleNamespace(
        orchestration_event=SimpleNamespace(
            event_type="message_to_whatsapp_agent", extra_params={}
        ),
        function_schemas=[
            _tool("WhatsappAlUsuarioFn"),
            _tool("SendPipelineDataFn"),
            _tool("EnviarMensajeAlRequerimientoFn"),
        ],
        model="gpt-5.1",
        llm_client=client,
        _collection_status=lambda: False,
    )
    wrapper._tools_for_current_event = (
        lambda: function_logic._WhatsAppAgentWrapper._tools_for_current_event(wrapper)
    )

    function_logic._WhatsAppAgentWrapper._call_llm(
        wrapper, [{"role": "system", "content": "operator"}]
    )

    assert client.kwargs["tools"] == [_tool("WhatsappAlUsuarioFn")]
    assert client.kwargs["tool_choice"] == {
        "type": "function",
        "function": {"name": "WhatsappAlUsuarioFn"},
    }


def test_message_to_whatsapp_agent_uses_collection_tools_for_active_user_reply(
    monkeypatch,
):
    class Client:
        def chat(self, **kwargs):
            self.kwargs = kwargs
            return {"success": True, "content": "", "tool_calls": []}

    client = Client()
    wrapper = SimpleNamespace(
        orchestration_event=SimpleNamespace(
            event_type="message_to_whatsapp_agent", extra_params={}
        ),
        function_schemas=[
            _tool("WhatsappAlUsuarioFn"),
            _tool("SendPipelineDataFn"),
            _tool("EnviarMensajeAlRequerimientoFn"),
        ],
        model="gpt-5.1",
        llm_client=client,
        _collection_status=lambda: True,
        _get_form_context=lambda: FormContext(
            pipeline_id="90351",
            schema_version="schema-1",
            fields=[{"field_id": "sku_resolution", "label": "SKU", "type": "text"}],
            state={"missing": [{"field_id": "sku_resolution"}], "invalid": []},
        ),
        _history_available=True,
        _raw_events=[],
    )
    wrapper._tools_for_current_event = lambda: (
        function_logic._WhatsAppAgentWrapper._tools_for_current_event(wrapper)
    )
    monkeypatch.setattr(function_logic, "can_resubmit", lambda *args, **kwargs: True)

    function_logic._WhatsAppAgentWrapper._call_llm(
        wrapper, [{"role": "user", "content": "remove"}]
    )

    assert [tool["function"]["name"] for tool in client.kwargs["tools"]] == [
        "WhatsappAlUsuarioFn",
        "SendPipelineDataFn",
    ]
    assert client.kwargs["tool_choice"] == "required"


def _status_wrapper():
    return SimpleNamespace(
        _collection_status_loaded=False,
        _collection_status_value=None,
        orchestration_event=SimpleNamespace(
            orchestration_session_uuid="session",
            access_token="token",
            organization=SimpleNamespace(organization_id="org"),
        ),
    )


def test_malformed_collection_status_fails_closed(monkeypatch):
    for response in (None, {"error": "bad"}, {"session_status": 7}):
        monkeypatch.setattr(
            function_logic.orchestrator_api_manager,
            "call",
            lambda *args, _response=response, **kwargs: _response,
        )
        assert (
            function_logic._WhatsAppAgentWrapper._collection_status(_status_wrapper())
            is None
        )


def test_non_collecting_statuses_treated_as_not_collecting(monkeypatch):
    for status in ("some_future_status", "paused_error_loop"):
        monkeypatch.setattr(
            function_logic.orchestrator_api_manager,
            "call",
            lambda *args, _status=status, **kwargs: {"session_status": _status},
        )
        assert (
            function_logic._WhatsAppAgentWrapper._collection_status(_status_wrapper())
            is False
        )


def test_history_failure_disables_submit_tool(monkeypatch):
    def fail(*args, **kwargs):
        raise RuntimeError("history unavailable")

    monkeypatch.setattr(function_logic.orchestrator_api_manager, "call", fail)
    wrapper = SimpleNamespace(
        orchestration_event=SimpleNamespace(
            event_type="received_whatsapp_message",
            orchestration_session_uuid="session",
            access_token="token",
            organization=SimpleNamespace(organization_id="org"),
        ),
    )
    assert (
        function_logic._WhatsAppAgentWrapper._build_whatsapp_conversation_history(
            wrapper
        )
        == []
    )
    assert wrapper._history_available is False
    wrapper = SimpleNamespace(
        orchestration_event=SimpleNamespace(
            event_type="received_whatsapp_message", extra_params={}
        ),
        function_schemas=[_tool("WhatsappAlUsuarioFn"), _tool("SendPipelineDataFn")],
        _collection_status=lambda: True,
        _get_form_context=lambda: SimpleNamespace(state={}),
        _history_available=False,
        _raw_events=[],
    )
    assert function_logic._WhatsAppAgentWrapper._tools_for_current_event(wrapper) == [
        _tool("WhatsappAlUsuarioFn")
    ]


def _collecting_wrapper(**overrides):
    base = dict(
        orchestration_event=SimpleNamespace(
            event_type="received_whatsapp_message", extra_params={}
        ),
        function_schemas=[_tool("WhatsappAlUsuarioFn"), _tool("SendPipelineDataFn")],
        _collection_status=lambda: True,
        _get_form_context=lambda: SimpleNamespace(state={}),
        _history_available=True,
        _raw_events=[],
    )
    base.update(overrides)
    return SimpleNamespace(**base)


def test_can_resubmit_false_withholds_tool_and_logs(monkeypatch, caplog):
    monkeypatch.setattr(function_logic, "can_resubmit", lambda *a, **k: False)
    wrapper = _collecting_wrapper()
    with caplog.at_level("INFO", logger=function_logic.logger.name):
        tools = function_logic._WhatsAppAgentWrapper._tools_for_current_event(wrapper)
    assert tools == [_tool("WhatsappAlUsuarioFn")]
    assert wrapper._withheld_tools == {"SendPipelineDataFn"}
    assert any("can_resubmit" in record.message for record in caplog.records)


def test_status_none_context_none_and_history_unavailable_mark_withheld(monkeypatch):
    monkeypatch.setattr(function_logic, "can_resubmit", lambda *a, **k: True)

    status_none_wrapper = _collecting_wrapper(_collection_status=lambda: None)
    function_logic._WhatsAppAgentWrapper._tools_for_current_event(status_none_wrapper)
    assert status_none_wrapper._withheld_tools == {"SendPipelineDataFn"}

    context_none_wrapper = _collecting_wrapper(_get_form_context=lambda: None)
    function_logic._WhatsAppAgentWrapper._tools_for_current_event(context_none_wrapper)
    assert context_none_wrapper._withheld_tools == {"SendPipelineDataFn"}

    history_unavailable_wrapper = _collecting_wrapper(_history_available=False)
    function_logic._WhatsAppAgentWrapper._tools_for_current_event(
        history_unavailable_wrapper
    )
    assert history_unavailable_wrapper._withheld_tools == {"SendPipelineDataFn"}


def test_collecting_keeps_whatsapp_send_tool_with_canonical_submit_tool(monkeypatch):
    monkeypatch.setattr(function_logic, "can_resubmit", lambda *a, **k: True)
    wrapper = _collecting_wrapper(
        function_schemas=[
            _tool("WhatsappAlUsuarioFn"),
            _tool("SendPipelineDataFn"),
            _tool("EnviarMensajeAlRequerimientoFn"),
            _tool("TenantMcpFn"),
        ],
        _get_form_context=lambda: FormContext(
            pipeline_id="pipeline",
            schema_version="v1",
            fields=[{"field_id": "name", "label": "Name", "type": "text"}],
            state={},
        ),
    )

    tools = function_logic._WhatsAppAgentWrapper._tools_for_current_event(wrapper)

    assert [tool["function"]["name"] for tool in tools] == [
        "WhatsappAlUsuarioFn",
        "SendPipelineDataFn",
    ]
    submit_tool = tools[1]["function"]
    assert submit_tool["parameters"]["required"] == [
        "pipeline_id",
        "schema_version",
        "data",
    ]


def test_message_to_whatsapp_agent_empty_toolset_falls_back_without_send_pipeline():
    wrapper = SimpleNamespace(
        orchestration_event=SimpleNamespace(
            event_type="message_to_whatsapp_agent", extra_params={}
        ),
        function_schemas=[_tool("SendPipelineDataFn"), _tool("OtherToolFn")],
        _collection_status=lambda: False,
    )
    tools = function_logic._WhatsAppAgentWrapper._tools_for_current_event(wrapper)
    assert tools == [_tool("OtherToolFn")]
    assert wrapper._withheld_tools == {"SendPipelineDataFn"}


def test_withheld_tool_satisfies_directive_no_missing_tool_failure(monkeypatch):
    """Form-incomplete / no-new-message path must not loop (the prod deadlock)."""
    monkeypatch.setattr(function_logic, "can_resubmit", lambda *a, **k: False)
    wrapper = _collecting_wrapper()
    final_tool_schemas = function_logic._WhatsAppAgentWrapper._tools_for_current_event(
        wrapper
    )
    assert wrapper._withheld_tools == {"SendPipelineDataFn"}

    backend = SimpleNamespace(
        orchestration_event=SimpleNamespace(extra_params={}),
    )
    messages = [
        {
            "role": "system",
            "content": "PIPELINE_COLLECTION_REMINDER mentions SendPipelineDataFn",
        },
    ]
    missing = function_logic.FunctionBackend._missing_required_directive_tools(
        backend,
        final_tool_schemas,
        messages,
        collecting_pipeline_data=True,
        withheld_tools=wrapper._withheld_tools,
    )
    assert missing == []


def test_enviar_mensaje_withheld_by_pipeline_conditional_satisfies_operator_reminder():
    """4th variant regression, end to end: session has no active pipeline, so
    EnviarMensajeAlRequerimientoFn is stripped by _filter_pipeline_conditional
    (a base-class site, not one of this module's own filters) before
    _tools_for_current_event ever runs. The operator reminder still names the
    tool ("usa la herramienta EnviarMensajeAlRequerimientoFn"), so it becomes
    directive-required. It must NOT be reported missing, because it was
    deliberately withheld, not simply never equipped."""
    wrapper = SimpleNamespace(
        orchestration_event=SimpleNamespace(
            event_type="received_whatsapp_message", extra_params={}
        ),
        function_schemas=[_tool("WhatsappAlUsuarioFn")],
        _collection_status=lambda: False,
    )
    # Simulate the init-time base-class strip that already happened before
    # this turn's _tools_for_current_event runs.
    function_logic._record_withheld(
        wrapper,
        [
            {"display_name": "WhatsappAlUsuarioFn", "is_pipeline_conditional": False},
            {
                "display_name": "EnviarMensajeAlRequerimientoFn",
                "is_pipeline_conditional": True,
            },
        ],
        [{"display_name": "WhatsappAlUsuarioFn", "is_pipeline_conditional": False}],
    )
    assert wrapper._withheld_tools == {"EnviarMensajeAlRequerimientoFn"}

    final_tool_schemas = function_logic._WhatsAppAgentWrapper._tools_for_current_event(
        wrapper
    )
    assert final_tool_schemas == [_tool("WhatsappAlUsuarioFn")]
    # Recording must accumulate, not reset, across the init-time strip and
    # this turn's own (no-op, status is False) selection.
    assert wrapper._withheld_tools == {"EnviarMensajeAlRequerimientoFn"}

    backend = SimpleNamespace(orchestration_event=SimpleNamespace(extra_params={}))
    messages = [{"role": "system", "content": function_logic.OPERATOR_REMINDER_TEXT}]
    missing = function_logic.FunctionBackend._missing_required_directive_tools(
        backend,
        final_tool_schemas,
        messages,
        collecting_pipeline_data=False,
        withheld_tools=wrapper._withheld_tools,
    )
    assert missing == []


def test_missing_required_directive_tools_still_flags_unrelated_missing_tool(
    monkeypatch,
):
    """Regression guard for PR #20: a genuinely unequipped required tool must
    still be reported when it was not deliberately withheld."""
    backend = SimpleNamespace(
        orchestration_event=SimpleNamespace(
            extra_params={"required_tools": ["OtherToolFn"]}
        ),
    )
    missing = function_logic.FunctionBackend._missing_required_directive_tools(
        backend,
        [_tool("WhatsappAlUsuarioFn")],
        [],
        collecting_pipeline_data=False,
        withheld_tools=set(),
    )
    assert missing == ["OtherToolFn"]
