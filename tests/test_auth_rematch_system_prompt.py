import importlib.util
import sys
import types
from pathlib import Path
from types import SimpleNamespace


models_module = types.ModuleType("chask_foundation.backend.models")
models_module.OrchestrationEvent = object
agent_wrapper_module = types.ModuleType("chask_foundation.backend.agent_wrapper")


class _StubAgentConfig:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


class _StubAgentFunctionBackend:
    pass


class _StubAgentWrapper:
    """Mirrors chask_foundation.AgentWrapper._filter_pipeline_conditional so
    tests can exercise the WhatsApp override's ``super()`` call path (the
    base-class tool-stripping site the 4th withheld-tool variant hid in)."""

    def _filter_pipeline_conditional(self, equipped_functions, has_active_pipeline=None, **kwargs):
        if has_active_pipeline is None:
            has_active_pipeline = bool(getattr(self.orchestration_event, "pipeline_id", None))
        if has_active_pipeline:
            return equipped_functions
        return [f for f in equipped_functions if not f.get("is_pipeline_conditional", False)]


agent_wrapper_module.AgentConfig = _StubAgentConfig
agent_wrapper_module.AgentFunctionBackend = _StubAgentFunctionBackend
agent_wrapper_module.AgentWrapper = _StubAgentWrapper
sys.modules.setdefault("chask_foundation", types.ModuleType("chask_foundation"))
sys.modules.setdefault("chask_foundation.backend", types.ModuleType("chask_foundation.backend"))
sys.modules.setdefault("chask_foundation.backend.agent_wrapper", agent_wrapper_module)
sys.modules.setdefault("chask_foundation.backend.models", models_module)

api_module = types.ModuleType("api")
orchestrator_requests_module = types.ModuleType("api.orchestrator_requests")
internal_whatsapp_requests_module = types.ModuleType("api.internal_whatsapp_requests")
pipeline_requests_module = types.ModuleType("api.pipeline_requests")
orchestrator_requests_module.orchestrator_api_manager = SimpleNamespace(call=lambda *a, **k: {})
internal_whatsapp_requests_module.internal_whatsapp_api_manager = SimpleNamespace(
    call=lambda *a, **k: {}
)
pipeline_requests_module.pipeline_api_manager = SimpleNamespace(call=lambda *a, **k: {}, endpoints={})
sys.modules.setdefault("api", api_module)
sys.modules.setdefault("api.orchestrator_requests", orchestrator_requests_module)
sys.modules.setdefault("api.internal_whatsapp_requests", internal_whatsapp_requests_module)
sys.modules.setdefault("api.pipeline_requests", pipeline_requests_module)

module_path = (
    Path(__file__).resolve().parents[1]
    / "src"
    / "backend"
    / "whatsapp_prompt_builder.py"
)
spec = importlib.util.spec_from_file_location("whatsapp_prompt_builder", module_path)
whatsapp_prompt_builder = importlib.util.module_from_spec(spec)
spec.loader.exec_module(whatsapp_prompt_builder)

build_auth_rematch_directive_text = (
    whatsapp_prompt_builder.build_auth_rematch_directive_text
)
render_auth_rematch_system_directive = (
    whatsapp_prompt_builder.render_auth_rematch_system_directive
)

backend_package = types.ModuleType("backend")
backend_package.__path__ = [str(Path(__file__).resolve().parents[1] / "src" / "backend")]
sys.modules.setdefault("backend", backend_package)
sys.modules.setdefault("backend.whatsapp_prompt_builder", whatsapp_prompt_builder)
formatter_module = types.ModuleType("backend.whatsapp_event_formatter")
formatter_module.WHATSAPP_DEFAULT_EVENTS = set()
formatter_module.WhatsAppEventFormatter = SimpleNamespace(
    format_events=lambda *a, **k: []
)
sys.modules.setdefault("backend.whatsapp_event_formatter", formatter_module)
function_logic_path = (
    Path(__file__).resolve().parents[1] / "src" / "backend" / "function_logic.py"
)
function_logic_spec = importlib.util.spec_from_file_location(
    "backend.function_logic", function_logic_path
)
function_logic = importlib.util.module_from_spec(function_logic_spec)
function_logic_spec.loader.exec_module(function_logic)


def test_control_plane_api_base_url_adds_https_for_bare_base_domain(monkeypatch):
    monkeypatch.delenv("CHASK_API_BASE_URL", raising=False)
    monkeypatch.setenv("BASE_DOMAIN", "app.chask.io")

    assert function_logic._control_plane_api_base_url() == "https://app.chask.io/api/v2"


def test_control_plane_api_base_url_prefers_explicit_chask_api_base(monkeypatch):
    monkeypatch.setenv("CHASK_API_BASE_URL", "https://app.chask.io/api/v2/")
    monkeypatch.setenv("BASE_DOMAIN", "app.chask.it")

    assert function_logic._control_plane_api_base_url() == "https://app.chask.io/api/v2"


def test_tenant_mcp_system_guard_appends_once():
    prompt = function_logic._with_tenant_mcp_system_guard("PROMPT BASE")

    assert prompt.startswith("PROMPT BASE")
    assert "[Instrucciones Tenant MCP]" in prompt
    assert "normalmente basta responder con WhatsappAlUsuarioFn" in prompt
    assert "Resultado Tenant MCP fallido" in prompt
    assert function_logic._with_tenant_mcp_system_guard(prompt) == prompt


def test_tenant_mcp_system_guard_is_added_to_socket_prompt(monkeypatch):
    wrapper = SimpleNamespace(
        config=SimpleNamespace(socket_name="whatsapp_agent"),
        orchestration_event=SimpleNamespace(
            extra_params={},
            orchestration_session=SimpleNamespace(orchestration_session_id="session-1"),
        ),
        _fetch_socket_context=lambda: "Hola {organizacion_name}",
    )
    monkeypatch.setattr(
        function_logic,
        "get_whatsapp_prompt_data",
        lambda _event: {"organizacion_name": "B Quellon"},
    )

    prompt = function_logic._WhatsAppAgentWrapper._build_system_prompt(wrapper)

    assert "Hola B Quellon" in prompt
    assert "[Instrucciones Tenant MCP]" in prompt


def test_collecting_turn_omits_legacy_operator_submission_reminder():
    event = SimpleNamespace(extra_params={}, event_type="received_whatsapp_message")
    wrapper = SimpleNamespace(
        orchestration_event=event,
        _build_system_prompt=lambda: "PROMPT BASE",
        _build_whatsapp_conversation_history=lambda: [],
        _raw_events=[
            {"event_type": "message_to_whatsapp_agent", "created_at": "2026-01-01T00:00:00Z"},
            {"event_type": "received_whatsapp_message", "created_at": "2026-01-01T00:00:01Z"},
        ],
        _is_collecting_pipeline_data=lambda: True,
        _get_form_context=lambda: None,
    )

    messages = function_logic._WhatsAppAgentWrapper._prepare_messages(wrapper)
    contents = [message["content"] for message in messages]

    assert function_logic.OPERATOR_REMINDER_TEXT not in contents
    assert any(
        content.startswith(function_logic.PIPELINE_COLLECTION_REMINDER)
        for content in contents
    )


def test_auth_rematch_marker_builds_directive_with_accessible_flows():
    event = SimpleNamespace(
        extra_params={
            "agent_directive": "auth_rematch",
            "accessible_flow_names": [
                "Inicio de Jornada para conductores",
                "Crear orden de retiro",
            ],
            "denied_pipeline_name": "Flujo restringido",
        }
    )

    directive = build_auth_rematch_directive_text(event)

    assert directive is not None
    assert "IniciarRequerimientoFn" in directive
    assert "NO llames a SendPipelineDataFn" in directive
    assert "NO llames a WhatsappAlUsuarioFn" in directive
    assert "Inicio de Jornada para conductores" in directive
    assert "Crear orden de retiro" in directive
    assert "Flujo restringido" not in directive


def test_auth_rematch_retry_truthy_marker_appends_system_directive():
    event = SimpleNamespace(
        extra_params={
            "auth_rematch_retry": True,
            "accessible_flow_names": "Inicio de Jornada para conductores",
        }
    )

    directive = render_auth_rematch_system_directive(event)

    assert "IniciarRequerimientoFn" in directive
    assert "NO llames a SendPipelineDataFn" in directive
    assert "NO llames a WhatsappAlUsuarioFn" in directive
    assert "Inicio de Jornada para conductores" in directive


def test_without_auth_rematch_marker_directive_is_absent():
    event = SimpleNamespace(
        extra_params={
            "accessible_flow_names": ["Inicio de Jornada para conductores"],
        }
    )

    assert build_auth_rematch_directive_text(event) is None


def test_base_prompt_guides_authoritative_complete_inbound_start():
    prompt = whatsapp_prompt_builder._load_prompt_template()

    assert (
        "Si el mensaje entrante contiene información autoritativa y suficiente "
        "para iniciar un requerimiento, llama inmediatamente a "
        "IniciarRequerimientoFn"
    ) in prompt
    assert (
        "Si el mensaje entrante está incompleto o es ambiguo, solicita la "
        "información faltante al usuario con WhatsappAlUsuarioFn"
    ) in prompt
    assert (
        "Usa SendPipelineDataFn solo para completar o actualizar datos de un "
        "requerimiento activo; no la uses para iniciar uno nuevo."
    ) in prompt
    assert "SKU" not in prompt


def test_pause_block_system_message_includes_actual_values_and_omits_nulls():
    message = function_logic._build_pause_block_system_message({
        "reason": "faltan datos",
        "awaiting_for": "direccion",
        "related_task": None,
        "node": "Solicitar detalles",
    })

    assert message["role"] == "system"
    assert "[Bloque de pausa]" in message["content"]
    assert "reason=faltan datos" in message["content"]
    assert "awaiting_for=direccion" in message["content"]
    assert "nodo_pausado=Solicitar detalles" in message["content"]
    assert "related_task=" not in message["content"]
    assert "None" not in message["content"]
    assert "NO lo reenvíes con EnviarMensajeAlRequerimiento" in message["content"]


def test_pause_block_system_message_skips_empty_blocks():
    assert function_logic._build_pause_block_system_message({}) is None
    assert function_logic._build_pause_block_system_message({
        "reason": None,
        "awaiting_for": "",
    }) is None


def test_pause_block_fallback_extracts_pause_tool_args_from_history():
    pause_block = function_logic._extract_pause_block_from_events([
        {"event_type": "received_whatsapp_message", "extra_params": {}},
        {"event_type": "context", "extra_params": ["not", "a", "dict"]},
        {"event_type": "context", "extra_params": "not-a-dict"},
        {
            "event_type": "function_call",
            "extra_params": {
                "tool_calls": [{
                    "name": "PauseOrchestrationFn",
                    "args": {
                        "reason_to_pause": "esperar muestra",
                        "awaiting_for": "confirmacion",
                        "related_task": "node-1",
                    },
                }],
            },
        },
    ])

    assert pause_block == {
        "reason": "esperar muestra",
        "awaiting_for": "confirmacion",
        "related_task": "node-1",
        "node": "node-1",
    }


def test_auth_rematch_directive_is_last_message_and_not_base_prompt():
    event = SimpleNamespace(
        extra_params={
            "agent_directive": "auth_rematch",
            "accessible_flow_names": ["Inicio de Jornada para conductores"],
        },
        event_type="need_agent_whatsapp",
    )
    wrapper = SimpleNamespace(
        orchestration_event=event,
        _build_system_prompt=lambda: "PROMPT BASE",
        _build_whatsapp_conversation_history=lambda: [
            {"role": "user", "content": "quiero iniciar jornada"},
            {"role": "assistant", "content": "[Operador]"},
        ],
        _is_collecting_pipeline_data=lambda: True,
        _get_form_context=lambda: None,
    )

    messages = function_logic._WhatsAppAgentWrapper._prepare_messages(wrapper)

    assert "INICIO DIRECTIVA AUTH_REMATCH" not in messages[0]["content"]
    assert messages[-1]["role"] == "system"
    assert "INICIO DIRECTIVA AUTH_REMATCH" in messages[-1]["content"]
    assert messages[-2]["content"].startswith(function_logic.PIPELINE_COLLECTION_REMINDER)


def test_pause_block_context_is_final_message_after_other_directives():
    event = SimpleNamespace(
        extra_params={
            "agent_directive": "auth_rematch",
            "accessible_flow_names": ["Inicio de Jornada para conductores"],
            "pause_block": {
                "reason": "faltan datos",
                "awaiting_for": "direccion",
                "node": "Solicitar detalles",
            },
        },
        event_type="need_agent_whatsapp",
    )
    wrapper = SimpleNamespace(
        orchestration_event=event,
        _build_system_prompt=lambda: "PROMPT BASE",
        _build_whatsapp_conversation_history=lambda: [
            {"role": "user", "content": "quiero iniciar jornada"},
        ],
        _is_collecting_pipeline_data=lambda: True,
        _get_form_context=lambda: None,
    )

    messages = function_logic._WhatsAppAgentWrapper._prepare_messages(wrapper)

    assert messages[-1]["role"] == "system"
    assert "[Bloque de pausa]" in messages[-1]["content"]
    assert "awaiting_for=direccion" in messages[-1]["content"]
    assert "INICIO DIRECTIVA AUTH_REMATCH" in messages[-2]["content"]
    assert messages[-3]["content"].startswith(function_logic.PIPELINE_COLLECTION_REMINDER)


def test_collecting_pipeline_extra_param_keeps_pipeline_conditional_tools():
    wrapper = SimpleNamespace(
        orchestration_event=SimpleNamespace(
            pipeline_id=None,
            extra_params={
                "pipeline_id": "pipeline-123",
                "collecting_pipeline_data_gate": True,
            },
        )
    )
    functions = [
        {"display_name": "WhatsappAlUsuarioFn", "is_pipeline_conditional": False},
        {"display_name": "SendPipelineDataFn", "is_pipeline_conditional": True},
    ]

    filtered = function_logic._WhatsAppAgentWrapper._filter_pipeline_conditional(
        wrapper,
        functions,
    )

    assert filtered == functions


def test_filter_pipeline_conditional_records_base_class_strip_as_withheld():
    """4th variant regression: no active pipeline, EnviarMensajeAlRequerimientoFn
    is is_pipeline_conditional=True, so the BASE class (not this repo's own
    filters) drops it. That drop must land in _withheld_tools even though it
    happens before _tools_for_current_event ever runs."""
    # super().<method>() requires a real instance (not a SimpleNamespace stand-in)
    # to resolve the MRO, so build one without running __init__.
    wrapper = function_logic._WhatsAppAgentWrapper.__new__(function_logic._WhatsAppAgentWrapper)
    wrapper.orchestration_event = SimpleNamespace(pipeline_id=None, extra_params={})
    functions = [
        {"display_name": "WhatsappAlUsuarioFn", "is_pipeline_conditional": False},
        {"display_name": "EnviarMensajeAlRequerimientoFn", "is_pipeline_conditional": True},
    ]

    filtered = wrapper._filter_pipeline_conditional(functions)

    assert filtered == [functions[0]]
    assert wrapper._withheld_tools == {"EnviarMensajeAlRequerimientoFn"}


def test_collecting_directive_requires_send_pipeline_data_tool():
    event = SimpleNamespace(extra_params={})
    messages = [
        {"role": "system", "content": function_logic.PIPELINE_COLLECTION_REMINDER},
    ]

    required_tools = function_logic._directive_required_tools(
        event,
        messages,
        collecting_pipeline_data=True,
    )

    assert required_tools == ["SendPipelineDataFn"]


def test_arbitrary_system_prompt_tool_names_are_not_requirements():
    event = SimpleNamespace(extra_params={})
    messages = [
        {"role": "system", "content": "Llama GammavetManejaSesionConductorFn cuando corresponda."},
    ]

    required_tools = function_logic._directive_required_tools(
        event,
        messages,
        collecting_pipeline_data=False,
    )

    assert required_tools == []


def test_collection_reminder_ignores_unrelated_system_prompt_tool_names():
    event = SimpleNamespace(extra_params={})
    messages = [
        {"role": "system", "content": "Llama GammavetManejaSesionConductorFn para iniciar la ruta."},
        {"role": "system", "content": function_logic.PIPELINE_COLLECTION_REMINDER},
    ]

    required_tools = function_logic._directive_required_tools(
        event,
        messages,
        collecting_pipeline_data=True,
    )

    assert required_tools == ["SendPipelineDataFn"]


def test_missing_required_directive_tool_emits_typed_failure_without_llm(monkeypatch):
    calls = []

    def fake_call(endpoint, **kwargs):
        calls.append((endpoint, kwargs))
        if endpoint == "evolve_event":
            return {"status_code": 201, "uuid": "failure-event"}
        if endpoint == "forward_oe_to_kafka":
            return {"status_code": 200}
        raise AssertionError(endpoint)

    class FakeAgent:
        function_schemas = [
            {"type": "function", "function": {"name": "WhatsappAlUsuarioFn"}},
        ]

        def __init__(self, **kwargs):
            pass

        def _prepare_messages(self):
            return [{"role": "system", "content": function_logic.PIPELINE_COLLECTION_REMINDER}]

        def _is_collecting_pipeline_data(self):
            return True

        def _tools_for_current_event(self):
            return self.function_schemas

        def _call_llm(self, messages):
            raise AssertionError("LLM should not be called when a required tool is missing")

        def shutdown(self):
            pass

    event = SimpleNamespace(
        event_id="evt-1",
        event_type="execute_plan",
        access_token="token",
        organization=SimpleNamespace(organization_id="org-1"),
        extra_params={"collecting_pipeline_data_gate": True},
        model_copy=lambda deep=False: SimpleNamespace(
            event_id="evt-1",
            event_type="execute_plan",
            source="agent",
            target="orchestrator",
            prompt="",
            extra_params={},
            access_token="token",
            organization=SimpleNamespace(organization_id="org-1"),
            model_dump=lambda: {"event_id": "failure-event"},
        ),
    )
    backend = function_logic.FunctionBackend.__new__(function_logic.FunctionBackend)
    backend.config = SimpleNamespace()
    backend.orchestration_event = event
    backend.openai_api_key = "key"
    backend.model = "gpt-5-mini"
    backend.response_event_sent = False

    monkeypatch.setattr(function_logic, "_WhatsAppAgentWrapper", FakeAgent)
    monkeypatch.setattr(function_logic.orchestrator_api_manager, "call", fake_call)

    result = backend._handle_agent_request()

    assert "SendPipelineDataFn" in result
    assert backend.response_event_sent is True
    assert calls[0][0] == "evolve_event"
    assert calls[0][1]["event_type"] == "function_call_async_error"
    assert calls[0][1]["extra_params"]["error_type"] == "directive_required_tool_missing"
    assert calls[0][1]["extra_params"]["missing_required_tools"] == ["SendPipelineDataFn"]
    assert calls[1][0] == "forward_oe_to_kafka"


def test_final_tool_filter_missing_required_tool_emits_failure_without_llm(monkeypatch):
    calls = []

    def fake_call(endpoint, **kwargs):
        calls.append((endpoint, kwargs))
        if endpoint == "evolve_event":
            return {"status_code": 201, "uuid": "failure-event"}
        if endpoint == "forward_oe_to_kafka":
            return {"status_code": 200}
        raise AssertionError(endpoint)

    class FakeAgent:
        function_schemas = [
            {"type": "function", "function": {"name": "SendPipelineDataFn"}},
            {"type": "function", "function": {"name": "WhatsappAlUsuarioFn"}},
        ]

        def __init__(self, **kwargs):
            pass

        def _prepare_messages(self):
            return [{"role": "system", "content": function_logic.PIPELINE_COLLECTION_REMINDER}]

        def _is_collecting_pipeline_data(self):
            return True

        def _tools_for_current_event(self):
            return [
                {"type": "function", "function": {"name": "WhatsappAlUsuarioFn"}},
            ]

        def _call_llm(self, *args, **kwargs):
            raise AssertionError("LLM should not be called when final tools lack SendPipelineDataFn")

        def shutdown(self):
            pass

    event = SimpleNamespace(
        event_id="evt-1",
        event_type="execute_plan",
        access_token="token",
        organization=SimpleNamespace(organization_id="org-1"),
        extra_params={"collecting_pipeline_data_gate": True},
        model_copy=lambda deep=False: SimpleNamespace(
            event_id="evt-1",
            event_type="execute_plan",
            source="agent",
            target="orchestrator",
            prompt="",
            extra_params={},
            access_token="token",
            organization=SimpleNamespace(organization_id="org-1"),
            model_dump=lambda: {"event_id": "failure-event"},
        ),
    )
    backend = function_logic.FunctionBackend.__new__(function_logic.FunctionBackend)
    backend.config = SimpleNamespace()
    backend.orchestration_event = event
    backend.openai_api_key = "key"
    backend.model = "gpt-5-mini"
    backend.response_event_sent = False

    monkeypatch.setattr(function_logic, "_WhatsAppAgentWrapper", FakeAgent)
    monkeypatch.setattr(function_logic.orchestrator_api_manager, "call", fake_call)

    result = backend._handle_agent_request()

    assert "SendPipelineDataFn" in result
    assert backend.response_event_sent is True
    assert calls[0][1]["event_type"] == "function_call_async_error"
    assert calls[0][1]["extra_params"]["missing_required_tools"] == ["SendPipelineDataFn"]


def test_message_to_whatsapp_agent_collection_reminder_does_not_require_send_pipeline(monkeypatch):
    calls = []

    def fake_call(endpoint, **kwargs):
        calls.append((endpoint, kwargs))
        raise AssertionError("No error event should be emitted for operator channel-send turns")

    final_tools = [
        {"type": "function", "function": {"name": "WhatsappAlUsuarioFn"}},
    ]

    class FakeAgent:
        function_schemas = [
            {"type": "function", "function": {"name": "SendPipelineDataFn"}},
            *final_tools,
        ]

        def __init__(self, **kwargs):
            self.llm_called = False

        def _prepare_messages(self):
            return [{"role": "system", "content": function_logic.PIPELINE_COLLECTION_REMINDER}]

        def _is_collecting_pipeline_data(self):
            return True

        def _tools_for_current_event(self):
            return final_tools

        def _call_llm(self, messages, tool_schemas=None):
            self.llm_called = True
            assert tool_schemas == final_tools
            return {
                "tool_calls": [{
                    "id": "call-1",
                    "function": {
                        "name": "WhatsappAlUsuarioFn",
                        "arguments": "{}",
                    },
                }]
            }

        def _process_llm_response(self, response):
            assert self.llm_called is True
            assert response["tool_calls"][0]["function"]["name"] == "WhatsappAlUsuarioFn"
            return "requested_orchestrator_assistance"

        def shutdown(self):
            pass

    event = SimpleNamespace(
        event_type="message_to_whatsapp_agent",
        extra_params={"collecting_pipeline_data_gate": True},
    )
    backend = function_logic.FunctionBackend.__new__(function_logic.FunctionBackend)
    backend.config = SimpleNamespace()
    backend.orchestration_event = event
    backend.openai_api_key = "key"
    backend.model = "gpt-5-mini"
    backend.response_event_sent = False

    monkeypatch.setattr(function_logic, "_WhatsAppAgentWrapper", FakeAgent)
    monkeypatch.setattr(function_logic.orchestrator_api_manager, "call", fake_call)

    result = backend._handle_agent_request()

    assert result == "requested_orchestrator_assistance"
    assert backend.response_event_sent is True
    assert calls == []


def test_message_to_whatsapp_agent_explicit_required_tool_still_fails(monkeypatch):
    event = SimpleNamespace(
        event_type="message_to_whatsapp_agent",
        extra_params={"required_tools": ["SendPipelineDataFn"]},
    )
    messages = [
        {"role": "system", "content": function_logic.PIPELINE_COLLECTION_REMINDER},
    ]

    required_tools = function_logic._directive_required_tools(
        event,
        messages,
        collecting_pipeline_data=True,
    )

    assert required_tools == ["SendPipelineDataFn"]


def test_collecting_required_tool_equipped_allows_llm_tool_path(monkeypatch):
    class FakeAgent:
        function_schemas = [
            {"type": "function", "function": {"name": "SendPipelineDataFn"}},
            {"type": "function", "function": {"name": "WhatsappAlUsuarioFn"}},
        ]

        def __init__(self, **kwargs):
            self.llm_called = False

        def _prepare_messages(self):
            return [{"role": "system", "content": function_logic.PIPELINE_COLLECTION_REMINDER}]

        def _is_collecting_pipeline_data(self):
            return True

        def _tools_for_current_event(self):
            return self.function_schemas

        def _call_llm(self, messages, tool_schemas=None):
            self.llm_called = True
            assert tool_schemas == self.function_schemas
            return {
                "tool_calls": [{
                    "id": "call-1",
                    "function": {
                        "name": "SendPipelineDataFn",
                        "arguments": "{}",
                    },
                }]
            }

        def _process_llm_response(self, response):
            assert self.llm_called is True
            assert response["tool_calls"][0]["function"]["name"] == "SendPipelineDataFn"
            return "requested_orchestrator_assistance"

        def shutdown(self):
            pass

    event = SimpleNamespace(
        event_type="execute_plan",
        extra_params={"collecting_pipeline_data_gate": True},
    )
    backend = function_logic.FunctionBackend.__new__(function_logic.FunctionBackend)
    backend.config = SimpleNamespace()
    backend.orchestration_event = event
    backend.openai_api_key = "key"
    backend.model = "gpt-5-mini"
    backend.response_event_sent = False

    monkeypatch.setattr(function_logic, "_WhatsAppAgentWrapper", FakeAgent)

    result = backend._handle_agent_request()

    assert result == "requested_orchestrator_assistance"
    assert backend.response_event_sent is True


def test_tenant_mcp_runtime_context_resolves_lookup_slug(monkeypatch):
    calls = []

    class Response:
        status_code = 200

        def raise_for_status(self):
            return None

        def json(self):
            return {"slug": "gammavet"}

    def fake_get(url, params, headers, timeout):
        calls.append({
            "url": url,
            "params": params,
            "headers": headers,
            "timeout": timeout,
        })
        return Response()

    monkeypatch.setattr(function_logic.requests, "get", fake_get)
    monkeypatch.setenv("BASE_DOMAIN", "app.chask.io")
    monkeypatch.delenv("CHASK_TENANT_BRANCH", raising=False)
    event = SimpleNamespace(
        organization=SimpleNamespace(
            organization_id="7a95d94b-6f55-4eb4-b971-47f77cb29e46",
            organization_name="Gammavet",
        ),
        access_token="prod-token",
    )

    context = function_logic._runtime_tenant_mcp_context(event, {})

    assert context == {
        "slug": "gammavet",
        "branch": "prod",
        "tenant_organization_id": "7a95d94b-6f55-4eb4-b971-47f77cb29e46",
        "organization_name": "Gammavet",
    }
    assert calls == [{
        "url": "https://app.chask.io/api/v2/organizations/lookup-slug",
        "params": {"org_uuid": "7a95d94b-6f55-4eb4-b971-47f77cb29e46"},
        "headers": {
            "Organization-ID": "7a95d94b-6f55-4eb4-b971-47f77cb29e46",
            "Content-Type": "application/json",
            "Authorization": "Bearer prod-token",
        },
        "timeout": 10,
    }]


def test_tenant_mcp_runtime_context_falls_back_to_get_org(monkeypatch):
    calls = []

    class NotFound:
        status_code = 404

        def raise_for_status(self):
            raise AssertionError("404 response should not be raised")

    class FallbackResponse:
        status_code = 200

        def raise_for_status(self):
            return None

        def json(self):
            return {"organization": {"slug": "bahia"}}

    def fake_get(url, params, headers, timeout):
        calls.append(url)
        if url.endswith("/lookup-slug"):
            return NotFound()
        return FallbackResponse()

    monkeypatch.setattr(function_logic.requests, "get", fake_get)
    monkeypatch.setenv("BASE_DOMAIN", "https://app.chask.io/api/v2")
    monkeypatch.setenv("CHASK_TENANT_BRANCH", "test")
    event = SimpleNamespace(
        organization=SimpleNamespace(
            organization_id="e5acb77e-52aa-48fb-aafe-8d775744302b",
            organization_name="Bahia",
        ),
        access_token=None,
    )

    context = function_logic._runtime_tenant_mcp_context(event, {})

    assert calls == [
        "https://app.chask.io/api/v2/organizations/lookup-slug",
        "https://app.chask.io/api/v2/organizations/get-org",
    ]
    assert context["slug"] == "bahia"
    assert context["branch"] == "test"


def test_whatsapp_config_enables_tenant_mcp_resolver():
    assert function_logic.WHATSAPP_CONFIG.dynamic_tool_context_resolver is function_logic._runtime_tenant_mcp_context
    assert function_logic.WHATSAPP_CONFIG.dynamic_tool_top_k == 5


def test_preflight_history_uses_whatsapp_formatted_cache():
    wrapper = SimpleNamespace(
        _conversation_history_cache=None,
        _build_whatsapp_conversation_history=lambda: [
            {"role": "user", "content": "Necesito retirar muestras"},
        ],
    )

    first = function_logic._WhatsAppAgentWrapper._get_conversation_history_for_tools(wrapper)
    wrapper._build_whatsapp_conversation_history = lambda: [
        {"role": "user", "content": "should not be called"},
    ]
    second = function_logic._WhatsAppAgentWrapper._get_conversation_history_for_tools(wrapper)

    assert first == [{"role": "user", "content": "Necesito retirar muestras"}]
    assert second is first
