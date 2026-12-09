"""
WhatsappAgentLlmFn - Business Logic

WhatsApp agent using the generic AgentFunctionBackend with WhatsApp-specific
configuration, custom event formatting, and operator reminder injection.
"""

import json
import logging
import os
import re
from typing import Any, Dict, List, Optional

import requests

from chask_foundation.backend.agent_wrapper import (
    AgentConfig,
    AgentFunctionBackend,
    AgentWrapper,
)
from chask_foundation.backend.models import OrchestrationEvent
from api.orchestrator_requests import orchestrator_api_manager
from api.pipeline_requests import pipeline_api_manager
from api.internal_whatsapp_requests import internal_whatsapp_api_manager

from .whatsapp_prompt_builder import (
    apply_template_variables,
    build_auth_rematch_directive_text,
    build_whatsapp_system_prompt,
    get_whatsapp_prompt_data,
    is_platform_base_assistant,
)
from .whatsapp_event_formatter import WhatsAppEventFormatter, WHATSAPP_DEFAULT_EVENTS
from .form_tool_contract import (
    apply_form_schema,
    build_collection_directive,
    can_resubmit,
    parse_form_context,
    remedy_recovery_active,
    remove_send_pipeline_tool,
)

LAMBDA_NAME = os.getenv("AWS_LAMBDA_FUNCTION_NAME", "whatsapp_agent_llm")
logger = logging.getLogger(__name__)

# =============================================================================
# Operator reminder
# =============================================================================

OPERATOR_REMINDER_TEXT = (
    "IMPORTANTE: El requerimiento está esperando una respuesta con la información "
    "solicitada. Usa la herramienta EnviarMensajeAlRequerimientoFn para enviar la "
    "información recopilada del usuario. Si ya enviaste la información o no aplica, "
    "ignora este mensaje."
)

PIPELINE_COLLECTION_REMINDER = (
    "Recuerda: hay un flujo activo esperando datos. "
    "Pregunta en un solo mensaje por TODOS los campos missing/invalid del último resultado; "
    "no vuelvas a pedir accepted. Cuando tengas información nueva, llama a "
    "SendPipelineDataFn usando exclusivamente el formulario canónico."
)

TENANT_MCP_SYSTEM_GUARD = (
    "\n\n[Instrucciones Tenant MCP]\n"
    "- Si el usuario pregunta qué puedes hacer, qué herramientas MCP hay, "
    "o capacidades disponibles, responde usando las descripciones de las "
    "herramientas descubiertas. Para preguntas de capacidades, normalmente "
    "basta responder con WhatsappAlUsuarioFn sin ejecutar tenant_mcp.\n"
    "- Cuando recibas un Resultado Tenant MCP completado en el historial, "
    "puedes resumir ese resultado en español y responder al usuario con "
    "WhatsappAlUsuarioFn.\n"
    "- Cuando recibas un Resultado Tenant MCP fallido, revisa el detalle del "
    "error y los parámetros faltantes. Puede ser útil intentar nuevamente si "
    "puedes corregir los parámetros; evita repetir la misma llamada con los "
    "mismos parámetros fallidos.\n"
    "- En llamadas exitosas, evita repetir tenant_mcp con la misma función, "
    "acción y parámetros si el resultado ya permite responder.\n"
    "[Fin Instrucciones Tenant MCP]"
)

PIPELINE_COLLECTION_TOOL_NAMES = {"WhatsappAlUsuarioFn", "SendPipelineDataFn"}
PIPELINE_COLLECTION_TOOL = "SendPipelineDataFn"
DIRECTIVE_REQUIRED_TOOL_KEYS = (
    "required_directive_tools",
    "required_tools",
)
TOOL_DIRECTIVE_RE = re.compile(
    r"(?:llama(?:\s+a)?(?:\s+la\s+funci[oó]n)?|usa(?:\s+la\s+herramienta)?|call|use)\s+"
    r"(?P<tool>[A-Za-z_][A-Za-z0-9_]*Fn)\b",
    re.IGNORECASE,
)
WHATSAPP_SEND_TOOL_NAMES = {"WhatsappAlUsuarioFn"}


def _reasoning_effort_for_call(model: str, has_tools: bool) -> Optional[str]:
    """Return a chat/completions-safe reasoning policy for ``model``.

    Reasoning-capable families receive ``reasoning_effort``. Legacy models
    must omit it. GPT-5 models with tools use the lowest compatible effort.
    GPT-5-mini requires ``minimal``. GPT-6 is not recognized by LiteLLM 1.80,
    so it uses ``none`` and the caller allowlists the parameter explicitly.
    """
    bare_model = (model or "").rsplit("/", 1)[-1].lower()
    if bare_model.startswith("gpt-6"):
        return "none"
    if not bare_model.startswith(("gpt-5", "o1", "o3", "o4")):
        return None
    if has_tools and bare_model.startswith("gpt-5"):
        if bare_model.startswith("gpt-5-mini"):
            return "minimal"
        return "none"
    return "medium"


# Observability allowlist only, NOT a control-flow gate: a status string
# outside this set still resolves correctly to "not collecting" in
# _collection_status(), it only additionally logs a warning so we notice
# chask_api introducing a new status. Do NOT reinstate a raise/deadlock branch
# for values missing from this set — that is exactly the bug this allowlist
# used to cause (a session in an unlisted status permanently lost
# SendPipelineDataFn and could never recover).
RECOGNIZED_SESSION_STATUSES = {
    "active", "completed", "closed", "obtaining_data", "creating_pipeline",
    "collecting_pipeline_data", "executing_pipeline", "paused", "failed", "timed_out",
    "paused_error_loop", "created", "canceled", "cancelled",
}
OPERATOR_WHATSAPP_DIRECTIVE = (
    "Esta instrucción viene del operador para responder al usuario por WhatsApp. "
    "Debes usar únicamente WhatsappAlUsuarioFn; no envíes datos del formulario."
)


def _with_tenant_mcp_system_guard(prompt: str) -> str:
    """Append the Tenant MCP loop guard once to the system prompt."""
    if "[Instrucciones Tenant MCP]" in prompt:
        return prompt
    return f"{prompt}{TENANT_MCP_SYSTEM_GUARD}"


def _control_plane_api_base_url() -> str:
    """Return the chask_api /api/v2 base URL with an explicit scheme."""
    base_url = (
        os.getenv("CHASK_API_BASE_URL")
        or os.getenv("BASE_DOMAIN")
        or "https://app.chask.io"
    ).strip().rstrip("/")
    if "://" not in base_url:
        base_url = f"https://{base_url}"
    if not base_url.endswith("/api/v2"):
        base_url = f"{base_url}/api/v2"
    return base_url


def _filter_pipeline_collection_tools(schemas: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Keep only tools that are safe while collecting pipeline data."""
    return [
        schema for schema in schemas
        if _tool_name_from_schema(schema) in PIPELINE_COLLECTION_TOOL_NAMES
    ]


def _filter_send_pipeline_tools(schemas: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Keep only the canonical form submission tool."""
    return [
        schema
        for schema in schemas
        if _tool_name_from_schema(schema) == "SendPipelineDataFn"
    ]

def _filter_whatsapp_send_tools(schemas: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Keep only the user-facing WhatsApp send tool."""
    return [schema for schema in schemas if _tool_name_from_schema(schema) in WHATSAPP_SEND_TOOL_NAMES]
PLATFORM_BASE_ASSISTANT_PROMPT = (
    "Eres el asistente base de WhatsApp de la plataforma Chask, atendiendo a {bot_name}.\n\n"
    "El usuario es {user_data} de la organización {organizacion_name}.\n\n"
    "Responde consultas generales sobre la plataforma, orienta al usuario, y ayuda con lo que "
    "necesite. No tienes contexto de pipelines ni flujos activos en esta sesión — actúa como "
    "asistente conversacional general.\n\n"
    "Responde en el idioma del usuario. Sé conciso y directo."
)


def _runtime_tenant_mcp_context(
    oe: OrchestrationEvent,
    _gateway_function: Dict[str, Any],
) -> Dict[str, Any]:
    """Resolve Tenant MCP discovery against the runtime organization."""
    org_uuid = str(oe.organization.organization_id)
    headers = {
        "Organization-ID": org_uuid,
        "Content-Type": "application/json",
    }
    if oe.access_token:
        headers["Authorization"] = f"Bearer {oe.access_token}"

    api_base_url = _control_plane_api_base_url()

    response = requests.get(
        f"{api_base_url}/organizations/lookup-slug",
        params={"org_uuid": org_uuid},
        headers=headers,
        timeout=10,
    )
    if response.status_code == 404:
        response = requests.get(
            f"{api_base_url}/organizations/get-org",
            params={"org_uuid": org_uuid},
            headers=headers,
            timeout=10,
        )
    response.raise_for_status()
    data = response.json()
    slug = data.get("slug")
    organization = data.get("organization")
    if not slug and isinstance(organization, dict):
        slug = organization.get("slug")
    if not slug:
        raise RuntimeError(f"Could not resolve tenant MCP slug for org {org_uuid}")

    return {
        "slug": str(slug),
        "branch": os.getenv("CHASK_TENANT_BRANCH", "prod"),
        "tenant_organization_id": org_uuid,
        "organization_name": oe.organization.organization_name,
    }


_PAUSE_BLOCK_FIELDS = (
    ("reason", "reason"),
    ("awaiting_for", "awaiting_for"),
    ("related_task", "related_task"),
    ("node", "nodo_pausado"),
)

_PAUSE_PROMPT_RE = re.compile(
    r"Pausando por:\s*(?P<reason>.*?),\s*"
    r"Esperando:\s*(?P<awaiting_for>.*?),\s*"
    r"Nodo:\s*(?P<related_task>.*)$"
)


def _should_inject_operator_reminder(events: List[Dict[str, Any]]) -> bool:
    """Return True when an operator reminder should be injected.

    Conditions:
    1. At least one operator message exists (message_to_whatsapp_agent).
    2. The last relevant message is from the user (received_whatsapp_message).
    """
    sorted_events = sorted(events, key=lambda x: x.get("created_at", ""))

    has_operator = False
    last_relevant = None

    for evt in sorted_events:
        event_type = evt.get("event_type", "")
        if event_type == "message_to_whatsapp_agent":
            has_operator = True
            last_relevant = "operator"
        elif event_type == "received_whatsapp_message":
            last_relevant = "user"

    return has_operator and last_relevant == "user"


def _format_pause_block_value(value: Any) -> str:
    """Render structured pause-block values without inventing fields."""
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    return str(value)


def _build_pause_block_system_message(
    pause_block: Optional[Dict[str, Any]],
) -> Optional[Dict[str, str]]:
    """Build the pause context message from non-empty pause_block values."""
    if not isinstance(pause_block, dict):
        return None

    fields = []
    for field_name, label in _PAUSE_BLOCK_FIELDS:
        value = pause_block.get(field_name)
        if value is None or value == "":
            continue
        fields.append(f"{label}={_format_pause_block_value(value)}")

    if not fields:
        return None

    content = (
        "[Bloque de pausa] Esta sesión estaba pausada. "
        f"{'; '.join(fields)}. "
        "Aplica el Protocolo de reanudación desde pausa: si el nuevo mensaje "
        "NO es awaiting_for, NO lo reenvíes con EnviarMensajeAlRequerimiento; "
        "primero enruta la nueva intención."
    )
    return {"role": "system", "content": content}


def _pause_block_from_tool_args(args: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize PauseOrchestrationFn args into the pause_block shape."""
    return {
        "reason": args.get("reason") or args.get("reason_to_pause"),
        "awaiting_for": args.get("awaiting_for"),
        "related_task": args.get("related_task"),
        "node": args.get("node") or args.get("related_task"),
    }


def _extract_pause_block_from_events(
    events: List[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    """Best-effort fallback using already-fetched same-session event history."""
    for evt in reversed(events):
        extra = evt.get("extra_params")
        if not isinstance(extra, dict):
            continue

        pause_block = extra.get("pause_block")
        if isinstance(pause_block, dict):
            return pause_block

        for tool_call in extra.get("tool_calls") or []:
            if tool_call.get("name") != "PauseOrchestrationFn":
                continue
            args = tool_call.get("args") or {}
            if isinstance(args, dict):
                return _pause_block_from_tool_args(args)

        if evt.get("event_type") == "pause_orchestration":
            prompt = evt.get("prompt", "")
            match = _PAUSE_PROMPT_RE.search(prompt)
            if match:
                pause_args = match.groupdict()
                pause_args["node"] = pause_args.get("related_task")
                return pause_args

    return None


def _tool_name_from_schema(schema: Dict[str, Any]) -> Optional[str]:
    """Extract a tool name from either an OpenAI tool schema (``{"function":
    {"name": ...}}``) or a raw equipped-function API object (``{"display_name":
    ..., "function_name": ...}``), whichever shape ``schema`` happens to be.
    """
    if not isinstance(schema, dict):
        return None

    function_schema = schema.get("function")
    if isinstance(function_schema, dict) and function_schema.get("name"):
        return str(function_schema["name"])

    for key in ("name", "display_name", "function_name"):
        value = schema.get(key)
        if value:
            return str(value)
    return None


def _equipped_tool_names(function_schemas: List[Dict[str, Any]]) -> set[str]:
    return {
        name
        for name in (_tool_name_from_schema(schema) for schema in function_schemas)
        if name
    }


def _record_withheld(
    agent: Any, before: List[Dict[str, Any]], after: List[Dict[str, Any]]
) -> None:
    """Record any tool present in ``before`` but absent from ``after`` on ``agent``.

    A plain function rather than a method: diffs actual removals instead of
    enumerating which tool a given filter is expected to drop, so every
    withholding site — present or future, in this class or the base class —
    is covered by construction. ``_missing_required_directive_tools`` only
    needs to subtract the accumulated ``agent._withheld_tools`` set.
    Accumulates across calls (e.g. a pipeline-conditional exclusion at init
    time plus a per-turn collection-status exclusion later) instead of
    resetting, so earlier recordings are never silently dropped.
    """
    withheld = getattr(agent, "_withheld_tools", None) or set()
    withheld |= _equipped_tool_names(before) - _equipped_tool_names(after)
    agent._withheld_tools = withheld


def _is_collection_remedy_recovery(events: List[Dict[str, Any]]) -> bool:
    """Return whether a collection recovery nudge is active for this turn.

    Single read site for the ``collection_remedy_recovery`` marker so the two
    consumers — tool equipping in ``_select_tools_for_event`` and the
    directive text in ``_prepare_messages`` — can never drift out of sync.
    See ``remedy_recovery_active`` for why this reads event history rather
    than the current event's ``extra_params``.
    """
    return remedy_recovery_active(events)


def _select_tools_for_event(agent: Any) -> List[Dict[str, Any]]:
    """Choose the safe, canonical tool subset for the agent's current event.

    A module-level function (like ``_record_withheld``) rather than a method,
    so it stays call-compatible with the ``SimpleNamespace``-based unit tests
    that invoke ``_tools_for_current_event`` unbound.
    """
    status = agent._collection_status()
    if (
        agent.orchestration_event.event_type == "message_to_whatsapp_agent"
        and status is not True
    ):
        tools = _filter_whatsapp_send_tools(agent.function_schemas)
        if not tools:
            # Previously an uncaught RuntimeError propagating out of
            # process_request. Degrade instead of crashing: fall back to the
            # full toolset minus SendPipelineDataFn, so the agent can still
            # respond without this misconfiguration widening exposure to
            # pipeline-data submission.
            logger.error(
                "WhatsappAlUsuarioFn not equipped for message_to_whatsapp_agent; "
                "falling back to full toolset instead of aborting the turn"
            )
            return remove_send_pipeline_tool(agent.function_schemas)
        return tools
    if is_platform_base_assistant(agent.orchestration_event):
        return agent.function_schemas

    if status is False:
        return agent.function_schemas
    tools = _filter_pipeline_collection_tools(agent.function_schemas)
    if status is None:
        logger.error("Collection status unavailable; failing closed to user-send only")
        return remove_send_pipeline_tool(tools)
    context = agent._get_form_context()
    if context is None:
        logger.error("Canonical form unavailable; SendPipelineDataFn disabled")
        return remove_send_pipeline_tool(tools)
    if not getattr(agent, "_history_available", False):
        logger.error("Event history unavailable; SendPipelineDataFn disabled")
        return remove_send_pipeline_tool(tools)
    resubmit_allowed = can_resubmit(
        getattr(agent, "_raw_events", []), "received_whatsapp_message", context.state
    )
    remedy_recovery = _is_collection_remedy_recovery(getattr(agent, "_raw_events", []))
    if not resubmit_allowed:
        if not remedy_recovery:
            logger.info(
                "SendPipelineDataFn withheld: can_resubmit() is False "
                "(no new relevant user input since the last submission result)"
            )
            return remove_send_pipeline_tool(tools)
        logger.info(
            "SendPipelineDataFn retained despite can_resubmit()=False: "
            "collection_remedy_recovery marker present on this recovery turn"
        )
    return apply_form_schema(tools, context)


def _coerce_tool_names(value: Any) -> List[str]:
    if isinstance(value, str):
        return [value]
    if not isinstance(value, (list, tuple, set)):
        return []

    names = []
    for item in value:
        if isinstance(item, str) and item:
            names.append(item)
    return names


def _directive_required_tools(
    orchestration_event: OrchestrationEvent,
    messages: List[Dict[str, Any]],
    *,
    collecting_pipeline_data: bool,
) -> List[str]:
    """Return tools the current directive requires before an LLM call.

    Explicit ``extra_params`` requirements are authoritative. The generated
    pipeline-collection reminder also requires its canonical submission tool.
    Arbitrary system prompts and conversation history are not tool contracts.
    """
    required: List[str] = []
    extra_params = orchestration_event.extra_params or {}
    for key in DIRECTIVE_REQUIRED_TOOL_KEYS:
        required.extend(_coerce_tool_names(extra_params.get(key)))

    if (
        getattr(orchestration_event, "event_type", None) != "message_to_whatsapp_agent"
        and collecting_pipeline_data
        and any(
            message.get("role") == "system"
            and PIPELINE_COLLECTION_REMINDER in str(message.get("content") or "")
            for message in messages
        )
    ):
        required.append(PIPELINE_COLLECTION_TOOL)

    deduped: List[str] = []
    for name in required:
        if name and name not in deduped:
            deduped.append(name)
    return deduped


# =============================================================================
# AgentConfig
# =============================================================================

WHATSAPP_CONFIG = AgentConfig(
    source_name="agent",
    request_event_type="received_whatsapp_message",
    response_event_type="response_to_whatsapp_message",
    enabled_event_types={
        "received_whatsapp_message",
        "response_to_whatsapp_message",
        "message_to_whatsapp_agent",
        "function_call",
        "function_call_response",
        "function_call_async_error",
        "analyst_request",
        "analyst_response",
        "context",
        "batch_tool_execution",
        "execute_plan",
    },
    prompt_builder=build_whatsapp_system_prompt,
    trigger_event_types=[
        "need_agent_whatsapp",
        "function_call_response",
        "function_call_async_error",
        "execute_plan",
        "user_authenticated",
        "notify_whatsapp",
        "message_to_whatsapp_agent",
    ],
    socket_name="whatsapp_agent",
    enable_dynamic_tools=True,
    dynamic_tool_context_resolver=_runtime_tenant_mcp_context,
    dynamic_tool_top_k=5,
    forward_topic="orchestrator",
    default_prompt=(
        "Eres un modelo de lenguaje desarrollado por Chask. "
        "Asiste al usuario con sus requerimientos."
    ),
)


# =============================================================================
# Custom AgentWrapper
# =============================================================================


def _has_images(messages: List[Dict[str, Any]]) -> bool:
    return any(isinstance(message.get("content"), list) for message in messages)


def _without_images(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """The same messages with each photo reduced to its text part."""
    plain = []
    for message in messages:
        content = message.get("content")
        if isinstance(content, list):
            text = "\n".join(part.get("text", "") for part in content if isinstance(part, dict) and part.get("type") == "text")
            message = {**message, "content": text}
        plain.append(message)
    return plain

class _WhatsAppAgentWrapper(AgentWrapper):
    """AgentWrapper subclass with WhatsApp-specific message preparation.

    Overrides _prepare_messages to:
    - Use WhatsAppEventFormatter instead of the generic AgentEventFormatter
    - Inject operator reminder when applicable
    - Inject special event messages for user_authenticated / notify_whatsapp
    """

    _form_context: Any = None
    _form_context_loaded = False
    _collection_status_loaded = False
    _collection_status_value: Optional[bool] = None
    _active_requirement_response: Optional[Dict[str, Any]] = None
    _history_available = False
    _withheld_tools: Optional[set] = None

    def _build_system_prompt(self) -> str:
        """Build system prompt, applying template variables to socket context.

        When an admin assigns a socket context (via LLM context UI), the base
        AgentWrapper returns it raw — skipping the prompt_builder and leaving
        {bot_name}, {organizacion_name}, etc. unresolved.
        """
        oe = self.orchestration_event

        if is_platform_base_assistant(oe):
            return _with_tenant_mcp_system_guard(
                apply_template_variables(
                    PLATFORM_BASE_ASSISTANT_PROMPT, get_whatsapp_prompt_data(oe)
                )
            )

        if self.config.socket_name:
            socket_prompt = self._fetch_socket_context()
            if socket_prompt:
                logger.info("Applying template variables to socket-assigned context")
                data = get_whatsapp_prompt_data(oe)
                return _with_tenant_mcp_system_guard(
                    apply_template_variables(socket_prompt, data)
                )

        return _with_tenant_mcp_system_guard(build_whatsapp_system_prompt(oe))

    def _call_llm(
        self,
        messages: List[Dict[str, Any]],
        force_tool_call: bool = True,
        tool_schemas: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """Call the LLM with WhatsApp-specific metadata and optional tool enforcement.

        Args:
            messages: Prepared message list to send to the LLM.
            force_tool_call: When True and tools are available, sets
                tool_choice="required" to ensure the model responds with a
                tool call. Set to False for notify_whatsapp direct responses.
            tool_schemas: Final tool schemas for this turn. When omitted, they
                are derived from the current event.
        """
        model_family = self.model.lower().strip().rsplit("/", 1)[-1]
        is_gpt6 = model_family.startswith("gpt-6")
        temperature = 1.0 if model_family.startswith("gpt-5") or is_gpt6 else 0.7
        if tool_schemas is None:
            tool_schemas = self._tools_for_current_event()

        extra_kwargs: Dict[str, Any] = {}
        if force_tool_call and tool_schemas:
            is_outbound_directive = (
                self.orchestration_event.event_type == "message_to_whatsapp_agent"
                and self._collection_status() is not True
            )
            if is_outbound_directive:
                extra_kwargs["tool_choice"] = {
                    "type": "function",
                    "function": {"name": "WhatsappAlUsuarioFn"},
                }
            else:
                extra_kwargs["tool_choice"] = "required"

        reasoning_effort = _reasoning_effort_for_call(self.model, bool(tool_schemas))
        if reasoning_effort is not None:
            extra_kwargs["reasoning_effort"] = reasoning_effort
        if is_gpt6:
            # LiteLLM 1.80 does not know gpt-6 yet. Allow this OpenAI field.
            extra_kwargs["allowed_openai_params"] = ["reasoning_effort"]

        def _chat(turn_messages: List[Dict[str, Any]]) -> Dict[str, Any]:
            return self.llm_client.chat(
                messages=turn_messages,
                tools=tool_schemas if tool_schemas else None,
                temperature=temperature,
                caller_function="whatsapp_agent.get_response",
                metadata={
                    "event_type": self.orchestration_event.event_type,
                    "lambda_name": LAMBDA_NAME,
                },
                **extra_kwargs,
            )

        try:
            response = _chat(messages)
        except Exception:
            if not _has_images(messages):
                raise
            response = {"success": False}
        if not response.get("success", True) and _has_images(messages):
            # A photo the model could not open must not cost the customer the reply.
            logger.warning("LLM call with customer photos failed; retrying without them")
            response = _chat(_without_images(messages))

        if not response.get("success", True):
            error_msg = response.get("error", "Unknown LLM error")
            raise Exception(f"LLM call failed: {error_msg}")

        return response

    def _filter_pipeline_conditional(
        self,
        equipped_functions: List[Dict[str, Any]],
        has_active_pipeline: Optional[bool] = None,
        **kwargs: Any,
    ) -> List[Dict[str, Any]]:
        """Keep pipeline tools when active pipeline context is in extra_params.

        Foundation's default filter only checks ``orchestration_event.pipeline_id``
        (and, as of the ``has_active_pipeline`` kwarg, the API's own session-context
        decision). Collection continuations commonly carry the active pipeline id in
        ``extra_params`` instead, so filtering solely on those signals can drop
        SendPipelineDataFn before canonical form filtering can run. ``**kwargs``
        absorbs any future signals the base class starts passing so a base-class
        signature change doesn't crash this override again.

        Runs during ``AgentWrapper.__init__`` (via ``_fetch_equipped_functions``),
        before ``self.function_schemas`` even exists — any ``is_pipeline_conditional``
        tool the base class strips here (e.g. EnviarMensajeAlRequerimientoFn with no
        active pipeline) is gone from ``function_schemas`` for the rest of the
        request, so this is the only place that can ever record it as withheld.
        """
        extra_params = self.orchestration_event.extra_params or {}
        pipeline_id = (
            getattr(self.orchestration_event, "pipeline_id", None)
            or extra_params.get("pipeline_id")
            or extra_params.get("pipeline_uuid")
        )
        if pipeline_id or extra_params.get("collecting_pipeline_data_gate"):
            result = equipped_functions
        else:
            result = super()._filter_pipeline_conditional(
                equipped_functions, has_active_pipeline=has_active_pipeline, **kwargs
            )
        _record_withheld(self, equipped_functions, result)
        return result

    def _tools_for_current_event(self) -> List[Dict[str, Any]]:
        """Return only safe, canonical tools while collecting pipeline data.

        Any tool present in ``self.function_schemas`` but absent from the
        returned list is recorded on ``_withheld_tools`` (via the single
        ``_record_withheld`` call below) so ``_missing_required_directive_tools``
        never flags a directive requirement this method just deliberately
        refused to equip — regardless of which branch of ``_select_tools_for_event``
        did the refusing.
        """
        result = _select_tools_for_event(self)
        _record_withheld(self, self.function_schemas, result)
        return result

    def _collection_status(self) -> Optional[bool]:
        """Return True/False when confirmed, or None on status lookup failure."""
        if self._collection_status_loaded:
            return self._collection_status_value
        self._collection_status_loaded = True
        try:
            response = orchestrator_api_manager.call(
                "get_active_requirement_for_os",
                orchestration_session_uuid=self.orchestration_event.orchestration_session_uuid,
                access_token=self.orchestration_event.access_token,
                organization_id=self.orchestration_event.organization.organization_id,
            )
            if not isinstance(response, dict) or response.get("success") is False or response.get("error"):
                raise ValueError("Malformed collection-status response")
            session_status = response.get("session_status")
            if not isinstance(session_status, str):
                raise ValueError(f"Malformed session_status field: {session_status!r}")
        except Exception as exc:
            logger.error("Failed to determine collection status: %s", exc)
            self._collection_status_value = None
            return self._collection_status_value

        if session_status not in RECOGNIZED_SESSION_STATUSES:
            # Any status string chask_api reports is, by definition, not the
            # "collecting_pipeline_data" state we gate on below. Fail open to
            # "not collecting" instead of indeterminate so a newly introduced
            # status can never strip SendPipelineDataFn and deadlock the agent.
            logger.warning(
                "Unrecognized session status %r; treating as not collecting", session_status
            )
        self._active_requirement_response = response
        self._collection_status_value = session_status == "collecting_pipeline_data"
        return self._collection_status_value

    def _is_collecting_pipeline_data(self) -> bool:
        return self._collection_status() is True

    def _get_form_context(self):
        """Fetch and cache the active pipeline's canonical form schema."""
        if self._form_context_loaded:
            return self._form_context
        self._form_context_loaded = True
        try:
            if self._collection_status() is not True:
                return None
            active = self._active_requirement_response or {}
            pipeline_id = (active.get("active_pipeline") or {}).get("id")
            if not pipeline_id:
                return None
            session_uuid = self.orchestration_event.orchestration_session_uuid
            request_auth = {
                "access_token": self.orchestration_event.access_token,
                "organization_id": self.orchestration_event.organization.organization_id,
            }
            self._ensure_runtime_required_data_form_registered()
            runtime_request = pipeline_api_manager.call(
                "get_active_runtime_required_data_request",
                orchestration_session_uuid=session_uuid,
                **request_auth,
            )
            if isinstance(runtime_request, dict) and runtime_request.get("active") is True:
                request_uuid = runtime_request.get("required_data_request_uuid")
                if not request_uuid:
                    raise ValueError("Active runtime required-data request UUID is unavailable")
                form = pipeline_api_manager.call(
                    "get_runtime_required_data_form",
                    required_data_request_uuid=request_uuid,
                    orchestration_session_uuid=session_uuid,
                    **request_auth,
                )
            else:
                self._ensure_get_required_data_form_registered()
                form = pipeline_api_manager.call(
                    "get_required_data_form",
                    pipeline_id=pipeline_id,
                    orchestration_session_uuid=session_uuid,
                    **request_auth,
                )
            self._form_context = parse_form_context(active, form)
        except Exception as exc:
            logger.error("Failed to load canonical pipeline form: %s", exc)
            self._form_context = None
        return self._form_context

    @staticmethod
    def _ensure_get_required_data_form_registered() -> None:
        if "get_required_data_form" in getattr(pipeline_api_manager, "endpoints", {}):
            return

        @pipeline_api_manager.register("get_required_data_form", "get-required-data-form", method="GET")
        def get_required_data_form(*, pipeline_id: str, orchestration_session_uuid: str):
            return {
                "params": {
                    "pipeline_id": pipeline_id,
                    "orchestration_session_uuid": orchestration_session_uuid,
                }
            }

    @staticmethod
    def _ensure_runtime_required_data_form_registered() -> None:
        endpoints = getattr(pipeline_api_manager, "endpoints", {})
        if "get_active_runtime_required_data_request" not in endpoints:
            @pipeline_api_manager.register(
                "get_active_runtime_required_data_request",
                "get-active-runtime-required-data-request",
                method="GET",
            )
            def get_active_runtime_required_data_request(*, orchestration_session_uuid: str):
                return {"params": {"orchestration_session_uuid": orchestration_session_uuid}}

        if "get_runtime_required_data_form" not in endpoints:
            @pipeline_api_manager.register(
                "get_runtime_required_data_form",
                "get-runtime-required-data-form",
                method="GET",
            )
            def get_runtime_required_data_form(
                *, required_data_request_uuid: str, orchestration_session_uuid: str
            ):
                return {
                    "params": {
                        "required_data_request_uuid": required_data_request_uuid,
                        "orchestration_session_uuid": orchestration_session_uuid,
                    }
                }

    def _get_conversation_history_for_tools(self) -> List[Dict[str, Any]]:
        """Use WhatsApp-formatted history for tenant MCP preflight discovery."""
        if self._conversation_history_cache is None:
            self._conversation_history_cache = self._build_whatsapp_conversation_history()
        return self._conversation_history_cache

    def _prepare_messages(self) -> List[Dict[str, Any]]:
        system_prompt = self._build_system_prompt()
        conversation_history = self._build_whatsapp_conversation_history()
        collecting_pipeline_data = (
            not is_platform_base_assistant(self.orchestration_event)
            and self._is_collecting_pipeline_data()
        )
        current_extra = self.orchestration_event.extra_params or {}
        pause_block = current_extra.get("pause_block")
        pause_source = "current_event"
        if not isinstance(pause_block, dict):
            pause_block = _extract_pause_block_from_events(getattr(self, "_raw_events", []))
            pause_source = "event_history"

        pause_block_message = _build_pause_block_system_message(pause_block)

        # Operator reminder
        if (
            not collecting_pipeline_data
            and hasattr(self, "_raw_events")
            and _should_inject_operator_reminder(self._raw_events)
        ):
            conversation_history.append({"role": "system", "content": OPERATOR_REMINDER_TEXT})
            logger.info("Injected operator reminder")

        # Special trigger events
        event_type = self.orchestration_event.event_type
        if event_type in ("user_authenticated", "notify_whatsapp"):
            conversation_history.append(
                {"role": "system", "content": self.orchestration_event.prompt}
            )
        elif event_type == "message_to_whatsapp_agent":
            conversation_history.append(
                {"role": "system", "content": OPERATOR_WHATSAPP_DIRECTIVE}
            )

        messages: List[Dict[str, Any]] = [{"role": "system", "content": system_prompt}]
        messages.extend(conversation_history)

        # Pipeline collection reminder (appended as last message)
        if collecting_pipeline_data:
            context = self._get_form_context()
            contract = (
                build_collection_directive(
                    context,
                    getattr(self, "_raw_events", []),
                    "received_whatsapp_message",
                    remedy_recovery=_is_collection_remedy_recovery(getattr(self, "_raw_events", [])),
                )
                if context is not None
                else "El formulario canónico no está disponible. No envíes datos ni inventes campos."
            )
            reminder = {
                "role": "system",
                "content": f"{PIPELINE_COLLECTION_REMINDER}\n{contract}",
            }
            messages.append(reminder)
            logger.info("Injected pipeline collection reminder")

        auth_rematch_directive = build_auth_rematch_directive_text(self.orchestration_event)
        if auth_rematch_directive:
            messages.append({"role": "system", "content": auth_rematch_directive})
            logger.info("Injected auth_rematch directive as trailing system message")

        if pause_block_message:
            messages.append(pause_block_message)
            logger.info("Injected pause_block context from %s", pause_source)

        return messages

    def _build_whatsapp_conversation_history(self) -> List[Dict[str, Any]]:
        """Fetch events and format with WhatsAppEventFormatter."""
        try:
            response = orchestrator_api_manager.call(
                "get_orchestration_events",
                orchestration_session_id=self.orchestration_event.orchestration_session_uuid,
                access_token=self.orchestration_event.access_token,
                organization_id=self.orchestration_event.organization.organization_id,
            )

            if not isinstance(response, dict) or response.get("success") is False or response.get("error"):
                raise ValueError("Malformed event-history response")
            orchestration_events = response.get("orchestration_events")
            if not isinstance(orchestration_events, list):
                raise ValueError("Event history is missing or malformed")
            self._history_available = True
            logger.info(f"Retrieved {len(orchestration_events)} orchestration events")

            # Store raw events for operator reminder check
            self._raw_events = orchestration_events

            # Build channel map
            channel_map: Dict[str, Any] = {}
            if self.orchestration_event.channel_id:
                channel_map[self.orchestration_event.channel_id] = (0, "whatsapp")

            relevant = [
                evt for evt in orchestration_events
                if evt.get("event_type") in WHATSAPP_DEFAULT_EVENTS
            ]

            return WhatsAppEventFormatter.format_events(
                relevant,
                channel_map=channel_map,
                enabled_events=WHATSAPP_DEFAULT_EVENTS,
            )

        except Exception as e:
            self._history_available = False
            self._raw_events = []
            logger.error(f"Failed to build WhatsApp conversation history: {e}")
            return []


# =============================================================================
# FunctionBackend
# =============================================================================

class FunctionBackend(AgentFunctionBackend):
    """WhatsApp agent backend.

    Preserves the handler.py contract:
        FunctionBackend(oe, key, model).process_request()
    """

    def __init__(
        self,
        orchestration_event: OrchestrationEvent,
        openai_api_key: str,
        model: str,
    ):
        model = model or "gpt-5.1-2025-11-13"
        super().__init__(
            config=WHATSAPP_CONFIG,
            orchestration_event=orchestration_event,
            openai_api_key=openai_api_key,
            model=model,
        )

    def _handle_agent_request(self) -> str:
        """Use _WhatsAppAgentWrapper for WhatsApp-specific message preparation.

        WhatsApp-specific flow:
        1. Get initial LLM response with tool_choice="required"
        2. If tool call -> invoke tool, return "requested_orchestrator_assistance"
        3. If no tool call (edge case) -> re-invoke via Kafka with explicit
           instruction to use a tool
        """
        agent = None
        try:
            agent = _WhatsAppAgentWrapper(
                config=self.config,
                orchestration_event=self.orchestration_event,
                openai_api_key=self.openai_api_key,
                model=self.model,
            )

            # Handle notify_whatsapp specially - direct response, no tools
            if self.orchestration_event.event_type == "notify_whatsapp":
                return self._handle_notify_whatsapp(agent)

            messages = agent._prepare_messages()
            collecting_pipeline_data = (
                not is_platform_base_assistant(self.orchestration_event)
                and agent._is_collecting_pipeline_data()
            )
            final_tool_schemas = agent._tools_for_current_event()
            missing_required_tools = self._missing_required_directive_tools(
                final_tool_schemas,
                messages,
                collecting_pipeline_data=collecting_pipeline_data,
                withheld_tools=getattr(agent, "_withheld_tools", None),
            )
            if missing_required_tools:
                return self._emit_missing_required_tool_failure(
                    missing_required_tools,
                )

            response = agent._call_llm(messages, tool_schemas=final_tool_schemas)
            response_message = agent._process_llm_response(response)

            if response_message == "requested_orchestrator_assistance":
                self.response_event_sent = True
                return response_message

            # Safety net: tool_choice="required" should prevent this, but if it
            # happens, re-invoke the whatsapp agent so it tries again with an
            # explicit instruction to use a tool.
            logger.warning(
                "LLM returned no tool calls despite tool_choice=required — re-invoking"
            )
            self._re_invoke_whatsapp_agent()
            return response_message
        finally:
            if agent:
                agent.shutdown()

    def _missing_required_directive_tools(
        self,
        final_tool_schemas: List[Dict[str, Any]],
        messages: List[Dict[str, Any]],
        *,
        collecting_pipeline_data: bool,
        withheld_tools: Optional[set] = None,
    ) -> List[str]:
        """Tools the directive requires but that were not equipped.

        Deliberately withheld tools (``withheld_tools``) are excluded from
        the result — a tool a guard already refused to equip is never
        re-flagged as missing.
        """
        required_tools = _directive_required_tools(
            self.orchestration_event,
            messages,
            collecting_pipeline_data=collecting_pipeline_data,
        )
        if not required_tools:
            return []

        withheld_tools = withheld_tools or set()
        equipped_tools = _equipped_tool_names(final_tool_schemas)
        return [
            tool
            for tool in required_tools
            if tool not in equipped_tools and tool not in withheld_tools
        ]

    def _emit_missing_required_tool_failure(
        self,
        missing_tools: List[str],
    ) -> str:
        message = (
            "Directive required tools that were not equipped: "
            f"{', '.join(missing_tools)}"
        )
        self._send_function_call_async_error(
            message,
            error_type="directive_required_tool_missing",
            extra_params={
                "missing_required_tools": missing_tools,
                "required_tools_validation": "failed",
            },
        )
        return message

    def _send_function_call_async_error(
        self,
        message: str,
        *,
        error_type: str,
        extra_params: Dict[str, Any],
    ) -> None:
        if self.response_event_sent:
            logger.warning("[DUPLICATE_GUARD] Failure response already sent, skipping")
            return

        oe = self.orchestration_event
        failure_extra = {
            "is_error": True,
            "error_type": error_type,
            "original_source": "agent",
            "source_event_type": oe.event_type,
            **extra_params,
        }

        evolve_response = orchestrator_api_manager.call(
            "evolve_event",
            parent_event_uuid=str(oe.event_id),
            event_type="function_call_async_error",
            source="agent",
            target="orchestrator",
            prompt=message,
            extra_params=failure_extra,
            access_token=oe.access_token,
            organization_id=oe.organization.organization_id,
        )

        status_code = evolve_response.get("status_code")
        if status_code and status_code not in (200, 201):
            error_msg = evolve_response.get("error", "Unknown error")
            raise Exception(f"Failed to evolve directive tool failure: {error_msg}")

        evolved_uuid = evolve_response.get("uuid")
        if not evolved_uuid:
            raise Exception("API response missing uuid for directive tool failure")

        failure_event = oe.model_copy(deep=True)
        failure_event.event_id = evolved_uuid
        failure_event.event_type = "function_call_async_error"
        failure_event.source = "agent"
        failure_event.target = "orchestrator"
        failure_event.prompt = message
        failure_event.extra_params = failure_extra

        orchestrator_api_manager.call(
            "forward_oe_to_kafka",
            orchestration_event=failure_event.model_dump(),
            topic="orchestrator",
            access_token=oe.access_token,
            organization_id=oe.organization.organization_id,
        )
        self.response_event_sent = True
        logger.error(
            "directive_required_tool_missing",
            extra={
                "event_id": str(oe.event_id),
                "missing_required_tools": extra_params.get("missing_required_tools"),
            },
        )

    def _handle_notify_whatsapp(self, agent: _WhatsAppAgentWrapper) -> str:
        """Handle notify_whatsapp events with a direct LLM response (no tools)."""
        messages = agent._prepare_messages()

        response = agent._call_llm(messages, force_tool_call=False)
        content = response.get("content", "")

        if content:
            self._send_whatsapp_response(content)

        return content

    def _re_invoke_whatsapp_agent(self) -> None:
        """Re-invoke the whatsapp agent when the LLM fails to produce a tool call.

        Emits an execute_plan event with source=agent so the orchestrator
        re-targets the whatsapp agent. The prompt instructs the LLM to always
        respond with a tool call. Failures in the API calls are not raised —
        the current invocation already returned without a tool call, so this
        is a best-effort recovery step.
        """
        oe = self.orchestration_event
        extra_params = {"original_source": "agent"}
        re_invoke_prompt = (
            "DEBES responder con una llamada a herramienta. "
            "Analiza la conversación y ejecuta la herramienta apropiada. "
            "Si necesitas enviar un mensaje de WhatsApp, usa la herramienta correspondiente."
        )

        try:
            evolve_response = orchestrator_api_manager.call(
                "evolve_event",
                parent_event_uuid=str(oe.event_id),
                event_type="execute_plan",
                source="agent",
                target="orchestrator",
                prompt=re_invoke_prompt,
                extra_params=extra_params,
                access_token=oe.access_token,
                organization_id=oe.organization.organization_id,
            )

            re_invoke_event = oe.model_copy(deep=True)
            re_invoke_event.event_type = "execute_plan"
            re_invoke_event.source = "agent"
            re_invoke_event.target = "orchestrator"
            re_invoke_event.prompt = re_invoke_prompt
            re_invoke_event.event_id = evolve_response.get("uuid", oe.event_id)
            re_invoke_event.extra_params = evolve_response.get("extra_params", extra_params)

            orchestrator_api_manager.call(
                "forward_oe_to_kafka",
                orchestration_event=re_invoke_event.model_dump(),
                topic="orchestrator",
                access_token=oe.access_token,
                organization_id=oe.organization.organization_id,
            )
            logger.info(
                "Emitted execute_plan to re-invoke whatsapp agent with tool requirement"
            )
        except Exception as e:
            logger.error(f"Failed to re-invoke whatsapp agent: {e}")

    def _send_whatsapp_response(self, response_message: str) -> None:
        """Send response as response_to_whatsapp_message with phone numbers."""
        if self.response_event_sent:
            logger.warning("[DUPLICATE_GUARD] Response already sent, skipping")
            return

        oe = self.orchestration_event
        conversation_uuid = oe.channel_id
        if not conversation_uuid:
            raise ValueError("Missing channel_id (conversation_uuid)")

        extra_params = self._get_phone_numbers(oe, conversation_uuid)
        evolved_uuid = self._evolve_response_event(oe, response_message, extra_params)
        self._forward_to_kafka(oe, evolved_uuid, response_message, extra_params)

        self.response_event_sent = True
        logger.info(f"WhatsApp response sent [evolved from {oe.event_id} -> {evolved_uuid}]")

    def _get_phone_numbers(self, oe: OrchestrationEvent, conversation_uuid: str) -> Dict[str, Any]:
        """Get user and agent phone numbers from extra_params or API."""
        original_extra = oe.extra_params or {}
        user_phone = original_extra.get("user_phone_number")
        agent_phone = original_extra.get("agent_phone_number")

        if user_phone and agent_phone:
            return {
                "user_phone_number": user_phone,
                "agent_phone_number": agent_phone,
                "original_source": "agent",
            }

        phone_data = internal_whatsapp_api_manager.call(
            "get_phone_from_conversation",
            conversation_uuid=conversation_uuid,
            access_token=oe.access_token,
            organization_id=oe.organization.organization_id,
        )

        if not user_phone:
            user_phone = phone_data.get("phone_number")
            if not user_phone:
                raise ValueError("API returned no phone_number")

        if not agent_phone:
            agent_phone = phone_data.get("phone_number_id")
            if not agent_phone:
                raise ValueError("API returned no phone_number_id")

        return {
            "user_phone_number": user_phone,
            "agent_phone_number": agent_phone,
            "original_source": "agent",
        }

    def _evolve_response_event(
        self, oe: OrchestrationEvent, response_message: str, extra_params: Dict[str, Any]
    ) -> str:
        """Evolve the orchestration event and return the new UUID."""
        evolve_response = orchestrator_api_manager.call(
            "evolve_event",
            parent_event_uuid=str(oe.event_id),
            event_type="response_to_whatsapp_message",
            source="agent",
            target="whatsapp",
            prompt=response_message,
            extra_params=extra_params,
            access_token=oe.access_token,
            organization_id=oe.organization.organization_id,
        )

        status_code = evolve_response.get("status_code")
        if status_code and status_code not in (200, 201):
            raise Exception(f"Failed to evolve event: {evolve_response.get('error', 'Unknown')}")

        evolved_uuid = evolve_response.get("uuid")
        if not evolved_uuid:
            raise Exception("API response missing uuid for evolved event")

        return evolved_uuid

    def _forward_to_kafka(
        self, oe: OrchestrationEvent, evolved_uuid: str, response_message: str, extra_params: Dict[str, Any]
    ) -> None:
        """Forward the response event to Kafka."""
        response_event = oe.model_copy(deep=True)
        response_event.event_id = evolved_uuid
        response_event.event_type = "response_to_whatsapp_message"
        response_event.source = "agent"
        response_event.target = "whatsapp"
        response_event.prompt = response_message
        response_event.extra_params = extra_params
        response_event.extra_params["_already_persisted"] = True

        orchestrator_api_manager.call(
            "forward_oe_to_kafka",
            orchestration_event=response_event.model_dump(),
            topic="orchestrator",
            access_token=response_event.access_token,
            organization_id=response_event.organization.organization_id,
        )
