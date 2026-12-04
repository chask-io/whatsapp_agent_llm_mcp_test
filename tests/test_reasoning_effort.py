"""Tests for the model capability policy used by the WhatsApp LLM call."""

from types import SimpleNamespace

from test_auth_rematch_system_prompt import function_logic


def _tool(name="WhatsappAlUsuarioFn"):
    return {"type": "function", "function": {"name": name, "parameters": {}}}


def _wrapper(model, *, tools=None, event_type="received_whatsapp_message"):
    client = SimpleNamespace()

    def chat(**kwargs):
        client.kwargs = kwargs
        return {"success": True, "content": "", "tool_calls": []}

    client.chat = chat
    tool_schemas = tools if tools is not None else [_tool()]
    wrapper = SimpleNamespace(
        orchestration_event=SimpleNamespace(event_type=event_type, extra_params={}),
        function_schemas=tool_schemas,
        model=model,
        llm_client=client,
    )
    wrapper._tools_for_current_event = lambda: tool_schemas
    return wrapper, client


def test_luna_with_tools_uses_none():
    assert function_logic._reasoning_effort_for_call("gpt-5.6-luna", True) == "none"


def test_luna_without_tools_uses_medium():
    assert function_logic._reasoning_effort_for_call("gpt-5.6-luna", False) == "medium"


def test_other_reasoning_model_uses_medium():
    assert function_logic._reasoning_effort_for_call("gpt-5.1-2025-11-13", True) == "none"


def test_provider_prefixed_luna_with_tools_uses_none():
    assert function_logic._reasoning_effort_for_call("openai/gpt-5.6-luna", True) == "none"


def test_gpt6_luna_with_tools_uses_none():
    assert function_logic._reasoning_effort_for_call("gpt-6-luna", True) == "none"


def test_legacy_model_omits_reasoning_effort():
    assert function_logic._reasoning_effort_for_call("gpt-4o", True) is None


def test_call_policy_preserves_tools_and_tool_choice():
    wrapper, client = _wrapper("gpt-5.6-luna")

    function_logic._WhatsAppAgentWrapper._call_llm(
        wrapper,
        [{"role": "system", "content": "x"}],
        tool_schemas=[_tool()],
    )

    assert client.kwargs["tools"] == [_tool()]
    assert client.kwargs["tool_choice"] == "required"
    assert client.kwargs["reasoning_effort"] == "none"


def test_call_policy_provider_prefixed_gpt5_mini_preserves_tool_kwargs():
    wrapper, client = _wrapper("openai/gpt-5-mini")

    function_logic._WhatsAppAgentWrapper._call_llm(
        wrapper,
        [{"role": "system", "content": "x"}],
        tool_schemas=[_tool()],
    )

    assert client.kwargs["temperature"] == 1.0
    assert client.kwargs["reasoning_effort"] == "minimal"
    assert client.kwargs["tools"] == [_tool()]
    assert client.kwargs["tool_choice"] == "required"


def test_call_policy_bare_gpt5_mini_preserves_tool_kwargs():
    wrapper, client = _wrapper("gpt-5-mini")

    function_logic._WhatsAppAgentWrapper._call_llm(
        wrapper,
        [{"role": "system", "content": "x"}],
        tool_schemas=[_tool()],
    )

    assert client.kwargs["temperature"] == 1.0
    assert client.kwargs["reasoning_effort"] == "minimal"
    assert client.kwargs["tools"] == [_tool()]
    assert client.kwargs["tool_choice"] == "required"


def test_call_policy_omits_reasoning_for_legacy_model():
    wrapper, client = _wrapper("gpt-4o")

    function_logic._WhatsAppAgentWrapper._call_llm(
        wrapper,
        [{"role": "system", "content": "x"}],
        tool_schemas=[_tool()],
    )

    assert "reasoning_effort" not in client.kwargs


def test_call_policy_gpt6_allowlists_reasoning_and_uses_temperature_one():
    wrapper, client = _wrapper("gpt-6-luna")

    function_logic._WhatsAppAgentWrapper._call_llm(
        wrapper,
        [{"role": "system", "content": "x"}],
        tool_schemas=[_tool()],
    )

    assert client.kwargs["temperature"] == 1.0
    assert client.kwargs["reasoning_effort"] == "none"
    assert client.kwargs["allowed_openai_params"] == ["reasoning_effort"]


def test_call_policy_gpt56_does_not_add_gpt6_allowlist():
    wrapper, client = _wrapper("gpt-5.6-luna")

    function_logic._WhatsAppAgentWrapper._call_llm(
        wrapper,
        [{"role": "system", "content": "x"}],
        tool_schemas=[_tool()],
    )

    assert client.kwargs["reasoning_effort"] == "none"
    assert "allowed_openai_params" not in client.kwargs
