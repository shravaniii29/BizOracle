"""LLM settings and the Groq adapter (CP 3.4, agents/llm.py). Offline: no key, no network.

Tests marked with importorskip need langchain-core / langchain-groq (installed in the project .venv); they are
skipped where those packages are missing.
"""

import pytest

from agents import llm
from agents.llm import ChatReply, LLMConfigError, LLMSettings, LLMUnavailable, load_settings

GOOD = {"LLM_PROVIDER": "groq", "GROQ_API_KEY": "gsk_secret_value_123", "LLM_MODEL": "openai/gpt-oss-120b"}


def test_settings_from_the_environment_with_defaults():
    settings = load_settings(GOOD)
    assert (settings.provider, settings.model, settings.temperature, settings.timeout_seconds,
            settings.max_retries) == ("groq", "openai/gpt-oss-120b", 0.0, 60.0, 2)
    custom = load_settings({**GOOD, "LLM_TEMPERATURE": "0.2", "LLM_TIMEOUT_SECONDS": "30", "LLM_MAX_RETRIES": "1",
                            "LLM_PROVIDER": " GROQ "})
    assert (custom.provider, custom.temperature, custom.timeout_seconds, custom.max_retries) == ("groq", 0.2, 30.0, 1)
    assert load_settings({k: v for k, v in GOOD.items() if k != "LLM_PROVIDER"}).provider == "groq"


def test_the_api_key_never_appears_in_the_settings_text():
    settings = load_settings(GOOD)
    assert "gsk_secret_value_123" not in repr(settings) and "gsk_secret_value_123" not in str(settings)


@pytest.mark.parametrize("change, message", [
    ({"GROQ_API_KEY": ""}, "GROQ_API_KEY is not set"),
    ({"GROQ_API_KEY": "   "}, "GROQ_API_KEY is not set"),
    ({"LLM_MODEL": ""}, "LLM_MODEL is not set"),
    ({"LLM_PROVIDER": "openai"}, "not implemented"),
    ({"LLM_PROVIDER": "gemini"}, "not implemented"),
    ({"LLM_TEMPERATURE": "hot"}, "LLM_TEMPERATURE must be a number"),
    ({"LLM_TEMPERATURE": "3"}, "LLM_TEMPERATURE must be between"),
    ({"LLM_TIMEOUT_SECONDS": "0"}, "LLM_TIMEOUT_SECONDS must be between"),
    ({"LLM_MAX_RETRIES": "1.5"}, "LLM_MAX_RETRIES must be a number"),
    ({"LLM_MAX_RETRIES": "9"}, "LLM_MAX_RETRIES must be between"),
])
def test_invalid_settings_name_the_variable_and_never_the_key(change, message):
    with pytest.raises(LLMConfigError, match=message) as error:
        load_settings({**GOOD, **change})
    assert "gsk_secret_value_123" not in str(error.value)


def test_missing_variables_are_reported_when_nothing_is_set():
    with pytest.raises(LLMConfigError, match="GROQ_API_KEY"):
        load_settings({})


def test_unknown_provider_is_refused_by_the_factory():
    with pytest.raises(LLMConfigError):
        llm.make_chat_client(LLMSettings(provider="other", model="m", api_key="k"))


# ---------- with langchain-core / langchain-groq installed (the project .venv) ----------

def test_messages_convert_to_langchain_and_back():
    messages_module = pytest.importorskip("langchain_core.messages")
    converted = llm.to_langchain_messages([
        {"role": "system", "content": "rules"}, {"role": "user", "content": "question"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "name": "get_kpi", "args": {"kpi_id": "x"}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "{\"ok\": true}"}])
    assert [type(m).__name__ for m in converted] == ["SystemMessage", "HumanMessage", "AIMessage", "ToolMessage"]
    assert converted[2].tool_calls[0]["name"] == "get_kpi" and converted[3].tool_call_id == "c1"
    reply = llm.from_langchain_reply(messages_module.AIMessage(
        content="", tool_calls=[{"id": "c9", "name": "rank", "args": {"kpi_id": "net_sales"}, "type": "tool_call"}]))
    assert reply == ChatReply(content="", tool_calls=(llm.ToolCall("c9", "rank", {"kpi_id": "net_sales"}),),
                              usage={})
    with pytest.raises(ValueError):
        llm.to_langchain_messages([{"role": "robot", "content": "x"}])


def test_the_groq_client_is_built_and_binds_the_tools_without_network():
    pytest.importorskip("langchain_groq")
    from agents.tools import tool_schemas
    client = llm.make_chat_client(load_settings(GOOD))
    assert isinstance(client, llm.GroqChatClient)
    bound = client._model.bind_tools(tool_schemas())                  # builds the request; sends nothing
    assert bound is not None


def test_network_and_rate_limit_errors_become_llm_unavailable(monkeypatch):
    pytest.importorskip("langchain_groq")
    import groq
    import httpx
    client = llm.make_chat_client(load_settings(GOOD))
    slept = []
    client._sleep, client._rand = slept.append, (lambda: 1.0)           # P2-A retries: never really wait
    request = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")

    class Failing:
        def __init__(self, error):
            self.error = error

        def bind_tools(self, tools):
            return self

        def invoke(self, messages, **kwargs):
            raise self.error

    for error, kind in ((groq.APIConnectionError(request=request), "network"),
                        (groq.APITimeoutError(request=request), "timeout")):
        client._model = Failing(error)
        slept.clear()
        ledger = llm.AttemptLedger(10)
        with pytest.raises(LLMUnavailable) as caught:
            client.chat([{"role": "user", "content": "q"}], ledger=ledger)
        assert caught.value.details["kind"] == kind and ledger.used == 3      # 1 + LLM_MAX_RETRIES (2)
        assert slept == [1.0, 2.0]                                            # transient backoff, our loop
    client._model = Failing(KeyError("a bug"))
    ledger = llm.AttemptLedger(10)
    with pytest.raises(KeyError):                                       # bugs are not hidden
        client.chat([{"role": "user", "content": "q"}], ledger=ledger)
    assert ledger.used == 1 and ledger.log[-1]["outcome"] == "unexpected"
