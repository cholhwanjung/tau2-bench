"""Model presets: the arguments each preset produces, and the request litellm
builds from them.

The request checks call tau2's generate() against a mocked HTTP transport, so
they need no key and no network. They pin the vendor differences models.py
exists for: if a litellm upgrade changes the translation, it fails here rather
than as HTTP 400s in a paid run.
"""

import json

import httpx
import openai
import pytest
from litellm.llms.custom_httpx.http_handler import HTTPHandler

from experiments.tau_knowledge import models
from experiments.tau_knowledge.models import CACHE_POINTS, PRESETS, resolve
from tau2.data_model.message import AssistantMessage, SystemMessage, ToolCall, ToolMessage, UserMessage
from tau2.environment.tool import as_tool
from tau2.utils.llm_utils import generate

# The agent's view in tau2: its own greeting comes before the first user turn.
MESSAGES = [
    SystemMessage(role="system", content="policy"),
    AssistantMessage(role="assistant", content="Hi! How can I help you today?"),
    UserMessage(role="user", content="I lost my card"),
]


def call(model: str, args: dict, messages=MESSAGES, tools=None, usage=None):
    """The JSON body litellm sends when tau2's generate() gets these args, and the reply it builds."""
    sent = []

    def anthropic_api(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "model": sent[-1]["model"],
                "content": [{"type": "text", "text": "ok"}],
                "stop_reason": "end_turn",
                "stop_sequence": None,
                "usage": usage or {"input_tokens": 10, "output_tokens": 1},
            },
        )

    def openai_api(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-1",
                "object": "chat.completion",
                "created": 0,
                "model": sent[-1]["model"],
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "ok"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 1, "total_tokens": 11},
            },
        )

    if model.startswith("anthropic/"):
        client = HTTPHandler()
        client.client = httpx.Client(transport=httpx.MockTransport(anthropic_api))
    else:
        client = openai.OpenAI(
            api_key="test",
            http_client=httpx.Client(transport=httpx.MockTransport(openai_api)),
        )
    reply = generate(
        model=model, messages=messages, tools=tools, client=client, api_key="test", num_retries=0, **args
    )
    assert reply.content == "ok"
    return sent[-1], reply


def sent_body(model: str, args: dict) -> dict:
    return call(model, args)[0]


def test_presets_resolve_to_vendor_arguments():
    assert resolve("haiku55") == (
        "anthropic/claude-haiku-5-5",
        {"thinking": {"type": "disabled"}, "max_tokens": 8192, "cache_control_injection_points": CACHE_POINTS},
    )
    assert resolve("haiku55", "low")[1] == {
        "thinking": {"type": "adaptive"},
        "output_config": {"effort": "low"},
        "max_tokens": 16000,
        "cache_control_injection_points": CACHE_POINTS,
    }
    assert resolve("mini") == ("gpt-5.4-mini", {})
    assert resolve("mini", "low") == ("gpt-5.4-mini", {"reasoning_effort": "low"})
    # Sonnet 5.5 cannot run without thinking, so its lowest effort is "low".
    assert resolve("sonnet55")[1]["output_config"] == {"effort": "low"}
    # A model id works in place of the preset name.
    assert resolve("gpt-5.4") == resolve("gpt54")


@pytest.mark.parametrize(
    "name, effort", [("nope", None), ("sonnet55", "none"), ("haiku55", "max")]
)
def test_unknown_preset_or_effort_is_rejected(name, effort):
    with pytest.raises(ValueError):
        resolve(name, effort)


def test_cli_prints_model_id_then_json_args(monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["models", "haiku55", "medium"])
    models.main()
    model, args = capsys.readouterr().out.splitlines()
    assert (model, json.loads(args)) == resolve("haiku55", "medium")


@pytest.mark.parametrize("name", ["haiku55", "sonnet55"])
def test_claude_request_sets_thinking_and_effort_without_temperature(name):
    for effort in PRESETS[name][2]:
        model, args = resolve(name, effort)
        body = sent_body(model, args)
        assert "temperature" not in body
        assert "budget_tokens" not in body["thinking"]
        assert body["max_tokens"] == args["max_tokens"]
        if effort == "none":
            assert body["thinking"] == {"type": "disabled"}
            assert "output_config" not in body
        else:
            assert body["thinking"] == {"type": "adaptive"}
            assert body["output_config"] == {"effort": effort}


def KB_search(query: str) -> str:
    """Search the knowledge base.

    Args:
        query: what to look for
    """
    return ""


@pytest.mark.parametrize("effort", ["none", "low"])
def test_claude_request_marks_the_system_prompt_and_the_last_message_for_caching(effort):
    # Mid-conversation, as the agent sees it: the request ends with a tool result.
    messages = MESSAGES + [
        AssistantMessage(role="assistant", tool_calls=[ToolCall(id="t1", name="KB_search", arguments={"query": "lost card"})]),
        ToolMessage(id="t1", role="tool", content="1. Lost or stolen cards"),
    ]
    usage = {"input_tokens": 100, "output_tokens": 5, "cache_creation_input_tokens": 3000, "cache_read_input_tokens": 9000}
    body, reply = call(*resolve("haiku55", effort), messages=messages, tools=[as_tool(KB_search)], usage=usage)
    marked = {"type": "ephemeral"}
    assert body["system"][-1]["cache_control"] == marked
    last = body["messages"][-1]["content"][-1]
    assert last["type"] == "tool_result" and last["cache_control"] == marked
    assert sum("cache_control" in json.dumps(m) for m in body["messages"]) == 1  # only the last message
    assert "cache_control_injection_points" not in body
    # The reply keeps what the cache did, and the cost uses the cache prices: per token, a read is a
    # tenth of fresh input and a write is a quarter more.
    recorded = reply.raw_data["usage"]
    assert (recorded["cache_read_input_tokens"], recorded["cache_creation_input_tokens"]) == (9000, 3000)
    assert reply.usage["prompt_tokens"] == 12100
    assert reply.cost == pytest.approx((100 + 9000 * 0.1 + 3000 * 1.25) * 0.10e-6 + 5 * 0.50e-6)


@pytest.mark.parametrize("name", ["mini", "gpt54", "gpt52"])
def test_gpt5_request_sets_reasoning_effort_only_when_asked(name):
    for effort in PRESETS[name][2]:
        body = sent_body(*resolve(name, effort))
        assert "temperature" not in body
        assert body.get("reasoning_effort") == (None if effort == "none" else effort)
