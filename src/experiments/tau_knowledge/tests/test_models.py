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
from experiments.tau_knowledge.models import PRESETS, resolve
from tau2.data_model.message import AssistantMessage, SystemMessage, UserMessage
from tau2.utils.llm_utils import generate

# The agent's view in tau2: its own greeting comes before the first user turn.
MESSAGES = [
    SystemMessage(role="system", content="policy"),
    AssistantMessage(role="assistant", content="Hi! How can I help you today?"),
    UserMessage(role="user", content="I lost my card"),
]


def sent_body(model: str, args: dict) -> dict:
    """The JSON body litellm sends when tau2's generate() gets these args."""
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
                "usage": {"input_tokens": 10, "output_tokens": 1},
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
        model=model, messages=MESSAGES, client=client, api_key="test", num_retries=0, **args
    )
    assert reply.content == "ok"
    return sent[-1]


def test_presets_resolve_to_vendor_arguments():
    assert resolve("haiku55") == (
        "anthropic/claude-haiku-5-5",
        {"thinking": {"type": "disabled"}, "max_tokens": 8192},
    )
    assert resolve("haiku55", "low")[1] == {
        "thinking": {"type": "adaptive"},
        "output_config": {"effort": "low"},
        "max_tokens": 16000,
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


@pytest.mark.parametrize("name", ["mini", "gpt54", "gpt52"])
def test_gpt5_request_sets_reasoning_effort_only_when_asked(name):
    for effort in PRESETS[name][2]:
        body = sent_body(*resolve(name, effort))
        assert "temperature" not in body
        assert body.get("reasoning_effort") == (None if effort == "none" else effort)
