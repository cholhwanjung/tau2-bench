"""The agents of the plan-cache arms, with the model, the resolver and the embedder replaced by scripts."""

import json
import subprocess
import sys

import pytest

import tau2.agent.llm_agent as llm_agent
from experiments.tau_knowledge import plan_agents
from experiments.tau_knowledge.models import resolve
from experiments.tau_knowledge.plan_agents import (
    PlanCacheAgent, RawReplayAgent, Resolver, create_plan_cache_agent, create_raw_replay_agent, replay_resolver, store,
)
from experiments.tau_knowledge.plan_cache import build, render, render_record
from experiments.tau_knowledge.tests.test_models import call
from experiments.tau_knowledge.tests.test_plan_cache import ONTOLOGY, ORDER, RUNS, mutates
from tau2.agent.llm_agent import LLMAgent
from tau2.data_model.message import AssistantMessage, ToolCall, ToolMessage, UserMessage
from tau2.registry import registry

PLANS, REPLAY = build(RUNS, ONTOLOGY, mutates)  # fragments for doc_a#1 (order a card) and doc_d#1 (pay a card)
GREETING = AssistantMessage(role="assistant", content="Hi! How can I help you today?")


class Model:
    """Stands in for the agent's model: keeps every request and answers with the next scripted reply."""

    def __init__(self, monkeypatch, *replies):
        self.requests, self.replies = [], list(replies)
        monkeypatch.setattr(llm_agent, "generate", self)

    def __call__(self, model, messages, tools=None, call_name=None, **args):
        self.requests.append([(type(m).__name__, m.content) for m in messages])
        return self.replies.pop(0)


class FixedResolver:
    """Answers each call with the next scripted list of procedures."""

    def __init__(self, *answers):
        self.answers, self.transcripts = list(answers), []

    def __call__(self, transcript):
        self.transcripts.append(list(transcript))
        usage = {"prompt_tokens": 4000, "completion_tokens": 8, "prompt_tokens_details": {"cached_tokens": 3900}}
        return self.answers.pop(0), AssistantMessage(role="assistant", content="[]", cost=0.001, generation_time_seconds=0.5, raw_data={"usage": usage})


def says(text):
    return AssistantMessage(role="assistant", content=text, raw_data={"id": "msg"})


def customer(text):
    return UserMessage(role="user", content=text)


def plan_agent(*answers):
    resolver = FixedResolver(*answers)
    agent = PlanCacheAgent(tools=[], domain_policy="policy", llm="model", plans=PLANS, resolver=resolver)
    return agent, resolver, agent.get_init_state([GREETING])


def test_a_hit_is_appended_to_the_utterance_in_the_agents_history_only(monkeypatch):
    model = Model(monkeypatch, says("Let me check."))
    agent, resolver, state = plan_agent(["doc_d#1"])
    said = customer("I want to pay my card")
    reply, state = agent.generate_next_message(said, state)
    assert model.requests[0][-1] == ("UserMessage", "I want to pay my card\n\n" + render(PLANS, ["doc_d#1"], common=True))
    assert said.content == "I want to pay my card"  # the message the orchestrator and the customer keep is unchanged
    assert resolver.transcripts == [["agent: Hi! How can I help you today?", "customer: I want to pay my card"]]
    assert reply.raw_data == {"id": "msg", "plan_cache": {
        "resolved": ["doc_d#1"], "hit": "all", "shown": ["doc_d#1"],
        "cost": 0.001, "seconds": 0.5, "prompt_tokens": 4000, "completion_tokens": 8, "cached_tokens": 3900,
    }}


def test_a_fragment_is_shown_once_and_the_common_steps_only_with_the_first(monkeypatch):
    model = Model(monkeypatch, says("one"), says("two"), says("three"))
    agent, resolver, state = plan_agent(["doc_d#1"], ["doc_d#1", "doc_a#1", "doc_b#1"], ["doc_d#1", "doc_a#1"])
    _, state = agent.generate_next_message(customer("I want to pay my card"), state)
    second, state = agent.generate_next_message(customer("and I lost it"), state)
    third, state = agent.generate_next_message(customer("thanks"), state)
    assert model.requests[1][-1] == ("UserMessage", "and I lost it\n\n" + render(PLANS, ["doc_a#1"], common=False))
    assert model.requests[2][-1] == ("UserMessage", "thanks")
    assert (second.raw_data["plan_cache"]["hit"], second.raw_data["plan_cache"]["shown"]) == ("some", ["doc_a#1"])
    assert (third.raw_data["plan_cache"]["hit"], third.raw_data["plan_cache"]["shown"]) == ("all", [])
    # The resolver sees what was said, without the appended blocks.
    assert resolver.transcripts[2] == [
        "agent: Hi! How can I help you today?", "customer: I want to pay my card", "agent: one",
        "customer: and I lost it", "agent: two", "customer: thanks",
    ]


def test_a_miss_leaves_the_request_as_the_plain_agent_sends_it(monkeypatch):
    model = Model(monkeypatch, says("a"), says("b"))
    agent, _, state = plan_agent(["doc_b#1"])
    reply, _ = agent.generate_next_message(customer("I want to dispute a charge"), state)
    plain = LLMAgent(tools=[], domain_policy="policy", llm="model")
    plain.generate_next_message(customer("I want to dispute a charge"), plain.get_init_state([GREETING]))
    assert model.requests[0] == model.requests[1]
    assert (reply.raw_data["plan_cache"]["hit"], reply.raw_data["plan_cache"]["shown"]) == ("none", [])


def test_history_only_grows_and_the_resolver_runs_on_customer_utterances_only(monkeypatch):
    look_up = AssistantMessage(role="assistant", tool_calls=[ToolCall(id="c1", name="get_current_time", arguments={})])
    model = Model(monkeypatch, look_up, says("It is noon."), says("Done."))
    agent, resolver, state = plan_agent(["doc_d#1"], ["doc_d#1", "doc_a#1"])
    _, state = agent.generate_next_message(customer("I want to pay my card"), state)
    after_tool, state = agent.generate_next_message(ToolMessage(id="c1", role="tool", content="12:00", requestor="assistant"), state)
    _, state = agent.generate_next_message(customer("and I lost it"), state)
    assert len(resolver.transcripts) == 2 and "plan_cache" not in after_tool.raw_data
    assert resolver.transcripts[1] == [
        "agent: Hi! How can I help you today?", "customer: I want to pay my card", "agent: It is noon.", "customer: and I lost it",
    ]  # no tool call, no tool result
    for earlier, later in zip(model.requests, model.requests[1:]):
        assert later[:len(earlier)] == earlier  # every request starts with the previous one: the cached prefix holds


def test_the_resolver_is_called_at_the_first_four_customer_utterances_only(monkeypatch):
    model = Model(monkeypatch, *[says(f"reply {n}") for n in range(1, 7)])
    agent, resolver, state = plan_agent([], [], ["doc_d#1"], [], ["doc_a#1"])
    replies = []
    for n in range(1, 7):
        reply, state = agent.generate_next_message(customer(f"utterance {n}"), state)
        replies.append(reply)
    assert len(resolver.transcripts) == 4 and resolver.answers == [["doc_a#1"]]  # the fifth answer is never asked for
    assert ["plan_cache" in reply.raw_data for reply in replies] == [True, True, True, True, False, False]
    assert state.shown == ["doc_d#1"]
    # From the fifth utterance on nothing is looked up and nothing is appended.
    assert model.requests[4][-1] == ("UserMessage", "utterance 5") and model.requests[5][-1] == ("UserMessage", "utterance 6")


def test_the_block_reaches_the_api_in_the_last_user_turn_which_is_marked_for_caching(monkeypatch):
    bodies = []

    def through_litellm(model, messages, tools=None, call_name=None, **args):
        body, reply = call(model, args, messages=messages)
        bodies.append(body)
        return reply

    monkeypatch.setattr(llm_agent, "generate", through_litellm)
    model, args = resolve("haiku55", "low")
    agent = PlanCacheAgent(tools=[], domain_policy="policy", llm=model, llm_args=args, plans=PLANS, resolver=FixedResolver(["doc_d#1"]))
    agent.generate_next_message(customer("I want to pay my card"), agent.get_init_state([GREETING]))
    body = bodies[0]
    last = body["messages"][-1]
    assert last["role"] == "user" and "<plan_cache>" in last["content"][-1]["text"] and last["content"][-1]["cache_control"] == {"type": "ephemeral"}
    assert "<plan_cache>" not in json.dumps(body["system"])


def test_raw_replay_appends_the_most_similar_passing_conversation_once(monkeypatch):
    model = Model(monkeypatch, says("one"), says("two"))
    replay = {"runs": [{**record, "embedding": vector} for record, vector in zip(REPLAY["runs"], ([1, 0], [0.9, 0.1], [0, 1], [-1, 0]))]}
    asked = []
    agent = RawReplayAgent(tools=[], domain_policy="policy", llm="model", replay=replay, embed=lambda texts: asked.append(texts) or [[0.1, 0.9]])
    state = agent.get_init_state([GREETING])
    first, state = agent.generate_next_message(customer("My card is gone"), state)
    second, state = agent.generate_next_message(customer("thanks"), state)
    assert asked == [["My card is gone"]]
    assert model.requests[0][-1] == ("UserMessage", "My card is gone\n\n" + render_record(replay["runs"][2]))
    assert '"card_id": "card_5"' in model.requests[0][-1][1]  # that customer's values are shown
    assert first.raw_data["plan_cache"]["replayed"] == "task_002/0" and first.raw_data["plan_cache"]["cost"] == 0.0
    assert model.requests[1][-1] == ("UserMessage", "thanks") and "plan_cache" not in second.raw_data


class Unread:
    """A task that fails the test if anything is read from it."""

    def __getattribute__(self, name):
        raise AssertionError(f"the factory read task.{name}")


def test_factories_load_the_store_from_the_environment_and_do_not_read_the_task(tmp_path, monkeypatch):
    (tmp_path / "plans.json").write_text(json.dumps(PLANS))
    (tmp_path / "replay.json").write_text(json.dumps(REPLAY))
    monkeypatch.setenv(plan_agents.ENV, str(tmp_path))
    store.cache_clear()
    given = dict(tools=[], domain_policy="policy", llm="model", llm_args={"max_tokens": 5}, task=Unread(), audio_native_config=None, audio_taps_dir=None)
    agent = create_plan_cache_agent(**given)
    assert isinstance(agent, PlanCacheAgent) and set(agent.plans["fragments"]) == {"doc_a#1", "doc_d#1"} and agent.llm_args == {"max_tokens": 5}
    with pytest.raises(ValueError, match="no embeddings"):
        create_raw_replay_agent(**given)
    store.cache_clear()
    (tmp_path / "replay.json").write_text(json.dumps({"runs": [{**record, "embedding": [1.0, 0.0]} for record in REPLAY["runs"]]}))
    assert isinstance(create_raw_replay_agent(**given), RawReplayAgent)
    store.cache_clear()


def test_the_registry_builds_both_agents_and_survives_any_import_order(tmp_path, monkeypatch):
    (tmp_path / "plans.json").write_text(json.dumps(PLANS))
    (tmp_path / "replay.json").write_text(json.dumps({"runs": [{**record, "embedding": [1.0, 0.0]} for record in REPLAY["runs"]]}))
    monkeypatch.setenv(plan_agents.ENV, str(tmp_path))
    store.cache_clear()
    given = dict(tools=[], domain_policy="policy", llm="model", llm_args=None, task=Unread(), audio_native_config=None, audio_taps_dir=None)
    assert isinstance(registry.get_agent_factory("plan_cache_agent")(**given), PlanCacheAgent)
    assert isinstance(registry.get_agent_factory("raw_replay_agent")(**given), RawReplayAgent)
    store.cache_clear()
    # A registry that imported the agents directly came up empty when an experiment module was imported first.
    script = "import experiments.tau_knowledge.{}; from tau2.registry import registry as r; assert r.get_agent_factory('plan_cache_agent') and 'banking_knowledge' in r.get_domains()"
    for first in ("plan_agents", "plan_cache", "plan_cache_analysis", "ontology_retrieval"):
        subprocess.run([sys.executable, "-c", script.format(first)], check=True, capture_output=True)


def test_the_resolver_lists_every_procedure_and_reads_ids_from_the_reply(monkeypatch):
    seen = {}

    def model(model, messages, call_name=None, **args):
        seen.update(messages=messages, call_name=call_name)
        return AssistantMessage(role="assistant", content='These apply: ["P004", "P001", "P999", "P004"]')

    monkeypatch.setattr(plan_agents, "generate", model)
    resolved, _ = Resolver(PLANS)(["agent: Hi!", "customer: I lost my card"])
    assert resolved == ["doc_c#2", "doc_a#1"]  # in the order given, once each, unknown ids dropped
    system, conversation = seen["messages"]
    assert "\nP001 | Order a replacement card | Customer wants to order a replacement card\n" in system.content
    assert system.content.count("\nP00") == 6 and ORDER not in system.content  # no tool name is shown
    assert conversation.content == "<conversation>\nagent: Hi!\ncustomer: I lost my card\n</conversation>"
    assert seen["call_name"] == "plan_resolver"


def test_only_the_array_at_the_end_of_the_reply_is_the_resolvers_answer():
    resolver = Resolver(PLANS)
    # An explanation also names the procedures it rules out.
    assert resolver.parse('P002 and P003 do not apply, the customer is not disputing anything.\n\n["P001"]') == ["doc_a#1"]
    assert resolver.parse("P001 may come later, but nothing is asked yet.\n\n[]") == []
    assert resolver.parse('First ["P002"], on reflection:\n["P005", "P001"]') == ["doc_d#1", "doc_a#1"]
    # No array, for example a reply cut at the token limit: nothing is resolved, which the agent treats as a miss.
    assert resolver.parse('The request maps to P001 and P005, so the answer is ["P001", "P0') == []
    assert resolver.parse("I cannot map this request.") == [] and resolver.parse(None) == []


def test_the_resolver_request_has_thinking_off_and_caches_the_procedure_list_only(monkeypatch):
    bodies = []

    def through_litellm(model, messages, call_name=None, **args):
        body, reply = call(model, args, messages=messages)
        bodies.append(body)
        return reply

    monkeypatch.setattr(plan_agents, "generate", through_litellm)
    resolved, _ = Resolver(PLANS)(["customer: hello"])
    body = bodies[0]
    assert resolved == [] and body["model"] == "claude-haiku-5-5"
    assert body["thinking"] == {"type": "disabled"} and body["max_tokens"] == 300 and "output_config" not in body
    assert body["system"][-1]["cache_control"] == {"type": "ephemeral"} and "<procedures>" in body["system"][-1]["text"]
    assert "cache_control" not in json.dumps(body["messages"])


def test_the_resolver_is_replayed_at_every_customer_utterance_of_a_saved_conversation():
    saved = {"task_id": "task_001", "trial": 3, "messages": [
        {"role": "assistant", "content": "Hi!"},
        {"role": "user", "content": "I want to pay my card"},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "c1", "name": "get_current_time", "arguments": {}}]},
        {"role": "tool", "id": "c1", "content": "12:00"},
        {"role": "assistant", "content": "Which card?"},
        {"role": "user", "content": None, "tool_calls": [{"id": "c2", "name": "submit_referral", "arguments": {}}]},
        {"role": "user", "content": "The gold one"},
        {"role": "assistant", "content": "Done."},
        {"role": "user", "content": "Thanks, that is all.\n\n###STOP###"},  # ends the conversation: the agent never receives it
    ]}
    resolver = FixedResolver([], ["doc_d#1"])
    row = replay_resolver(saved, resolver)
    assert resolver.transcripts == [
        ["agent: Hi!", "customer: I want to pay my card"],
        ["agent: Hi!", "customer: I want to pay my card", "agent: Which card?", "customer: The gold one"],
    ]
    assert (row["task"], row["trial"], row["resolved"]) == ("task_001", 3, [[], ["doc_d#1"]])
    assert row["calls"] == [{"cost": 0.001, "seconds": 0.5, "prompt_tokens": 4000, "completion_tokens": 8, "cached_tokens": 3900, "text": "[]"}] * 2


def test_the_replay_stops_where_the_agent_stops_calling_the_resolver():
    turns = [m for n in range(1, 7) for m in ({"role": "user", "content": f"utterance {n}"}, {"role": "assistant", "content": "ok"})]
    resolver = FixedResolver([], [], ["doc_d#1"], [], ["doc_a#1"])
    row = replay_resolver({"task_id": "task_001", "messages": turns}, resolver)
    assert row["resolved"] == [[], [], ["doc_d#1"], []] and len(row["calls"]) == 4
    assert resolver.transcripts[-1][-1] == "customer: utterance 4" and resolver.answers == [["doc_a#1"]]
