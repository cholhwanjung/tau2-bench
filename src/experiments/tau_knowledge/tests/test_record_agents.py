"""The record agent with a scripted model and a scripted aligner: what goes to the environment, and when the model is called.

No model call: tau2's generate is replaced by a script. Skipped without the plan cache.
"""
import json
from pathlib import Path

import pytest

from experiments.tau_knowledge import plan_agents
from experiments.tau_knowledge import record_agents as ra
from experiments.tau_knowledge import record_graph as rg
from tau2.agent import llm_agent
from tau2.data_model.message import AssistantMessage, MultiToolMessage, ToolCall, ToolMessage, UserMessage

PLANS = Path("experiment-notes/plan-cache/corrected/plans.json")
VERIFY = {"name": "Ada", "user_id": "u1", "time_verified": "now"}
PAY = {"agent_tool_name": "pay_card_1", "arguments": '{"amount": 125.0, "user_id": "u1"}'}
SNAPSHOT = ["user Ada", "one card", "no transactions", "no referrals"]
RECORD = {"source": "r1:task_x/0", "customer": "u1", "snapshot": rg.digest(SNAPSHOT), "verified_at": 0, "turns": [
    {"customer": "I'm Ada. Please pay $125 on my card.", "customer_calls": [], "end": False, "reply": "Paid $125. Anything else?",
     "calls": [{"name": "unlock_discoverable_agent_tool", "arguments": {"agent_tool_name": "pay_card_1"}}, {"name": "call_discoverable_agent_tool", "arguments": PAY}]},
    {"customer": "Also close the card.", "customer_calls": [], "end": False, "reply": "Closed.", "calls": [{"name": "call_discoverable_agent_tool", "arguments": {"agent_tool_name": "close_card_2", "arguments": "{}"}}]},
    {"customer": "Thanks. ###STOP###", "customer_calls": [], "end": True, "reply": None, "calls": []}]}
TIME = "The current time is 2025-11-14 03:40:00 EST."
IDS = iter(range(10**6))


def calling(name: str, arguments: dict, cost: float = 0.0) -> AssistantMessage:
    return AssistantMessage(role="assistant", content=None, cost=cost, tool_calls=[ToolCall(id=f"m{next(IDS)}", name=name, arguments=arguments)])


def answer(reply: AssistantMessage, *contents: str):
    found = [ToolMessage(id=call.id, role="tool", content=content, requestor="assistant") for call, content in zip(reply.tool_calls, contents, strict=True)]
    return found[0] if len(found) == 1 else MultiToolMessage(role="tool", tool_messages=found)


@pytest.fixture
def agent(monkeypatch):
    if not PLANS.exists():
        pytest.skip("the plan cache is not on disk")
    plans = json.loads(PLANS.read_text())
    monkeypatch.setattr(plan_agents, "generate", lambda **_: AssistantMessage(role="assistant", content="[]"))  # the resolver names nothing

    def build(records: list[dict], script: list, verdicts: list[str]):
        asked = []

        def generate(**_):
            return script.pop(0)

        def align(one, point, lines):
            asked.append((one["source"], point, lines[-1]))
            return verdicts.pop(0), AssistantMessage(role="assistant", content="", cost=0.01)

        monkeypatch.setattr(llm_agent, "generate", generate)
        monkeypatch.setattr(ra, "generate", generate)
        return ra.RecordAgent(tools=[], domain_policy="policy", llm="scripted", llm_args={}, plans=plans, graph={"records": records}, align=align), script, asked

    return build


def verify(made, state, message: str):
    """The model verifies the customer and the agent takes the snapshot: the conversation up to the snapshot's answer."""
    reply, state = made.generate_next_message(UserMessage(role="user", content=message), state)
    assert [call.name for call in reply.tool_calls] == ["get_current_time"]  # nobody asked the time yet: the agent does, before the model's call goes out
    asked_at = reply.timestamp
    reply, state = made.generate_next_message(answer(reply, TIME), state)
    assert reply.timestamp > asked_at  # tau2 orders a conversation by the messages' times: the held message must not come before the time call
    assert (reply.tool_calls[0].name, reply.tool_calls[0].arguments["time_verified"]) == ("log_verification", "2025-11-14 03:40:00 EST")
    reply, state = made.generate_next_message(answer(reply, "Verification logged."), state)
    assert [call.name for call in reply.tool_calls] == list(rg.SNAPSHOT) and all(call.arguments == {"user_id": "u1"} for call in reply.tool_calls)
    return reply, state


def test_a_record_is_repeated_without_the_model_and_the_snapshot_is_not_shown_to_it(agent):
    made, script, asked = agent([RECORD], [calling("log_verification", VERIFY)], ["SAME", "SAME"])
    state = made.get_init_state()
    reply, state = verify(made, state, "Ada here. Pay 125 dollars on my card.")
    reply, state = made.generate_next_message(answer(reply, *SNAPSHOT), state)
    assert (reply.tool_calls[0].name, reply.cost) == ("unlock_discoverable_agent_tool", 0.01)  # the align call's cost rides on the next message
    reply, state = made.generate_next_message(answer(reply, "Unlocked."), state)
    assert (reply.tool_calls[0].name, reply.tool_calls[0].arguments) == ("call_discoverable_agent_tool", PAY)
    reply, state = made.generate_next_message(answer(reply, "Paid."), state)
    assert reply.content == "Paid $125. Anything else?" and not reply.raw_data["record_graph"]["completed"]
    reply, state = made.generate_next_message(UserMessage(role="user", content="Close the card too."), state)
    reply, state = made.generate_next_message(answer(reply, "Closed."), state)
    note = reply.raw_data["record_graph"]
    assert reply.content == "Closed." and (note["record"], note["point"], note["completed"], note["snapshot"]) == ("r1:task_x/0", 1, True, RECORD["snapshot"])
    assert asked == [("r1:task_x/0", 0, "customer: Ada here. Pay 125 dollars on my card."), ("r1:task_x/0", 1, "customer: Close the card too.")]
    assert not script and not any(call.name in rg.SNAPSHOT for m in state.messages if isinstance(m, AssistantMessage) for call in m.tool_calls or [])
    assert state.transcript[-2:] == ["customer: Close the card too.", "agent: Closed."]


def test_not_yet_lets_the_model_answer_and_a_call_it_made_is_not_repeated(agent):
    script = [calling("log_verification", VERIFY), AssistantMessage(role="assistant", content="How much?"),
              calling("unlock_discoverable_agent_tool", {"agent_tool_name": "pay_card_1"}), AssistantMessage(role="assistant", content="Shall I go ahead?")]
    made, script, asked = agent([RECORD], script, ["NOT_YET", "NOT_YET", "SAME"])
    state = made.get_init_state()
    reply, state = verify(made, state, "Ada here. I want to pay my card.")
    reply, state = made.generate_next_message(answer(reply, *SNAPSHOT), state)
    assert reply.content == "How much?" and reply.raw_data["record_graph"]["record"] is None
    reply, state = made.generate_next_message(UserMessage(role="user", content="Some of it."), state)
    reply, state = made.generate_next_message(answer(reply, "Unlocked."), state)
    assert reply.content == "Shall I go ahead?"
    reply, state = made.generate_next_message(UserMessage(role="user", content="$125, yes."), state)
    assert reply.tool_calls[0].arguments == PAY  # the tool is open already
    reply, state = made.generate_next_message(answer(reply, "Paid."), state)
    assert reply.content == "Paid $125. Anything else?" and not script


def test_different_or_a_failed_call_leaves_the_record_to_the_model(agent):
    made, script, asked = agent([RECORD], [calling("log_verification", VERIFY), AssistantMessage(role="assistant", content="Which account?")], ["DIFFERENT"])
    state = made.get_init_state()
    reply, state = verify(made, state, "Ada here. Close my savings account.")
    reply, state = made.generate_next_message(answer(reply, *SNAPSHOT), state)
    assert reply.content == "Which account?" and reply.raw_data["record_graph"]["left"]
    script.append(AssistantMessage(role="assistant", content="Done."))
    reply, state = made.generate_next_message(UserMessage(role="user", content="The first."), state)
    assert reply.content == "Done." and len(asked) == 1  # no record is tried any more

    made, script, asked = agent([RECORD], [calling("log_verification", VERIFY), AssistantMessage(role="assistant", content="I could not open the tool.")], ["SAME"])
    state = made.get_init_state()
    reply, state = verify(made, state, "Ada here. Pay 125 dollars on my card.")
    reply, state = made.generate_next_message(answer(reply, *SNAPSHOT), state)
    reply, state = made.generate_next_message(answer(reply, "Error: no such tool"), state)
    assert reply.content == "I could not open the tool." and reply.raw_data["record_graph"]["left"] and not reply.raw_data["record_graph"]["completed"]


def test_another_customer_or_another_snapshot_finds_no_record_and_an_empty_graph_asks_nothing(agent):
    for records, snapshot in (([RECORD], ["user Ada", "two cards", "no transactions", "no referrals"]), ([], SNAPSHOT)):
        made, script, asked = agent(records, [calling("log_verification", VERIFY), AssistantMessage(role="assistant", content="How can I help?")], [])
        state = made.get_init_state()
        reply, state = verify(made, state, "Ada here. Pay 125 dollars on my card.")
        reply, state = made.generate_next_message(answer(reply, *snapshot), state)
        assert reply.content == "How can I help?" and not asked and reply.raw_data["record_graph"]["snapshot"] == rg.digest(snapshot)


def test_a_record_without_a_verification_is_tried_from_the_first_message(agent):
    open_record = {"source": "r1:task_y/0", "customer": None, "snapshot": None, "verified_at": None, "turns": [
        {"customer": "What is the fee for a wire?", "customer_calls": [], "end": False, "reply": "$25.", "calls": []}, {"customer": "Thanks ###STOP###", "customer_calls": [], "end": True, "reply": None, "calls": []}]}
    made, script, asked = agent([open_record, RECORD], [AssistantMessage(role="assistant", content="Let me check.")], ["SAME"])
    state = made.get_init_state()
    reply, state = made.generate_next_message(UserMessage(role="user", content="How much is a wire?"), state)
    assert reply.content == "$25." and reply.raw_data["record_graph"]["completed"] and asked == [("r1:task_y/0", 0, "customer: How much is a wire?")]
    reply, state = made.generate_next_message(UserMessage(role="user", content="And a check?"), state)  # past the record's end
    assert reply.content == "Let me check." and reply.raw_data["record_graph"]["left"] and len(asked) == 1


def test_a_verification_gets_the_time_of_the_tool_and_the_model_sees_its_call_once(agent):
    looked = calling("get_current_time", {})
    made, script, asked = agent([], [looked, calling("log_verification", {**VERIFY, "time_verified": "2025-11-14 03:40:00 EST"}), calling("log_verification", dict(VERIFY))], [])
    state = made.get_init_state()
    reply, state = made.generate_next_message(UserMessage(role="user", content="Ada here."), state)
    reply, state = made.generate_next_message(answer(reply, TIME), state)  # the model asked the time itself: no call by code
    assert reply.tool_calls[0].name == "log_verification" and reply.raw_data["record_graph"]["stamped"] == 0
    reply, state = made.generate_next_message(answer(reply, "Verification logged."), state)
    reply, state = made.generate_next_message(answer(reply, *SNAPSHOT), state)  # an empty graph: the model goes on, here with a made-up time
    assert reply.tool_calls[0].arguments["time_verified"] == "2025-11-14 03:40:00 EST" and reply.raw_data["record_graph"]["stamped"] == 1

    made, script, asked = agent([], [calling("log_verification", dict(VERIFY), cost=0.5)], [])
    state = made.get_init_state()
    reply, state = made.generate_next_message(UserMessage(role="user", content="Ada here."), state)
    assert reply.tool_calls[0].id.startswith("record_") and reply.cost == 0.0
    reply, state = made.generate_next_message(answer(reply, TIME), state)
    assert reply.cost == 0.5 and [m.tool_calls[0].name for m in state.messages if isinstance(m, AssistantMessage)] == ["get_current_time", "log_verification"]
