"""The tree agent with a scripted model and a scripted aligner: which stored path is repeated, when, and what the model is told.

No model call: tau2's generate is replaced by a script. Skipped without the plan cache.
"""
import json
from pathlib import Path

import pytest

from experiments.tau_knowledge import plan_agents
from experiments.tau_knowledge import record_agents as ra
from experiments.tau_knowledge import record_graph as rg
from experiments.tau_knowledge import tree_agents as ta
from tau2.agent import llm_agent
from tau2.data_model.message import AssistantMessage, MultiToolMessage, ToolCall, ToolMessage, UserMessage

PLANS = Path("experiment-notes/plan-cache/corrected/plans.json")
VERIFY = {"name": "Ada", "user_id": "u1", "time_verified": "now"}
SNAPSHOT = ["user Ada", "one card", "no transactions", "no referrals"]
TIME = "The current time is 2025-11-14 03:40:00 EST."
IDS = iter(range(10**6))


def tool(name: str, **arguments) -> dict:
    return {"name": "give_discoverable_user_tool", "arguments": {"discoverable_tool_name": name, "arguments": json.dumps(arguments)}}


def path(source: str, grade, *turns) -> dict:
    return {"source": source, "customer": "u1", "snapshot": rg.digest(SNAPSHOT), "verified_at": 0, "grade": grade,
            "turns": [{"customer": said, "customer_calls": [], "calls": list(calls), "reply": reply, "end": reply is None} for said, calls, reply in turns]}


OFFER, CLOSE, KEEP = tool("t_offer", card="c1"), tool("t_close", card="c1"), tool("t_keep", card="c1")
CLOSED = path("r1:task_x/0", True, ("I'm Ada. I want to close my card.", [OFFER], "We can waive the fee if you stay. Keep it?"), ("No, close it.", [CLOSE], "Closed."), ("Bye ###STOP###", [], None))
STAYED = path("r2:task_x/0", True, ("I'm Ada. I want to close my card.", [OFFER], "We can waive the fee if you stay. Keep it?"), ("Fine, I'll keep it.", [KEEP], "Kept."), ("Bye ###STOP###", [], None))
ASKED = path("r1:task_z/0", True, ("I'm Ada. I have a question about my card.", [], "Which card?"), ("The gold one. Close it.", [CLOSE], "Closed."), ("Bye ###STOP###", [], None))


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

    def build(paths: list[dict], script: list, verdicts: list[str], **kwargs):
        asked = []

        def generate(**_):
            return script.pop(0)

        def align(one, point, lines):
            asked.append((one["source"], point))
            return verdicts.pop(0), AssistantMessage(role="assistant", content="", cost=0.01)

        monkeypatch.setattr(llm_agent, "generate", generate)
        monkeypatch.setattr(ra, "generate", generate)
        return ta.TreeAgent(tools=[], domain_policy="policy", llm="scripted", llm_args={}, plans=plans, tree={"paths": paths}, align=align, **kwargs), script, asked

    return build


def start(made, state, message: str):
    """The model verifies the customer and the agent takes the snapshot: the reply to the snapshot's answer."""
    reply, state = made.generate_next_message(UserMessage(role="user", content=message), state)
    asked_at = reply.timestamp
    reply, state = made.generate_next_message(answer(reply, TIME), state)
    assert reply.tool_calls[0].name == "log_verification" and reply.timestamp > asked_at  # the held message goes out with the time of sending
    reply, state = made.generate_next_message(answer(reply, "Verification logged."), state)
    return made.generate_next_message(answer(reply, *SNAPSHOT), state)


def test_a_customer_who_leaves_the_history_is_taken_to_the_other_branch(agent):
    made, script, asked = agent([CLOSED, STAYED], [calling("log_verification", VERIFY)], ["SAME", "DIFFERENT", "SAME"])
    state = made.get_init_state()
    reply, state = start(made, state, "Ada here. Close my card please.")
    assert reply.tool_calls[0].arguments == OFFER["arguments"] and reply.cost == 0.01  # the align call's cost rides on the next message
    reply, state = made.generate_next_message(answer(reply, "Offer made."), state)
    assert reply.content == "We can waive the fee if you stay. Keep it?"
    reply, state = made.generate_next_message(UserMessage(role="user", content="Oh, then I'll keep it."), state)
    assert reply.tool_calls[0].arguments == KEEP["arguments"]  # the first history said DIFFERENT; the other branch was asked and repeated
    reply, state = made.generate_next_message(answer(reply, "Kept."), state)
    note = reply.raw_data["record_graph"]
    assert reply.content == "Kept." and (note["record"], note["completed"], note["tree"]) == ("r2:task_x/0", True, True)
    assert asked == [("r1:task_x/0", 0), ("r1:task_x/0", 1), ("r2:task_x/0", 1)] and not script


def test_an_action_is_repeated_at_once_when_the_customer_gave_all_it_needs(agent):
    made, script, asked = agent([ASKED], [calling("log_verification", VERIFY)], ["SAME"])
    state = made.get_init_state()
    reply, state = start(made, state, "Ada here. Close my gold card.")
    assert reply.tool_calls[0].arguments == CLOSE["arguments"] and asked == [("r1:task_z/0", 1)]  # asked at the action's turn, not at the question before it
    reply, state = made.generate_next_message(answer(reply, "Closed."), state)
    assert reply.content == "Closed."


def test_the_next_turn_is_repeated_when_the_action_has_to_wait_and_the_model_is_told_once_when_nothing_is(agent):
    script = [calling("log_verification", VERIFY), AssistantMessage(role="assistant", content="Gold or silver?"), AssistantMessage(role="assistant", content="Sure?")]
    made, script, asked = agent([ASKED], script, ["NOT_YET", "SAME", "NOT_YET", "NOT_YET"])
    state = made.get_init_state()
    reply, state = start(made, state, "Ada here. A question about my card.")
    assert reply.content == "Which card?" and asked == [("r1:task_z/0", 1), ("r1:task_z/0", 0)]
    reply, state = made.generate_next_message(UserMessage(role="user", content="Hm, one of them."), state)
    assert reply.content == "Gold or silver?" and asked[2:] == [("r1:task_z/0", 1)]  # its next turn is the action itself: one question
    seen = [m.content for m in state.messages if isinstance(m, UserMessage)][-1]
    assert "<handled_before>" in seen and '"t_close"' in seen and "the agent answered: Closed." in seen
    assert state.transcript[-2] == "customer: Hm, one of them."  # what the model was told is not in the transcript
    reply, state = made.generate_next_message(UserMessage(role="user", content="Not sure."), state)
    assert reply.content == "Sure?" and "<handled_before>" not in [m.content for m in state.messages if isinstance(m, UserMessage)][-1]
    assert reply.raw_data["record_graph"]["advised"] == 1


def test_paths_that_did_not_pass_are_not_repeated_and_a_failed_call_rules_the_history_out(agent):
    failed, waiting = {**CLOSED, "grade": False}, {**STAYED, "grade": None}
    made, script, asked = agent([failed, waiting], [calling("log_verification", VERIFY), AssistantMessage(role="assistant", content="How can I help?")], [])
    state = made.get_init_state()
    reply, state = start(made, state, "Ada here. Close my card please.")
    assert reply.content == "How can I help?" and not asked

    script = [calling("log_verification", VERIFY), AssistantMessage(role="assistant", content="I could not do that."), AssistantMessage(role="assistant", content="Sorry.")]
    made, script, asked = agent([CLOSED], script, ["SAME"])
    state = made.get_init_state()
    reply, state = start(made, state, "Ada here. Close my card please.")
    reply, state = made.generate_next_message(answer(reply, "Error: no such tool"), state)
    assert reply.content == "I could not do that." and reply.raw_data["record_graph"]["record"] is None
    reply, state = made.generate_next_message(UserMessage(role="user", content="Please try."), state)
    assert reply.content == "Sorry." and len(asked) == 1  # ruled out at this node: not asked again


def test_calls_off_every_stored_path_end_the_reading_of_the_tree(agent):
    script = [calling("log_verification", VERIFY), calling(KEEP["name"], KEEP["arguments"]), AssistantMessage(role="assistant", content="Kept."), AssistantMessage(role="assistant", content="Bye.")]
    made, script, asked = agent([CLOSED], script, ["NOT_YET"], advise=False)
    state = made.get_init_state()
    reply, state = start(made, state, "Ada here.")
    reply, state = made.generate_next_message(answer(reply, "Kept."), state)
    assert reply.content == "Kept."
    reply, state = made.generate_next_message(UserMessage(role="user", content="Thanks."), state)
    assert reply.content == "Bye." and reply.raw_data["record_graph"]["left"] and len(asked) == 1  # not asked once the calls are off the tree


def test_the_action_is_not_asked_about_while_a_value_it_needs_has_not_been_said(agent):
    pay = tool("t_pay", amount=125.0, card="c1")
    paid = path("r1:task_p/0", True, ("I'm Ada. I want to pay my card.", [], "How much?"), ("$125 please", [pay], "Paid."), ("Bye ###STOP###", [], None))
    made, script, asked = agent([paid], [calling("log_verification", VERIFY)], ["SAME", "SAME"])
    state = made.get_init_state()
    reply, state = start(made, state, "Ada here. I want to pay my card.")
    assert reply.content == "How much?" and asked == [("r1:task_p/0", 0)]  # $125 has not been said: only the next turn was asked about
    reply, state = made.generate_next_message(UserMessage(role="user", content="$125, thanks"), state)
    assert reply.tool_calls[0].arguments == pay["arguments"] and asked[1:] == [("r1:task_p/0", 1)]


def test_the_align_question_shows_the_step_and_nothing_after_it():
    text = ta.align_request(CLOSED, 1, ["customer: I'm Ada. Close my card.", "agent: Keep it?", "customer: No."])
    recorded, step = text.split("<next_step>")[0], text.split("<next_step>")[1].split("</next_step>")[0]
    assert recorded.rstrip().endswith("customer: No, close it.\n</recorded>") and "Keep it?" in recorded and "Bye" not in text
    assert '"t_close"' in step and "reply: Closed." in step and "t_offer" not in step  # the step alone, not the calls before it
    assert text.rstrip().endswith("</live>") and "customer: No." in text.split("<live>")[1]


def test_calls_are_repeated_and_the_model_writes_the_reply_for_a_customer_the_recorded_reply_does_not_fit(agent):
    script = [calling("log_verification", VERIFY), AssistantMessage(role="assistant", content="It is closed now; nothing more to do on your side.")]
    made, script, asked = agent([CLOSED], script, ["SAME", ta.ACTION])
    state = made.get_init_state()
    reply, state = start(made, state, "Ada here. Close my card please.")
    reply, state = made.generate_next_message(answer(reply, "Offer made."), state)
    reply, state = made.generate_next_message(UserMessage(role="user", content="No thanks. How do I close it myself?"), state)
    assert reply.tool_calls[0].arguments == CLOSE["arguments"] and reply.tool_calls[0].id.startswith("record_")  # the call is the history's, made by code
    reply, state = made.generate_next_message(answer(reply, "Closed."), state)
    assert reply.content == "It is closed now; nothing more to do on your side." and not script  # the reply is the model's
    seen = [m.content for m in state.messages if isinstance(m, UserMessage)][-1]
    assert seen.startswith("No thanks. How do I close it myself?") and "<handled_before>" in seen and "Closed." in seen and "not by the customer" in seen
    assert state.transcript[-2:] == ["customer: No thanks. How do I close it myself?", "agent: It is closed now; nothing more to do on your side."]
    assert reply.raw_data["record_graph"]["verdicts"][-1] == ["r1:task_x/0", 1, ta.ACTION] and not made.anew


def test_the_verdict_is_the_last_word_and_a_reply_only_turn_has_no_action_verdict(agent):
    assert ta.verdict("The calls fit. The reply does not.\nACTION") == ta.ACTION and ta.verdict("an action is needed\nNOT YET") == "NOT_YET" and ta.verdict("") == "DIFFERENT"
    script = [calling("log_verification", VERIFY), AssistantMessage(role="assistant", content="Which one do you mean?")]
    made, script, asked = agent([ASKED], script, ["NOT_YET", ta.ACTION])
    reply, state = start(made, made.get_init_state(), "Ada here. Something about my card.")
    assert reply.content == "Which one do you mean?" and asked == [("r1:task_z/0", 1), ("r1:task_z/0", 0)]  # ACTION at a turn without calls: the model answers


def test_a_verification_gets_the_time_of_the_tool_and_the_model_sees_its_call_once(agent):
    looked = calling("get_current_time", {})
    made, script, asked = agent([], [looked, calling("log_verification", {**VERIFY, "time_verified": "2025-11-14 03:40:00 EST"}), calling("log_verification", dict(VERIFY))], [])
    state = made.get_init_state()
    reply, state = made.generate_next_message(UserMessage(role="user", content="Ada here."), state)
    reply, state = made.generate_next_message(answer(reply, TIME), state)  # the model asked the time itself: no call by code
    assert reply.tool_calls[0].name == "log_verification" and reply.raw_data["record_graph"]["stamped"] == 0
    reply, state = made.generate_next_message(answer(reply, "Verification logged."), state)
    assert [call.name for call in reply.tool_calls] == list(rg.SNAPSHOT) and all(call.arguments == {"user_id": "u1"} for call in reply.tool_calls)
    reply, state = made.generate_next_message(answer(reply, *SNAPSHOT), state)  # an empty tree: the model goes on, here with a made-up time
    assert reply.tool_calls[0].arguments["time_verified"] == "2025-11-14 03:40:00 EST" and reply.raw_data["record_graph"]["stamped"] == 1
    assert reply.raw_data["record_graph"]["snapshot"] == rg.digest(SNAPSHOT) and not asked

    made, script, asked = agent([], [calling("log_verification", dict(VERIFY), cost=0.5)], [])
    state = made.get_init_state()
    reply, state = made.generate_next_message(UserMessage(role="user", content="Ada here."), state)
    assert reply.tool_calls[0].id.startswith("record_") and reply.cost == 0.0
    reply, state = made.generate_next_message(answer(reply, TIME), state)
    assert reply.cost == 0.5 and [m.tool_calls[0].name for m in state.messages if isinstance(m, AssistantMessage)] == ["get_current_time", "log_verification"]
