"""Records and the graph: what a saved conversation becomes, what is still to repeat, and the feedback. No model call."""
from collections import Counter

from experiments.tau_knowledge import record_graph as rg

VERIFY = {"name": "Ada", "user_id": "u1", "time_verified": "now"}
PAY = {"agent_tool_name": "pay_card_1", "arguments": '{"amount": 125.0, "user_id": "u1"}'}


def conversation(reward: float = 1.0, note: dict | None = None, trial: int = 0) -> dict:
    messages = [
        {"role": "assistant", "content": "Hi! How can I help?"},
        {"role": "user", "content": "I'm Ada. Please pay $125 on my card."},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "a", "name": "log_verification", "arguments": VERIFY}]},
        {"role": "tool", "id": "a", "content": "Verification logged."},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "b", "name": "get_current_time", "arguments": {}}, {"id": "c", "name": "unlock_discoverable_agent_tool", "arguments": {"agent_tool_name": "pay_card_1"}}]},
        {"role": "tool", "id": "b", "content": "noon"},
        {"role": "tool", "id": "c", "content": "Unlocked."},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "d", "name": "call_discoverable_agent_tool", "arguments": {"agent_tool_name": "pay_card_1", "arguments": "{}"}}]},
        {"role": "tool", "id": "d", "content": "Error: amount is missing"},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "e", "name": "call_discoverable_agent_tool", "arguments": PAY}]},
        {"role": "tool", "id": "e", "content": "Paid."},
        {"role": "assistant", "content": "Paid $125. Anything else?", "raw_data": {"record_graph": note} if note else None},
        {"role": "user", "content": "One moment.", "tool_calls": [{"id": "u", "name": "submit_referral", "arguments": {"user_id": "u1"}}]},
        {"role": "tool", "id": "u", "content": "Referral submitted."},
        {"role": "user", "content": "No, thanks. ###STOP###"},
    ]
    return {"task_id": "task_x", "trial": trial, "messages": messages, "reward_info": {"reward": reward}}


TASK = {"id": "task_x", "evaluation_criteria": {"reward_basis": ["ACTION"], "actions": []}}


def test_a_conversation_becomes_turns_of_what_was_said_and_the_calls_that_did_something():
    one = rg.record(conversation(note={"snapshot": "s1"}), label="r1:")
    assert (one["source"], one["customer"], one["snapshot"], one["verified_at"]) == ("r1:task_x/0", "u1", "s1", 0)
    first, last = one["turns"]
    assert [call["name"] for call in first["calls"]] == ["unlock_discoverable_agent_tool", "call_discoverable_agent_tool"]  # not the look-up, the failed call or the verification
    assert first["reply"] == "Paid $125. Anything else?"
    assert last["customer"] == "One moment.\nNo, thanks. ###STOP###" and last["end"] and last["reply"] is None  # the customer's call splits no turn
    assert [call["name"] for call in last["customer_calls"]] == ["submit_referral"]


def test_a_call_the_conversation_made_is_not_made_again():
    one = rg.record(conversation())
    assert [call["name"] for call in rg.waiting(one, 0, Counter())] == ["unlock_discoverable_agent_tool", "call_discoverable_agent_tool"]
    done = Counter([rg.call_key("call_discoverable_agent_tool", {"agent_tool_name": "pay_card_1", "arguments": '{"user_id": "u1", "amount": 125}'})])  # 125 is 125.0
    assert [call["name"] for call in rg.waiting(one, 0, done)] == ["unlock_discoverable_agent_tool"]


def test_the_values_of_a_turns_calls_that_the_customer_said():
    assert rg.said_values(rg.record(conversation()), 0) == [125]  # "$125"; the user id was not said


def test_records_under_a_key_come_the_most_alike_first():
    ada, other = rg.record(conversation(), label="a:"), rg.record(conversation(), label="b:")
    other["turns"][0]["customer"] = "I'm Ada. Close my savings account."
    graph = {"records": [other, ada, {**ada, "customer": "u2", "source": "c:"}]}
    assert [one["source"] for one in rg.candidates(graph, "u1", None, "pay $125 on my card please")] == ["a:task_x/0", "b:task_x/0"]


def test_the_last_verdict_word_counts_and_none_is_different():
    assert rg.verdict("The customer has not confirmed.\nNOT_YET") == "NOT_YET"
    assert rg.verdict("SAME") == "SAME" and rg.verdict("not yet") == "DIFFERENT" and rg.verdict(None) == "DIFFERENT"


def test_feedback_adds_a_pass_and_takes_out_a_record_that_failed_when_repeated():
    results = {"tasks": [TASK], "simulations": [conversation(note={"snapshot": "s1"})]}
    graph, did = rg.feedback({"records": []}, results, label="r1:")
    assert [one["source"] for one in graph["records"]] == ["r1:task_x/0"] and did["records added"] == 1
    again = {"tasks": [TASK], "simulations": [conversation(note={"snapshot": "s1", "record": "r1:task_x/0", "completed": True})]}
    assert rg.feedback(graph, again, label="r2:")[0] == graph  # a pass that repeated a record adds nothing
    partly = {"tasks": [TASK], "simulations": [conversation(note={"snapshot": "s1", "record": "r1:task_x/0", "completed": False})]}
    assert len(rg.feedback(graph, partly, label="r2:")[0]["records"]) == 2  # left on the way and passed: another path
    failed = {"tasks": [TASK], "simulations": [conversation(reward=0.0, note={"snapshot": "s1", "record": "r1:task_x/0", "completed": True})]}
    assert rg.feedback(graph, failed, label="r2:")[0] == {"records": []}
