"""Records: what a saved conversation becomes, how a call is counted, and the values a customer said. No model call."""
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


def test_a_conversation_becomes_turns_of_what_was_said_and_the_calls_that_did_something():
    one = rg.record(conversation(note={"snapshot": "s1"}), label="r1:")
    assert (one["source"], one["customer"], one["snapshot"], one["verified_at"]) == ("r1:task_x/0", "u1", "s1", 0)
    first, last = one["turns"]
    assert [call["name"] for call in first["calls"]] == ["unlock_discoverable_agent_tool", "call_discoverable_agent_tool"]  # not the look-up, the failed call or the verification
    assert first["reply"] == "Paid $125. Anything else?"
    assert last["customer"] == "One moment.\nNo, thanks. ###STOP###" and last["end"] and last["reply"] is None  # the customer's call splits no turn
    assert [call["name"] for call in last["customer_calls"]] == ["submit_referral"]


def test_a_call_is_counted_by_its_values_however_they_are_written():
    paid = rg.record(conversation())["turns"][0]["calls"][1]
    again = rg.call_key("call_discoverable_agent_tool", {"agent_tool_name": "pay_card_1", "arguments": '{"user_id": "u1", "amount": 125}'})  # 125 is 125.0
    assert rg.call_key(paid["name"], paid["arguments"]) == again != rg.call_key("call_discoverable_agent_tool", {"agent_tool_name": "pay_card_1", "arguments": "{}"})


def test_the_values_of_a_turns_calls_that_the_customer_said():
    assert rg.said_values(rg.record(conversation()), 0) == [125]  # "$125"; the user id was not said
