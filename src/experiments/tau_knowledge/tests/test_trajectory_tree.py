"""The trajectory tree: where live calls are on a path, the children of a node and their order, the histories tried."""
import json
from collections import Counter

from experiments.tau_knowledge import record_graph as rg
from experiments.tau_knowledge import trajectory_tree as tt


def call(tool: str, **arguments) -> dict:
    return {"name": "give_discoverable_user_tool", "arguments": {"discoverable_tool_name": tool, "arguments": arguments}}


def made(*calls: dict) -> Counter:
    return tt.live(Counter(rg.call_key(c["name"], c["arguments"]) for c in calls))


def path(source: str, grade, *turns, customer="u1", verified_at=0) -> dict:
    return {"source": source, "customer": customer, "snapshot": "s", "verified_at": verified_at, "grade": grade,
            "turns": [{"customer": said, "customer_calls": [], "calls": list(calls), "reply": reply, "end": reply is None} for said, calls, reply in turns]}


PAY, CLOSE, KEEP = call("pay", amount=125.0), call("close", card="c1"), call("retain", card="c1")
PAID = path("a", True, ("I'm Ada, pay 125", [PAY], "Paid."), ("close my card too", [CLOSE], "Closed."), ("bye", [], None))
KEPT = path("b", True, ("I'm Ada, pay 125", [PAY], "Paid."), ("ok I will keep the card", [KEEP], "Kept."), ("bye", [], None))
WRONG = path("c", False, ("I'm Ada, pay 125", [PAY], "Paid."), ("close my card too", [KEEP], "Kept."), ("bye", [], None))
LATER = path("d", None, ("I'm Ada, pay 125", [PAY], "Paid."), ("close my card too", [CLOSE], "Closed."), ("bye", [], None))


def test_position_counts_the_actions_the_live_calls_have_made():
    assert tt.position(PAID, Counter()) == 0
    assert tt.position(PAID, made(PAY)) == 1
    assert tt.position(PAID, made(PAY, CLOSE)) == 2
    assert tt.position(PAID, made(CLOSE)) is None  # another way
    assert tt.position(PAID, made(PAY, KEEP)) is None
    both = path("e", True, ("pay and close", [PAY, CLOSE], "Done."))
    assert tt.position(both, made(CLOSE)) == 0  # the action is made in part: it is still the next one


def test_children_are_the_next_actions_with_their_counts_and_the_best_comes_first():
    kids = tt.children([WRONG, PAID, KEPT, LATER], made(PAY))
    assert [(k["n"], k["graded"], k["passed"]) for k in kids] == [(2, 1, 1), (2, 2, 1)]  # close: Q 1 of 1 graded; retain: Q 1 of 2
    assert [one["source"] for one, _ in kids[0]["paths"]] == ["a", "d"] and [one["source"] for one, _ in kids[1]["paths"]] == ["c", "b"]
    assert [k["action"] for k in tt.children([PAID], made(PAY, CLOSE))] == [tt.END]
    assert tt.children([PAID], made(KEEP)) == []  # off the tree


def test_only_passed_paths_are_histories_and_the_most_alike_come_first_then_the_better_child():
    kids = tt.children([WRONG, PAID, KEPT, LATER], made(PAY))
    found = tt.histories(kids, ["I'm Ada, pay 125", "ok I will keep the card"])
    assert [(one["source"], number) for one, number, _ in found] == [("a", 1), ("b", 1)]  # both are candidates; the child with the higher Q first
    assert [one["source"] for one, _, _ in tt.histories(kids, ["x"], ruled_out={("a", 1)})] == ["b"]
    assert tt.histories(tt.children([WRONG, LATER], made(PAY)), ["close my card"]) == []  # nothing passed: nothing is repeated


def test_candidates_are_ranked_on_as_many_customer_turns_as_the_live_customer_has_sent(monkeypatch):
    long = path("l", True, ("Hello, a question about wire fees", [PAY], "Paid."), ("and " + "many other words " * 30, [CLOSE], "Closed."))
    short = path("s", True, ("Hello there", [PAY], "Paid."), ("bye", [CLOSE], "Closed."))
    monkeypatch.setattr(tt, "CANDIDATES", 1)
    found = tt.histories(tt.children([short, long], made(PAY)), ["Hello, I have a question about wire fees"])
    assert [one["source"] for one, _, _ in found] == ["l"]  # the long conversation's later words do not count against its first message


def test_turns_to_repeat_and_the_advice():
    assert (tt.begun(PAID, 0), tt.target(PAID, 0)) == (-1, 0) and (tt.begun(PAID, 1), tt.target(PAID, 1)) == (0, 1)
    assert (tt.begun(PAID, 2), tt.target(PAID, 2)) == (1, 2)  # END: the turns after the last action
    late = path("f", True, ("hi", [], "who are you?"), ("Ada", [], "what do you need?"), ("pay 125", [PAY], "Paid."), verified_at=1)
    assert (tt.begun(late, 0), tt.target(late, 0)) == (0, 2)
    kids = tt.children([WRONG, PAID], made(PAY))
    text = tt.advice(PAID, tt.begun(PAID, 1), kids)
    assert "the agent called: give_discoverable_user_tool" in text and '"close"' in text and "the agent answered: Closed." in text
    assert "added by the support system, not by the customer" in text and "\ncustomer: " not in text  # not to be read as the customer's own words
    assert "Do not make them" in text and "retain" in text and "customer: I'm Ada, pay 125" not in text


def test_storing_keeps_every_conversation_and_grading_comes_later():
    tree = {"paths": [LATER]}
    assert tt.children(tree["paths"], made(PAY))[0]["passed"] == 0
    tree = {"paths": [{**LATER, "grade": True}]}
    assert tt.children(tree["paths"], made(PAY))[0]["passed"] == 1


def test_the_state_leaves_out_the_agents_own_words_and_the_calls_that_change_nothing():
    key = lambda c: rg.call_key(c["name"], c["arguments"])
    hand = lambda summary: {"name": "transfer_to_human_agents", "arguments": {"reason": "other", "summary": summary}}
    unlock = {"name": "unlock_discoverable_agent_tool", "arguments": {"agent_tool_name": "open_bank_account_4821"}}
    look = {"name": "call_discoverable_agent_tool", "arguments": {"agent_tool_name": "get_all_user_accounts_by_user_id_3847", "arguments": '{"user_id": "u1"}'}}
    close = lambda reason: {"name": "call_discoverable_agent_tool", "arguments": {"agent_tool_name": "close_bank_account_7392", "arguments": json.dumps({"account_id": "a1", "reason": reason})}}
    assert tt.shape(key(hand("the customer wants a person"))) == tt.shape(key(hand("customer asked for a human agent")))
    assert tt.shape(key(close("moving away"))) == tt.shape(key(close("customer is moving"))) and tt.shape(key(close("x"))) is not None
    assert tt.shape(key(unlock)) is None and tt.shape(key(look)) is None
    one = path("t", True, ("close my account", [unlock, look, close("moving away")], "Closed."), ("a person please", [hand("wants a person")], "Transferring."))
    assert [turn for turn, _ in tt.groups(one)] == [0, 1]
    state = Counter([key(unlock), key(look), key({"name": "unlock_discoverable_agent_tool", "arguments": {"agent_tool_name": "other_tool_1"}})])
    assert tt.position(one, tt.live(state)) == 0  # a tool the model opened on the way is not off the tree
    assert tt.waiting(one, 0, state) == [close("moving away")]  # what it opened and looked up is not made again
    assert tt.waiting(one, 1, Counter([key(unlock), key(look), key(close("customer is moving")), key(hand("other words"))])) == []
    assert tt.position(one, tt.live(Counter([key(close("customer is moving"))]))) == 1
