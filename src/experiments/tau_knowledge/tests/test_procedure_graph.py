"""Procedure graphs (procedure_graph.py): what an expression may do, when a file is well formed, what the engine calls."""

import copy
import json

import pytest

from experiments.tau_knowledge import procedure_graph as pg
from experiments.tau_knowledge.procedure_graph import Call

USER = "Found 1 record(s) in 'users':\n\n1. Record ID: u1\n   name: Ada Park\n   user_id: u1\n   address: 1 Main St: Apt 2\n"
ACCOUNTS = (
    "User accounts retrieved successfully.\n\nBank Accounts:\nFound 3 record(s) in 'accounts':\n\n"
    "1. Record ID: a1\n   account_id: a1\n   status: OPEN\n\n2. Record ID: a2\n   account_id: a2\n   status: OPEN\n\n"
    "3. Record ID: a3\n   account_id: a3\n   status: CLOSED\n\n\n"
    "Credit Card Accounts:\nFound 1 record(s) in 'credit_card_accounts':\n\n1. Record ID: c1\n   account_id: c1\n   current_balance: $1,702.24\n"
)
FEES = {"a1": "Found 2 record(s) in 'fees':\n\n1. Record ID: f1\n   amount: $10.00\n\n2. Record ID: f2\n   amount: $4.00\n", "a2": "No records found in 'fees'."}
DISCOVERABLE = {"get_accounts_1111", "get_fees_2222", "apply_credit_3333", "confirm_refund_4444"}
GRAPHS = {
    "entries": {
        "verify": {
            "name": "Look the customer up",
            "slots": {"customer_name": "the customer's full name"},
            "nodes": [
                {"id": "user_info", "tool": "get_user_information_by_name", "args": {"customer_name": "customer_name"}},
                {"id": "user", "set": "records(user_info)[0]"},
            ],
        },
        "refund_fees": {
            "name": "Refund the fees of the open bank accounts",
            "needs": ["verify"],
            "slots": {"wants_refund": "whether the customer asked for the refund"},
            "nodes": [
                {"id": "accounts", "tool": "get_accounts_1111", "args": {"user_id": "user['user_id']"}},
                {"id": "open_accounts", "set": "[a for a in records(accounts) if a['table'] == 'accounts' and a['status'] == 'OPEN']"},
                {"id": "fees", "tool": "get_fees_2222", "foreach": "open_accounts", "args": {"account_id": "item['account_id']"}},
                {"id": "owed", "set": "[(a['account_id'], sum(num(f['amount']) for f in records(out))) for a, out in zip(open_accounts, fees)]"},
                {
                    "id": "refund", "tool": "apply_credit_3333", "when": "wants_refund", "foreach": "[o for o in owed if o[1] > 0]",
                    "args": {"account_id": "item[0]", "amount": "item[1]", "credit_type": "'fee_refund'", "waived": True, "note": None},
                },
                {"id": "confirm", "tool": "confirm_refund_4444", "actor": "customer", "when": "wants_refund and len(refund) > 0", "args": {"count": "len(refund)"}},
            ],
        },
    },
    "examples": {"task_x": [{"entry": "verify", "slots": {"customer_name": "Ada Park"}}, {"entry": "refund_fees", "slots": {"wants_refund": True}}]},
}


def answer(call: Call) -> str:
    """The tools of the tests: each answers as a banking tool would."""
    tool = call.arguments.get("agent_tool_name") or call.arguments.get("discoverable_tool_name") or call.name
    if call.name in ("unlock_discoverable_agent_tool", "give_discoverable_user_tool"):
        return f"Tool unlocked: {tool}"
    args = json.loads(call.arguments["arguments"]) if "arguments" in call.arguments else call.arguments
    if tool == "get_user_information_by_name":
        return USER if args["customer_name"] == "Ada Park" else "No records found in 'users'."
    if tool == "get_accounts_1111":
        return ACCOUNTS
    if tool == "get_fees_2222":
        return FEES[args["account_id"]]
    return "Done."


def made(graphs: dict, activations: list[tuple[str, dict]], answer=answer) -> list[Call]:
    conversation = pg.Conversation(graphs, DISCOVERABLE)
    return [call for entry_id, slots in activations for call in pg.drive(conversation.run(entry_id, slots), answer)]


def wrapped(actor: str, tool: str, **args) -> Call:
    name, key = pg.WRAPPERS[actor]
    return Call(actor, name, {key: tool, "arguments": json.dumps(args)})


def changed(entry_id: str, node_id: str | None = None, **fields) -> dict:
    """GRAPHS with fields of one entry, or of one of its nodes, replaced (a value of None removes the field)."""
    graphs = copy.deepcopy(GRAPHS)
    entry = graphs["entries"][entry_id]
    target = entry if node_id is None else next(node for node in entry["nodes"] if node["id"] == node_id)
    for key, value in fields.items():
        if value is None:
            target.pop(key, None)
        else:
            target[key] = value
    return graphs


# --- helpers and expressions ---------------------------------------------------------------------

def test_records_are_read_from_every_table_a_tool_output_lists():
    found = pg.records(ACCOUNTS)
    assert [(r["table"], r["Record ID"]) for r in found] == [("accounts", "a1"), ("accounts", "a2"), ("accounts", "a3"), ("credit_card_accounts", "c1")]
    assert found[0] == {"table": "accounts", "Record ID": "a1", "account_id": "a1", "status": "OPEN"}
    assert found[3]["current_balance"] == "$1,702.24"  # a field stays the text the agent would be shown
    assert pg.records(USER)[0]["address"] == "1 Main St: Apt 2"  # a colon inside a value belongs to the value


def test_an_output_without_records_gives_an_empty_list():
    assert pg.records("No records found in 'fees'.") == []
    assert pg.records("Credit applied successfully!\n  - Transaction ID: txn_1") == []


def test_a_blank_line_ends_a_record():
    text = "Found 1 record(s) in 't':\n\n1. Record ID: r1\n   a: 1\n\nNote:\n   b: 2\n"
    assert pg.records(text) == [{"table": "t", "Record ID": "r1", "a": "1"}]


def test_outputs_that_list_without_records_are_read_as_json_or_by_pattern():
    cards = '[\n  {\n    "card_id": "dbc_1",\n    "status": "ACTIVE",\n    "pin_locked": true,\n    "alert_source": null\n  }\n]'
    assert pg.parsed(cards) == [{"card_id": "dbc_1", "status": "ACTIVE", "pin_locked": True, "alert_source": None}]
    assert pg.parsed("Debit Card Closed Successfully") is None and pg.records(cards) == []
    payments = "Consecutive on-time payments: 2\n\n  - Payment Date: 2025-10-15\n    Amount: $295.00\n    Status: ON_TIME\n\n  - Payment Date: 2025-09-15\n    Amount: $310.00\n    Status: LATE\n"
    assert pg.search_all(r"Status: (\w+)", payments) == ["ON_TIME", "LATE"]
    assert pg.search_all(r"Payment Date: (\S+)\n\s+Amount: (\S+)", payments) == [("2025-10-15", "$295.00"), ("2025-09-15", "$310.00")]
    assert pg.search_all(r"Dispute ID", payments) == []
    assert pg.evaluate("[c['card_id'] for c in parsed(cards) if c['pin_locked']]", {"cards": cards}) == ["dbc_1"]


def test_search_num_and_days_read_values_out_of_text():
    assert pg.search(r"is (.+)\.$", "The current time is 2025-11-14 03:40:00 EST.") == "2025-11-14 03:40:00 EST"
    assert pg.search(r"Order ID: \S+", "Order ID: ccord_1\nReason: Lost") == "Order ID: ccord_1"
    assert pg.search(r"Dispute ID: (\S+)", "nothing here") is None
    assert [pg.num(t) for t in ("$1,702.24", "126 points", "-2.0", "-$5.00", "none")] == [1702.24, 126.0, -2.0, -5.0, None]
    assert pg.days("10/16/2025", "The current time is 2025-11-14 03:40:00 EST.") == 29
    assert pg.days("2025-11-14", "11/04/2025") == -10


def test_only_gives_the_single_element_and_refuses_to_pick():
    assert pg.only([{"id": "a1"}]) == {"id": "a1"}
    for items in ([], [1, 2]):
        with pytest.raises(ValueError, match=f"expected one, got {len(items)}"):
            pg.only(items)


def test_an_expression_reads_names_calls_helpers_and_builds_values():
    values = {"fees": [{"amount": "$10.00"}, {"amount": "$4.00"}], "name": "Ada Park", "limit": 5}
    assert pg.evaluate("sum(num(f['amount']) for f in fees if num(f['amount']) > limit)", values) == 10.0
    assert pg.evaluate("f\"{name.split(' ')[0].lower()}: {len(fees)} fees, {sum(num(f['amount']) for f in fees):.2f}\"", values) == "ada: 2 fees, 14.00"
    assert pg.evaluate("'none' if not fees else {f['amount'] for f in fees}", values) == {"$10.00", "$4.00"}
    assert pg.evaluate("sorted([num(f['amount']) for f in fees], reverse=True)[0]", values) == 10.0
    assert pg.evaluate("sum(v is not None and fees[0][k] == v for k, v in {'amount': '$10.00', 'date': None}.items())", values) == 1


def test_a_value_that_is_not_text_stands_for_itself():
    assert [pg.evaluate(value, {}) for value in (True, 14.0, None)] == [True, 14.0, None]
    assert pg.reads(True) == frozenset()


def test_the_names_an_expression_reads_leave_out_helpers_and_loop_variables():
    assert pg.reads("[a['id'] for a in records(accounts) if a['status'] == wanted]") == {"accounts", "wanted"}
    assert pg.reads("[x + y for x, y in zip(left, right)]") == {"left", "right"}


@pytest.mark.parametrize("expr", [
    "user.__class__",                       # an attribute
    "user.get.__self__",                    # an attribute of an allowed method
    "__import__('os')",                     # a call of something that is not a helper
    "(lambda: 1)()",                        # a function
    "open('x')",
    "user['a'](1)",                         # a call of a value
    "[x := 1]",                             # an assignment
    "2 ** 100",
    "user.format(1)",                       # a method outside the list
    "f'{user.__class__}'",                  # an attribute inside an f-string
    "1 +",                                  # not an expression at all
])
def test_an_expression_outside_the_allowed_syntax_is_refused(expr):
    with pytest.raises(ValueError):
        pg.compiled(expr)


# --- the graph -----------------------------------------------------------------------------------

def test_the_edges_of_an_entry_are_what_each_node_reads():
    assert pg.edges(GRAPHS["entries"]["verify"]) == [("customer_name", "user_info"), ("user_info", "user")]
    assert pg.edges(GRAPHS["entries"]["refund_fees"]) == [
        ("user", "accounts"), ("accounts", "open_accounts"), ("open_accounts", "fees"), ("fees", "owed"), ("open_accounts", "owed"),
        ("owed", "refund"), ("wants_refund", "refund"), ("refund", "confirm"), ("wants_refund", "confirm"),
    ]  # `item` is not an edge: it is the element of the node's own foreach


def test_a_well_formed_file_has_no_problems():
    assert pg.problems(GRAPHS) == []


@pytest.mark.parametrize("graphs, said", [
    (changed("verify", triggers=["x"]), "verify: unknown keys ['triggers']"),
    (changed("verify", nodes=[]), "verify: an entry has a list of nodes"),
    (changed("verify", nodes={"user": {"set": "1"}}), "verify: an entry has a list of nodes"),
    (changed("verify", "user", id=7), "verify: an entry has a list of nodes"),
    (changed("verify", slots=["customer_name"]), "verify: an entry has a list of nodes"),
    (changed("refund_fees", needs=["verify", "missing"]), "refund_fees: needs missing, which is not defined"),
    (changed("verify", needs=["refund_fees"]), "verify: needs itself"),
    (changed("verify", slots={"Customer": "x"}), "verify: 'Customer' cannot be the name of a slot or a node"),
    (changed("verify", "user", id="len"), "verify: 'len' cannot be the name of a slot or a node"),
    (changed("verify", "user", id="item"), "verify: 'item' cannot be the name of a slot or a node"),
    (changed("verify", "user", id="user_info"), "verify: user_info is defined more than once"),
    (changed("refund_fees", "accounts", id="user"), "refund_fees: user is defined more than once"),  # verify, which it needs, has it
    (changed("verify", "user", tool="get_x"), "verify: user: a node is a tool call"),
    (changed("verify", "user", set=None), "verify: user: a node is a tool call"),
    (changed("verify", "user", foreach="[1]"), "verify: user: a node is a tool call"),
    (changed("verify", "user_info", actor="bank"), "verify: user_info: the actor is agent or customer, not 'bank'"),
    (changed("verify", "user", set="user_info.__class__"), "verify: user.set: .__class__ is not allowed"),
    (changed("verify", "user", set="records(nothing)"), "verify: user.set reads ['nothing'], defined nowhere before it"),
    (changed("verify", "user_info", when="user"), "verify: user_info.when reads ['user'], defined nowhere before it"),  # a later node
    (changed("refund_fees", "accounts", args={"user_id": "item"}), "refund_fees: accounts.args.user_id reads ['item']"),  # no foreach
    (changed("refund_fees", "fees", foreach="[item]"), "refund_fees: fees.foreach reads ['item']"),
])
def test_what_is_wrong_with_a_file_is_said(graphs, said):
    assert any(problem.startswith(said) for problem in pg.problems(graphs)), pg.problems(graphs)


def test_an_example_must_run_defined_entries_with_exactly_their_slots():
    graphs = copy.deepcopy(GRAPHS)
    graphs["examples"] = {"task_x": [{"entry": "nowhere", "slots": {}}, {"entry": "verify", "slots": {"name": "Ada Park"}}]}
    assert pg.problems(graphs) == ["example task_x: runs nowhere, which is not defined", "example task_x: verify takes the slots ['customer_name']"]


def test_loading_a_file_with_problems_fails(tmp_path):
    good, bad = tmp_path / "good.json", tmp_path / "bad.json"
    good.write_text(json.dumps(GRAPHS))
    bad.write_text(json.dumps(changed("verify", nodes=[])))
    assert pg.load(good) == GRAPHS
    with pytest.raises(ValueError, match="verify: an entry has a list of nodes"):
        pg.load(bad)


# --- the engine ----------------------------------------------------------------------------------

RUN = [("verify", {"customer_name": "Ada Park"}), ("refund_fees", {"wants_refund": True})]


def test_the_engine_makes_the_calls_of_an_entry_in_order_with_the_values_it_read():
    assert made(GRAPHS, RUN) == [
        Call("agent", "get_user_information_by_name", {"customer_name": "Ada Park"}),
        Call("agent", "unlock_discoverable_agent_tool", {"agent_tool_name": "get_accounts_1111"}),
        wrapped("agent", "get_accounts_1111", user_id="u1"),
        Call("agent", "unlock_discoverable_agent_tool", {"agent_tool_name": "get_fees_2222"}),  # unlocked once, called per open account
        wrapped("agent", "get_fees_2222", account_id="a1"),
        wrapped("agent", "get_fees_2222", account_id="a2"),
        Call("agent", "unlock_discoverable_agent_tool", {"agent_tool_name": "apply_credit_3333"}),
        wrapped("agent", "apply_credit_3333", account_id="a1", amount=14.0, credit_type="fee_refund", waived=True),  # a2 owes nothing; note is None
        Call("agent", "give_discoverable_user_tool", {"discoverable_tool_name": "confirm_refund_4444"}),  # the agent gives, the customer runs
        wrapped("customer", "confirm_refund_4444", count=1),
    ]


def test_the_same_slots_and_outputs_give_the_same_calls():
    assert made(GRAPHS, RUN) == made(GRAPHS, RUN)


def test_a_node_whose_condition_is_false_is_skipped_and_reads_as_none():
    conversation = pg.Conversation(GRAPHS, DISCOVERABLE)
    calls = [call for entry_id, slots in (RUN[0], ("refund_fees", {"wants_refund": False})) for call in pg.drive(conversation.run(entry_id, slots), answer)]
    assert calls[-1] == wrapped("agent", "get_fees_2222", account_id="a2")  # neither the credit nor the confirmation is asked for
    assert conversation.values["refund"] is None and conversation.values["confirm"] is None
    assert conversation.ran == ["verify", "refund_fees"]


def test_a_tool_is_opened_once_in_a_conversation_even_across_entries():
    calls = made(GRAPHS, RUN + [("refund_fees", {"wants_refund": False})])
    assert [call.name for call in calls].count("unlock_discoverable_agent_tool") == 3
    assert [call.name for call in calls].count("call_discoverable_agent_tool") == 4 + 3


@pytest.mark.parametrize("graphs, activations, said", [
    (GRAPHS, [("refund_fees", {"wants_refund": True})], "refund_fees needs ['verify'] to have run"),
    (GRAPHS, [("verify", {})], "verify takes the slots ['customer_name'], not []"),
    (GRAPHS, [("nowhere", {})], "no entry nowhere"),
    (GRAPHS, [("verify", {"customer_name": "Nobody"})], "verify.user: 'records(user_info)[0]' raised IndexError"),
    (changed("refund_fees", "fees", foreach="accounts"), RUN, "refund_fees.fees: foreach gave str, not a list"),
])
def test_the_engine_stops_when_it_cannot_go_on(graphs, activations, said):
    with pytest.raises(pg.Stopped, match=said.replace("[", r"\[").replace("]", r"\]").replace("(", r"\(").replace(")", r"\)")):
        made(graphs, activations)


def test_a_tool_that_fails_stops_the_entry_and_its_call_is_not_counted():
    def failing(call: Call) -> str:
        frozen = call.name == "call_discoverable_agent_tool" and call.arguments["agent_tool_name"] == "apply_credit_3333"
        return "Error: account is frozen" if frozen else answer(call)

    conversation, calls = pg.Conversation(GRAPHS, DISCOVERABLE), []
    calls += pg.drive(conversation.run(*RUN[0]), failing)
    with pytest.raises(pg.Stopped, match="refund_fees.refund: call_discoverable_agent_tool answered 'Error: account is frozen'"):
        for call in pg.drive(conversation.run(*RUN[1]), failing):
            calls.append(call)
    assert calls[-1] == Call("agent", "unlock_discoverable_agent_tool", {"agent_tool_name": "apply_credit_3333"})
    assert conversation.ran == ["verify"]  # the entry that stopped did not finish
