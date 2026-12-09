"""Compiling fragments into entries (procedure_compile.py): what is sent, what an answer is checked for, and the
loop with a stand-in for the model. No test here calls a model. Those that take `material` read the plan cache and
its train runs, and are skipped on a machine that does not have them."""

import copy
import json
import re
from pathlib import Path

import pytest

from experiments.tau_knowledge import procedure_compile as comp
from experiments.tau_knowledge import procedure_replay as pr

PLANS = Path("experiment-notes/plan-cache/corrected-v2")
CARD, DISPUTE, REWARDS = "doc_credit_cards_credit_card_replacements_001#1", "doc_credit_cards_credit_cards_(general)_003#1", "doc_credit_cards_credit_cards_(general)_004#1"
ORDER = "order_replacement_credit_card_7291"
SIM = {"messages": [
    {"role": "assistant", "content": "Hi! How can I help you today?"},
    {"role": "user", "content": "I lost my Gold card. Send a new one to 5 Elm St, Reno, NV 89501."},
    {"role": "assistant", "content": None, "tool_calls": [
        {"id": "c1", "name": "get_credit_card_accounts_by_user", "arguments": {"user_id": "u_77aa"}},
        {"id": "c2", "name": "unlock_discoverable_agent_tool", "arguments": {"agent_tool_name": ORDER}},
    ]},
    {"role": "tool", "id": "c1", "content": "Found 1 record(s) in 'credit_card_accounts':\n\n1. Record ID: cc_u_77aa_gold\n   account_id: cc_u_77aa_gold\n   user_id: u_77aa\n   card_type: Gold Rewards Card\n"},
    {"role": "tool", "id": "c2", "content": f"Tool unlocked: {ORDER}"},
    {"role": "assistant", "content": None, "tool_calls": [{"id": "c3", "name": "give_discoverable_user_tool", "arguments": {"discoverable_tool_name": "confirm_1111", "arguments": '{"code": "A"}'}}]},
    {"role": "tool", "id": "c3", "content": "Tool given to user: confirm_1111"},
    {"role": "user", "content": None, "tool_calls": [{"id": "c4", "name": "call_discoverable_user_tool", "arguments": {"discoverable_tool_name": "confirm_1111", "arguments": '{"code": "A"}'}}]},
    {"role": "tool", "id": "c4", "content": '[\n  {"card_id": "dbc_77aa_x", "status": "ACTIVE"}\n]'},
]}
ENTRY = {
    "name": "Order a replacement credit card", "needs": ["verify"],
    "slots": {"card_type": "the card", "shipping_address": "where to send it", "reason": "why", "expedited": "whether to rush it"},
    "nodes": [
        {"id": "cards", "tool": "get_credit_card_accounts_by_user", "args": {"user_id": "user['user_id']"}},
        {"id": "card", "set": "only([c for c in records(cards) if c['card_type'] == card_type])"},
        {"id": "order", "tool": ORDER, "args": {"credit_card_account_id": "card['account_id']", "shipping_address": "shipping_address", "reason": "reason", "expedited_shipping": "expedited"}},
    ],
}


@pytest.fixture(scope="module")
def material():
    if not (PLANS / "plans.json").exists():
        pytest.skip("the plan cache is not on this machine")
    return comp.load(PLANS)


def answered(entry: dict, examples: dict) -> dict:
    return {"content": json.dumps({"entry": entry, "slots": examples}), "cost": 0.25, "finish": "stop"}


def test_a_conversation_is_written_with_each_call_under_the_tools_own_name_and_each_answer_in_full():
    assert comp.transcript(SIM).split("\n") == [
        "agent: Hi! How can I help you today?",
        "customer: I lost my Gold card. Send a new one to 5 Elm St, Reno, NV 89501.",
        'agent calls get_credit_card_accounts_by_user({"user_id": "u_77aa"})',
        f"agent unlocks {ORDER}",
        "answer to get_credit_card_accounts_by_user:",
        "Found 1 record(s) in 'credit_card_accounts':", "", "1. Record ID: cc_u_77aa_gold", "   account_id: cc_u_77aa_gold", "   user_id: u_77aa", "   card_type: Gold Rewards Card", "",
        f"answer to {ORDER}:", f"Tool unlocked: {ORDER}",
        'agent gives the customer confirm_1111({"code": "A"})',
        "answer to confirm_1111:", "Tool given to user: confirm_1111",
        'customer calls confirm_1111({"code": "A"})',
        "answer to confirm_1111:", "[", '  {"card_id": "dbc_77aa_x", "status": "ACTIVE"}', "]",
    ]


def test_the_first_request_asks_for_the_entry_and_a_later_one_carries_the_answer_and_what_was_found():
    assert comp.request(CARD) == f"Write the entry for procedure {CARD}."
    again = comp.request(CARD, '{"entry": 1}', ["task_036: the entry stopped: x", "an expression holds 'cc_1'"])
    assert again.startswith(comp.request(CARD)) and 'Your previous answer:\n{"entry": 1}' in again
    assert "- task_036: the entry stopped: x\n- an expression holds 'cc_1'" in again


def test_an_answer_is_read_bare_fenced_or_after_an_explanation_and_anything_else_is_said_to_be_wrong():
    answer = {"entry": {"nodes": []}, "slots": {"task_036": None}}
    assert comp.parse(json.dumps(answer)) == answer
    assert comp.parse("Here it is.\n```json\n" + json.dumps(answer, indent=1) + "\n```") == answer
    assert comp.parse("I removed the slot {account_levels}: no customer named one.\n\n" + json.dumps(answer) + "\nThat is all.") == answer
    with pytest.raises(ValueError, match="not one JSON object: Expecting value"):
        comp.parse('{"entry": {"nodes": []}, "slots": ')
    with pytest.raises(ValueError, match="not one JSON object: it has no"):
        comp.parse("I could not write it.")
    with pytest.raises(ValueError, match="the answer must be"):
        comp.parse('{"entry": {}, "examples": {"task_036": []}}')  # the list form of the file


def test_a_slot_value_is_given_when_the_customer_wrote_it_or_it_is_a_yes_no_or_an_option_a_tool_of_the_entry_lists():
    said = SIM["messages"][1]["content"]
    slots = {"card_type": "Gold", "shipping_address": "5 Elm St, Reno, NV 89501", "reason": "lost", "expedited": False}
    assert comp.unsaid(ENTRY, slots, said) == []
    assert comp.unsaid(ENTRY, {**slots, "reason": "stolen", "shipping_address": None}, said) == []  # an option the tool lists; nothing given
    assert comp.unsaid(ENTRY, {**slots, "card_type": "Gold Rewards Card", "reason": "worn out"}, said) == ["card_type", "reason"]
    assert comp.unsaid(ENTRY, {**slots, "card_type": ["Gold", "Silver"]}, said) == ["card_type"]  # every element has to be given
    assert comp.unsaid(ENTRY, {**slots, "card_type": "lost"}, said) == []  # in the customer's words, whatever it is passed to
    checked = copy.deepcopy(ENTRY)  # the slot reaches the argument through a rule: the option still counts
    checked["nodes"][2:] = [{"id": "valid", "set": "only([r for r in ['lost', 'stolen'] if r == reason])"}, {**ENTRY["nodes"][2], "args": {**ENTRY["nodes"][2]["args"], "reason": "valid"}}]
    assert comp.unsaid(checked, {**slots, "reason": "stolen"}, said) == [] and comp.unsaid(checked, {**slots, "reason": "worn out"}, said) == ["reason"]
    debit = {"nodes": [{"id": "ordered", "tool": "order_debit_card_5739", "args": {"delivery_option": "delivery_option", "delivery_fee": "fee"}}]}  # options listed without quotes
    assert "STANDARD, EXPEDITED, or RUSH" in comp.described("order_debit_card_5739", "delivery_option") and comp.described("order_debit_card_5739", "no_such_argument") == ""
    assert comp.unsaid(debit, {"delivery_option": "EXPEDITED"}, said) == [] and comp.unsaid(debit, {"delivery_option": "fastest_free", "fee": 15}, said) == ["delivery_option", "fee"]


def test_what_identifies_a_customer_is_found_in_records_and_json_outputs_and_in_an_entrys_constants():
    assert comp.own_values(SIM) == {"cc_u_77aa_gold", "u_77aa", "dbc_77aa_x"}  # not the card type: a field that names no one
    held = copy.deepcopy(ENTRY)
    held["nodes"][1]["set"] = "only([c for c in records(cards) if c['account_id'] == 'cc_u_77aa_gold'])"
    assert comp.constants(ENTRY) == {"user_id", "card_type", "account_id"}
    assert comp.constants(held) & comp.own_values(SIM) == {"cc_u_77aa_gold"}


def test_answers_are_kept_by_request_and_no_new_call_is_made_once_the_budget_is_spent(tmp_path):
    made = []

    def call(model, effort, system, user):
        made.append(user)
        return {"content": user.upper(), "cost": 0.6, "finish": "stop"}

    ask = comp.Answers(tmp_path / "answers", "sonnet55", "high", 1.0, call)
    assert ask("s", "a")["content"] == "A" and ask("s", "a")["content"] == "A" and made == ["a"]  # the second time from disk
    assert ask("s", "b")["content"] == "B" and ask.spent == pytest.approx(1.2)
    with pytest.raises(comp.OverBudget):
        ask("s", "c")
    assert ask("s", "b")["cost"] == 0.6 and made == ["a", "b"]  # what is kept is still given
    assert ask("s", "b")["asked"] == "b" and json.loads(next((tmp_path / "answers").glob("*.json")).read_text())["asked"] in "ab"  # the request's first line names the fragment
    assert comp.Answers(tmp_path / "answers", "sonnet55", "low", 1.0, call)("s", "a")["content"] == "A" and made == ["a", "b", "a"]  # another effort asks anew


@pytest.mark.parametrize("stop_reason, finish", [("end_turn", "stop"), ("max_tokens", "length")])
def test_a_call_goes_out_as_the_preset_says_with_room_for_the_answer_and_comes_back_as_a_record(stop_reason, finish):
    import httpx
    from litellm.llms.custom_httpx.http_handler import HTTPHandler

    sent = []

    def anthropic_api(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        content = [{"type": "thinking", "thinking": "", "signature": "s"}, {"type": "text", "text": '{"entry": {}}'}]
        usage = {"input_tokens": 40, "cache_creation_input_tokens": 30000, "cache_read_input_tokens": 0, "output_tokens": 900}
        return httpx.Response(200, json={"id": "msg_1", "type": "message", "role": "assistant", "model": sent[-1]["model"], "content": content, "stop_reason": stop_reason, "stop_sequence": None, "usage": usage})

    client = HTTPHandler()
    client.client = httpx.Client(transport=httpx.MockTransport(anthropic_api))
    record = comp.call_model("sonnet55", "high", "the fragment", "Write the entry.", client=client, api_key="test")
    body = sent[0]
    assert (body["model"], body["max_tokens"], body["thinking"], body["output_config"]) == ("claude-sonnet-5-5", comp.MAX_TOKENS, {"type": "adaptive"}, {"effort": "high"})
    assert body["system"] == [{"type": "text", "text": "the fragment", "cache_control": {"type": "ephemeral"}}]  # the attempts on a fragment share it
    assert [(m["role"], m["content"][0]["text"]) for m in body["messages"]] == [("user", "Write the entry.")]
    assert (record["content"], record["finish"], record["model"], record["effort"]) == ('{"entry": {}}', finish, "anthropic/claude-sonnet-5-5", "high")
    assert record["usage"]["completion_tokens"] == 900 and record["usage"]["cache_creation_input_tokens"] == 30000 and record["usage"]["prompt_tokens"] >= 30040
    assert isinstance(record["cost"], float) and record["cost"] > 0 and json.loads(json.dumps(record)) == record  # it can be kept on disk


def test_what_is_sent_for_a_fragment_is_train_side_and_leaves_out_the_hand_written_entry_for_it(material):
    parts = comp.sections(CARD, material)
    assert list(parts) == ["instructions", "format", "hand_written", "procedure", "documents", "tools", "conversations"]
    assert set(json.loads(parts["hand_written"])["entries"]) == {"verify", DISPUTE}
    assert [a["entry"] for a in json.loads(parts["hand_written"])["examples"]["task_036"]] == ["verify"]
    assert parts["documents"].startswith('<document id="doc_credit_cards_credit_card_replacements_001" ')
    assert parts["conversations"].startswith('<conversation task="task_036">\nagent: Hi! How can I help you today?\ncustomer: ')
    assert f"Tool: {ORDER}\n" in parts["tools"] and "search_all" in parts["format"] and f"{CARD}: Order a replacement credit card" in parts["procedure"]
    train = set(json.load(open(pr.SPLIT_PATH))["train"])
    for pid in material.plans["fragments"]:
        assert set(re.findall(r"task_\d+", comp.system(pid, material))) <= train, pid


def naming(*products: str) -> dict:
    """An entry whose one rule is a table over the products."""
    return {"name": "x", "needs": ["verify"], "nodes": [{"id": "rate", "set": repr(dict.fromkeys(products, 1))}]}


def test_an_entry_that_names_a_product_it_was_given_documents_of_gets_the_product_families_of_the_category(material):
    family = lambda doc_id: re.sub(r"_\d+$", "", doc_id)
    given = comp.given_documents(DISPUTE, material)
    assert given[0] == "doc_credit_cards_credit_cards_(general)_003" and "doc_credit_cards_silver_rewards_card_002" in given
    added = comp.family_documents(DISPUTE, naming("Silver Rewards Card"), material)
    assert added == sorted(added) and not set(added) & set(given)
    families = {family(doc_id) for doc_id in added}
    assert {"doc_credit_cards_crypto-cash_back", "doc_credit_cards_gold_rewards_card", "doc_credit_cards_silver_rewards_card"} <= families  # also the rest of the card's own family
    assert all(name.startswith("doc_credit_cards_") for name in families)  # the card's category and no other
    assert not {"doc_credit_cards_credit_cards_(general)", "doc_credit_cards_credit_card_replacements", "doc_credit_cards_credit_card_account_logistics"} & families  # those hold procedure documents
    business = {family(doc_id) for doc_id in comp.family_documents(DISPUTE, naming("Business Bronze Rewards Card"), material)}
    assert business and all(name.startswith("doc_business_credit_cards_") for name in business)  # the longest name at a place: not the personal 'Bronze Rewards Card'
    assert comp.family_documents(DISPUTE, naming("Purple Account"), material) == []  # named, but the fragment was given no document of it
    assert comp.family_documents(DISPUTE, naming("the card"), material) == []
    assert comp.topic("doc_checking_accounts_green_account_(checking)") == "green account" == comp.topic("doc_savings_accounts_green_account_(savings)")


def test_the_family_documents_follow_the_given_ones_and_without_them_what_is_sent_is_as_before(material, tmp_path):
    (tmp_path / "graphs.json").write_text(json.dumps({"entries": {DISPUTE: naming("Silver Rewards Card"), REWARDS: naming("Silver Rewards Card"), CARD: ENTRY}}))
    (tmp_path / "report.json").write_text(json.dumps({"entries": {DISPUTE: {"promoted": True}, REWARDS: {"promoted": False}, CARD: {"promoted": True}}}))
    wider = comp.load(PLANS, tmp_path)
    assert wider.wider == {DISPUTE: comp.family_documents(DISPUTE, naming("Silver Rewards Card"), material)}  # promoted, and it names a product
    plain, widened = comp.sections(DISPUTE, material)["documents"], comp.sections(DISPUTE, wider)["documents"]
    assert widened.startswith(plain + '\n\n<document id="doc_credit_cards_bronze_rewards_card_001"') and widened.count("<document id=") == plain.count("<document id=") + len(wider.wider[DISPUTE])
    assert comp.system(CARD, wider) == comp.system(CARD, material) and comp.system(REWARDS, wider) == comp.system(REWARDS, material)


def test_verify_is_started_with_the_fields_of_the_runs_own_verification_call(material):
    slots = comp.verify_slots(material.runs["task_036"])
    assert slots == {"customer_name": "Fatima Al-Hassan", "date_of_birth": "12/05/1993", "email": "coffeelover_fati@protonmail.com", "phone_number": "313-555-0246", "address": "1923 Oak Park Boulevard, Detroit, MI 48226"}
    assert comp.verify_slots({"messages": []}) is None


def test_the_examples_of_a_task_end_before_a_fragment_that_has_no_loadable_entry(material):
    entry = {"name": "x", "needs": ["verify"], "nodes": [{"id": "cards", "tool": "get_credit_card_accounts_by_user", "args": {"user_id": "user['user_id']"}}]}
    assert comp.first_call(DISPUTE, "task_026", material) < comp.first_call(REWARDS, "task_026", material)  # the run disputed first
    later_only = {REWARDS: {"entry": entry, "examples": {"task_026": {}}, "static": [], "faults": []}}
    assert [a["entry"] for a in comp.assemble(later_only, material, ["task_026"])["examples"]["task_026"]] == ["verify"]
    both = {**later_only, DISPUTE: {"entry": entry, "examples": {}, "static": [], "faults": []}}  # the earlier fragment does not claim the task
    graphs = comp.assemble(both, material, ["task_026"])
    assert [a["entry"] for a in graphs["examples"]["task_026"]] == ["verify", REWARDS] and set(graphs["entries"]) == {"verify", DISPUTE, REWARDS}
    unloadable = {**both, DISPUTE: {**both[DISPUTE], "entry": None}}
    assert [a["entry"] for a in comp.assemble(unloadable, material, ["task_026"])["examples"]["task_026"]] == ["verify"]


def test_fragments_with_the_same_steps_and_tasks_are_one_unit_and_a_task_runs_one_of_them(material):
    credit, report = "doc_bank_accounts_bank_accounts_(general)_043#1", "doc_bank_accounts_bank_accounts_(general)_044#1"  # both list task_094 with the same steps
    assert [credit, report] in comp.units("task_094", material) and all(len(unit) == 1 for unit in comp.units("task_026", material))
    entry = {"name": "x", "needs": ["verify"], "nodes": [{"id": "accounts", "tool": "get_all_user_accounts_by_user_id_3847", "args": {"user_id": "user['user_id']"}}]}
    mine = {"entry": entry, "examples": {"task_094": {}}, "static": [], "faults": []}
    state = {credit: mine, report: dict(mine)}

    def ran(**how):
        return [a["entry"] for a in comp.assemble(state, material, ["task_094"], **how)["examples"]["task_094"]]

    assert ran() == ["verify", credit] and ran(judged=report) == ["verify", report] and ran(judged=credit) == ["verify", credit]
    state[credit] = {**mine, "faults": ["task_094: the entry stopped: x"]}  # one nothing was found in goes before the others
    assert ran() == ["verify", report]
    state[report] = {**mine, "examples": {}}  # it says the run did not carry it out: the one that claims the task is run
    assert ran() == ["verify", credit] and ran(judged=report) == ["verify"]
    state = {report: {**mine, "entry": None}}  # no fragment of the unit can be loaded: the task ends there
    assert ran() == ["verify"]


def test_an_answer_the_checks_find_nothing_in_is_promoted_after_one_attempt(material):
    asked, state = [], {}

    def ask(system, user):
        asked.append(user)
        return answered(material.seed["entries"][CARD], {"task_036": material.seed["examples"]["task_036"][1]["slots"]})

    comp.work(CARD, state, material, ask, attempts=3)
    assert asked == [comp.request(CARD)] and (state[CARD]["attempts"], state[CARD]["cost"], state[CARD]["static"], state[CARD]["faults"]) == (1, 0.25, [], [])
    graphs, found = comp.report(state, material)
    assert found["entries"][CARD] == {"promoted": True, "attempts": 1, "cost": 0.25, "claims": ["task_036"], "judged_on": ["task_036"], "static": [], "faults": {}, "wider": {}}
    assert found["tasks"]["task_036"] == {"exact": True, "db_match": True, "stopped": None, "missing": []}
    assert graphs["examples"]["task_036"][1] == {"entry": CARD, "slots": material.seed["examples"]["task_036"][1]["slots"]}


def test_what_the_checks_find_goes_back_with_the_next_attempt_and_blocks_promotion_until_it_is_gone(material):
    good, slots = material.seed["entries"][CARD], material.seed["examples"]["task_036"][1]["slots"]
    memorised = copy.deepcopy(good)
    memorised["nodes"][1]["set"] = "only([c for c in records(cards) if c['account_id'] == 'cc_890389b165_silver'])"
    wrong = {**slots, "reason": "lost", "card_type": "the silver one"}
    replies = [answered(memorised, {"task_036": wrong}), answered(good, {"task_036": slots})]
    asked, state = [], {}

    def ask(system, user):
        asked.append(user)
        return replies[len(asked) - 1]

    comp.work(CARD, state, material, ask, attempts=1)
    assert state[CARD]["static"] == [
        "task_036: the customer did not give 'the silver one', the value of slot 'card_type'; a slot holds what the customer said, the rest is computed in the entry",
        "an expression holds 'cc_890389b165_silver', a value of one customer's own records",
    ]
    assert [fault.split("(")[0] for fault in state[CARD]["faults"]] == [
        "task_036: it made a call the reference does not have: order_replacement_credit_card_7291",
        "task_036: it did not make a call the reference has: order_replacement_credit_card_7291",
    ]
    assert comp.report(state, material)[1]["entries"][CARD]["promoted"] is False
    comp.work(CARD, state, material, ask, attempts=2)  # one more answer is allowed now
    assert len(asked) == 2 and "Your previous answer:" in asked[1]
    assert "- an expression holds 'cc_890389b165_silver', a value of one customer's own records" in asked[1]
    assert "- task_036: it did not make a call the reference has: order_replacement_credit_card_7291(" in asked[1]
    assert (state[CARD]["attempts"], state[CARD]["static"], state[CARD]["faults"]) == (2, [], [])
    assert comp.report(state, material)[1]["entries"][CARD]["promoted"] is True


def test_a_look_up_beyond_the_references_asks_for_no_new_answer_and_is_told_with_a_fault_when_there_is_one(material, monkeypatch):
    slots, beyond = material.seed["examples"]["task_036"][1]["slots"], ["get_pending_replacement_orders_5765", '{"credit_card_account_id": "cc_other"}']
    replayed = {"faults": {CARD: []}, "wider": {CARD: [beyond]}}
    monkeypatch.setattr(comp.pr, "check", lambda graphs, tasks: ({"task_036": replayed}, {}))
    asked, state = [], {}

    def ask(system, user):
        asked.append(user)
        return answered(material.seed["entries"][CARD], {"task_036": slots})

    comp.work(CARD, state, material, ask, attempts=3)
    told = "task_036: it made a call the reference does not have: get_pending_replacement_orders_5765({\"credit_card_account_id\": \"cc_other\"})"
    assert len(asked) == 1 and (state[CARD]["faults"], state[CARD]["found"]) == ([], [told])
    replayed["faults"][CARD] = [["missing", ORDER, "{}"]]
    comp.work(CARD, state, material, ask, attempts=2)
    missing = f"task_036: it did not make a call the reference has: {ORDER}({{}})"
    assert len(asked) == 2 and f"- {told}\n- {missing}" in asked[1] and state[CARD]["faults"] == [missing]


def test_an_answer_that_cannot_be_read_or_loaded_leaves_no_entry_and_says_why(material):
    state = {}
    comp.work(CARD, state, material, lambda system, user: {"content": "I could not write it.", "cost": 0.0, "finish": "stop"}, attempts=1)
    assert state[CARD]["entry"] is None and state[CARD]["static"][0].startswith("the answer is not one JSON object")
    reads_nothing = {**material.seed["entries"][CARD], "needs": []}  # it reads `user`, which verify defines
    state = {}
    comp.work(CARD, state, material, lambda system, user: answered(reads_nothing, {"task_036": None}), attempts=1)
    assert state[CARD]["entry"] is None and "defined nowhere before it" in state[CARD]["static"][0]
    state = {}
    comp.work(CARD, state, material, lambda system, user: {**answered(reads_nothing, {}), "finish": "length"}, attempts=1)
    assert state[CARD]["answer"] == "(the answer was cut off at the token limit)" and comp.report(state, material)[1]["entries"][CARD]["promoted"] is False
