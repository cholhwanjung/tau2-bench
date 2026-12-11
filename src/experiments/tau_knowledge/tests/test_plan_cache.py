"""The plan cache on synthetic conversations: steps, their procedures, fragments, look-up and what the agent is shown."""

import hashlib
import json
import sys
from pathlib import Path

import pytest

from experiments.tau_knowledge import plan_cache
from experiments.tau_knowledge.plan_cache import (
    align, attribute, build, call_text, first_utterance, gold_steps, lookup, mentions, nearest, passing, render, render_record, run_steps,
)

ORDER, DISPUTE, CREDIT, REPORT = "order_card_1111", "file_dispute_2222", "apply_credit_3333", "report_interest_4444"
ACCOUNTS, PAY, HISTORY = "list_accounts_5555", "pay_card_6666", "get_history_7777"  # ACCOUNTS and HISTORY only read


def procedure(name, document, tools, **slots):
    return {"name": name, "document": document, "tools": tools, "slots": {"trigger": f"Customer wants to {name.lower()}", **slots}}


ONTOLOGY = {
    "procedures": {
        "doc_a#1": procedure("Order a replacement card", "doc_a", [ORDER], preconditions="  - The card is active.", exceptions="not stated"),
        "doc_b#1": procedure("File a dispute", "doc_b", [DISPUTE, ORDER]),
        "doc_c#1": procedure("Apply a savings credit", "doc_c", [CREDIT, REPORT, ACCOUNTS], preconditions="  - The account is a savings account."),
        "doc_c#2": procedure("Report an interest discrepancy", "doc_c", [CREDIT, REPORT, ACCOUNTS], exceptions="  - Not for closed accounts."),
        "doc_d#1": procedure("Pay a card from checking", "doc_d", [PAY]),
        "doc_e#1": procedure("Check dispute history", "doc_e", [HISTORY]),
    },
    "documents": {f"doc_{x}": {"title": f"Title {x.upper()}"} for x in "abcde"},
}
mutates = {ORDER, DISPUTE, CREDIT, REPORT, PAY}.__contains__


def base(tool, actor="assistant", **arguments):
    return (actor, tool, arguments)


def unlock(tool):
    return ("assistant", "unlock_discoverable_agent_tool", {"agent_tool_name": tool})


def give(tool):
    return ("assistant", "give_discoverable_user_tool", {"discoverable_tool_name": tool})


def call(tool, actor="assistant", **arguments):
    wrapper, name_key = ("call_discoverable_agent_tool", "agent_tool_name") if actor == "assistant" else ("call_discoverable_user_tool", "discoverable_tool_name")
    return (actor, wrapper, {name_key: tool, "arguments": json.dumps(arguments)})


def sim(task_id, trial, *steps, passed=True, failed=(), utterance="I lost my card"):
    """A saved simulation: the greeting, the first utterance, then one message per step with its tool result."""
    messages = [{"role": "assistant", "content": "Hi!", "tool_calls": None}, {"role": "user", "content": utterance, "tool_calls": None}]
    for i, (role, name, arguments) in enumerate(steps):
        call_id = f"{task_id}-{trial}-{i}"
        messages.append({"role": role, "content": None, "tool_calls": [{"id": call_id, "name": name, "arguments": arguments}]})
        messages.append({"role": "tool", "id": call_id, "content": "Error: refused" if i in failed else "done", "error": False})
    return {"task_id": task_id, "trial": trial, "reward_info": {"reward": 1.0 if passed else 0.0}, "messages": messages}


VERIFY = (
    base("get_user_information_by_name", customer_name="Ann"),
    base("get_current_time"),
    base("log_verification", user_id="u1", time_verified="2025-11-14 03:40:00 EST"),
)
RUNS = [
    sim("task_001", 0, *VERIFY, unlock(PAY), call(PAY, account_id="acc_9", amount=40.5)),
    sim("task_001", 1, *VERIFY, base("get_credit_card_accounts_by_user", user_id="u1"), unlock(PAY),
        call(PAY, account_id="acc_9", amount=40.5, note="first"), call(PAY, account_id="acc_7", amount=3)),
    sim("task_002", 0, *VERIFY, unlock(ORDER), call(ORDER, card_id="card_5")),
    sim("task_003", 0, base("submit_referral", actor="user", code="R1"), utterance="I want to refer a friend"),
]


def shape(steps):
    return [(s["actor"], s["via"], s["tool"]) for s in steps]


def owners(*steps):
    return attribute(run_steps(sim("t", 0, *steps)), ONTOLOGY["procedures"], mutates)


def test_steps_are_the_executed_calls_with_actor_wrapper_and_tool():
    saved = sim("t", 0, base("KB_search", query="lost card"), VERIFY[0], unlock(PAY), call(PAY, amount=10), call(PAY, amount=99),
                give(DISPUTE), call(DISPUTE, actor="user", transaction_id="txn_1"), failed=(4,))
    steps = run_steps(saved)
    assert shape(steps) == [
        ("agent", "base", "get_user_information_by_name"), ("agent", "unlock", PAY), ("agent", "call", PAY),
        ("agent", "give", DISPUTE), ("customer", "call", DISPUTE),
    ]  # the search and the refused call are left out
    assert steps[2]["arguments"] == {"amount": 10} and steps[1]["arguments"] == {}
    assert first_utterance(saved) == "I lost my card"


def test_gold_actions_become_steps_for_scoring():
    task = {"evaluation_criteria": {"actions": [
        {"name": "log_verification", "arguments": {"user_id": "u1"}, "requestor": "assistant"},
        {"name": "give_discoverable_user_tool", "arguments": {"discoverable_tool_name": DISPUTE}, "requestor": "assistant"},
        {"name": "call_discoverable_user_tool", "arguments": {"discoverable_tool_name": DISPUTE, "arguments": "{}"}, "requestor": "user"},
    ]}}
    assert shape(gold_steps(task)) == [("agent", "base", "log_verification"), ("agent", "give", DISPUTE), ("customer", "call", DISPUTE)]


def test_a_tool_named_by_one_procedure_goes_to_it_and_a_base_tool_to_none():
    assert owners(VERIFY[1], unlock(PAY), call(PAY, amount=1)) == [None, ("doc_d#1",), ("doc_d#1",)]


def test_a_shared_tool_goes_to_the_procedures_the_run_used_completely():
    assert owners(call(ORDER)) == [("doc_a#1",)]  # no dispute was filed, so not the dispute procedure
    assert owners(call(DISPUTE), call(ORDER)) == [("doc_b#1",), ("doc_a#1", "doc_b#1")]


def test_a_state_changing_tool_without_a_complete_procedure_goes_to_the_best_covered_ones():
    assert owners(call(CREDIT)) == [("doc_c#1", "doc_c#2")]


def test_a_look_up_outside_its_procedures_goes_with_a_neighbouring_step():
    got = owners(unlock(ACCOUNTS), VERIFY[2], call(ACCOUNTS), unlock(PAY), call(PAY, amount=1), call(ACCOUNTS))
    assert got == [("doc_d#1",), None, ("doc_d#1",), ("doc_d#1",), ("doc_d#1",), ("doc_d#1",)]
    # All its steps go where the step after its first call goes, not where the step after its unlock goes.
    assert owners(unlock(ACCOUNTS), call(HISTORY), call(ACCOUNTS), call(PAY, amount=1))[0] == ("doc_d#1",)
    assert owners(call(PAY, amount=1), call(ACCOUNTS)) == [("doc_d#1",), ("doc_d#1",)]  # nothing follows: the previous step
    assert owners(VERIFY[0], call(ACCOUNTS)) == [None, ()]  # nothing to go with: dropped


def test_align_marks_fixed_variable_and_per_item_and_keeps_argument_names():
    runs = [
        run_steps(sim("t1", 0, unlock(PAY), call(PAY, account_id="acc_1", amount=10))),
        run_steps(sim("t1", 1, unlock(PAY), call(PAY, account_id="acc_1", amount=10, note="x"), call(PAY, account_id="acc_2", amount=5))),
        run_steps(sim("t2", 0, unlock(PAY))),
    ]
    opened, paid = align(runs)
    assert (opened["via"], opened["status"], opened["per_item"], opened["runs"], opened["args"]) == ("unlock", "fixed", False, 3, [])
    assert (paid["via"], paid["status"], paid["per_item"], paid["runs"]) == ("call", "variable", True, 2)
    assert paid["args"] == ["account_id", "amount"] and paid["optional_args"] == ["note"]


def test_align_orders_by_the_fullest_run_and_places_other_steps_after_their_predecessor():
    runs = [run_steps(sim("t", n, *[base(tool) for tool in tools])) for n, tools in enumerate(["xz", "xyz", "xwz"])]
    assert [s["tool"] for s in align(runs)] == ["x", "w", "y", "z"]
    assert [s["status"] for s in align(runs)] == ["fixed", "variable", "variable", "fixed"]


def test_build_keys_fragments_by_procedure_and_keeps_no_customer_value():
    plans, replay = build(RUNS, ONTOLOGY, mutates)
    assert set(plans["fragments"]) == {"doc_a#1", "doc_d#1"}
    pay = plans["fragments"]["doc_d#1"]
    assert (pay["name"], pay["document"], pay["title"], pay["runs"], pay["tasks"]) == ("Pay a card from checking", "doc_d", "Title D", 2, ["task_001"])
    assert [(s["via"], s["status"], s["per_item"]) for s in pay["steps"]] == [("unlock", "fixed", False), ("call", "variable", True)]
    order = plans["fragments"]["doc_a#1"]
    assert (order["preconditions"], order["exceptions"]) == ("  - The card is active.", "")  # "not stated" is no sentence
    # The common fragment: the base steps of every run that has a fragment. The referral run has none.
    assert [s["tool"] for s in plans["common"]["steps"]] == ["get_user_information_by_name", "get_current_time", "log_verification"]
    assert plans["common"]["steps"][2]["args"] == ["user_id", "time_verified"]
    meta = plans["meta"]
    assert (meta["runs"], meta["runs_with_a_fragment"], meta["tasks_without_a_fragment"], meta["dropped_steps"]) == (4, 3, ["task_003"], 0)
    assert plans["procedures"]["doc_b#1"] == {"name": "File a dispute", "trigger": "Customer wants to file a dispute", "tools": [DISPUTE, ORDER]}
    assert len(plans["procedures"]) == 6
    text = json.dumps({key: plans[key] for key in ("common", "fragments")})
    assert not any(value in text for value in ("acc_9", "40.5", "Ann", "u1", "card_5", "2025-11-14"))
    # The raw records of the control arm keep the conversation as it was.
    assert [(r["task"], r["trial"]) for r in replay["runs"]] == [("task_001", 0), ("task_001", 1), ("task_002", 0), ("task_003", 0)]
    assert replay["runs"][0]["steps"][-1]["arguments"] == {"account_id": "acc_9", "amount": 40.5}
    assert replay["runs"][3]["utterance"] == "I want to refer a friend"


def test_lookup_reports_whether_all_some_or_none_of_the_resolved_procedures_are_cached():
    plans, _ = build(RUNS, ONTOLOGY, mutates)
    assert lookup(plans, ["doc_d#1", "doc_a#1"]) == (["doc_d#1", "doc_a#1"], "all")
    assert lookup(plans, ["doc_b#1", "doc_d#1"]) == (["doc_d#1"], "some")
    assert lookup(plans, ["doc_b#1"]) == ([], "none") and lookup(plans, []) == ([], "none")
    # A procedure that names no tool cannot have a fragment, so it does not turn "all" into "some".
    plans["procedures"]["doc_f#1"] = {"name": "Tell the customer the opening hours", "trigger": "", "tools": []}
    assert lookup(plans, ["doc_f#1", "doc_d#1"]) == (["doc_d#1"], "all") and lookup(plans, ["doc_f#1"]) == ([], "none")


def test_the_block_lists_steps_without_values_under_the_procedure_and_its_conditions():
    plans, _ = build(RUNS, ONTOLOGY, mutates)
    block = render(plans, ["doc_d#1", "doc_a#1"], common=True)
    assert block.startswith("<plan_cache>\n") and block.endswith("\n</plan_cache>")
    assert "Common steps (in every one of those conversations):\n1. agent: get_user_information_by_name(customer_name)\n2. agent: get_current_time()\n3. agent: log_verification(user_id, time_verified)" in block
    assert 'Procedure: Pay a card from checking (source document: "Title D", doc_d)\nSteps, from 2 conversation(s) of 1 customer scenario(s):' in block
    assert '1. [fixed] agent: unlock_discoverable_agent_tool(agent_tool_name="pay_card_6666")' in block
    assert ('2. [variable, per item] agent: call_discoverable_agent_tool(agent_tool_name="pay_card_6666", '
            'arguments=\'{"account_id": ..., "amount": ...}\') (some conversations also passed: note)') in block
    assert 'Preconditions of "Order a replacement card":\n  - The card is active.' in block and "Exceptions of" not in block
    assert not any(value in block for value in ("acc_9", "40.5", "card_5"))
    assert "Common steps" not in render(plans, ["doc_d#1"], common=False)


def test_procedures_that_received_the_same_steps_are_printed_together():
    plans, _ = build([sim("task_004", 0, *VERIFY, call(ACCOUNTS, user_id="u2"), call(CREDIT, amount=5), call(REPORT, user_id="u2"))], ONTOLOGY, mutates)
    block = render(plans, ["doc_c#1", "doc_c#2"], common=False)
    assert block.count("Procedure: ") == 2 and block.count("call_discoverable_agent_tool") == 3
    assert "that used these tools under one of the procedures above" in block
    assert 'Preconditions of "Apply a savings credit":' in block and 'Exceptions of "Report an interest discrepancy":' in block


def test_calls_are_written_with_the_wrapper_the_caller_uses():
    assert call_text({"actor": "customer", "via": "call", "tool": DISPUTE, "args": ["transaction_id"]}) == (
        'call_discoverable_user_tool(discoverable_tool_name="file_dispute_2222", arguments=\'{"transaction_id": ...}\')')
    assert call_text({"actor": "agent", "via": "give", "tool": DISPUTE, "args": []}) == 'give_discoverable_user_tool(discoverable_tool_name="file_dispute_2222")'
    assert call_text({"actor": "customer", "via": "base", "tool": "submit_referral", "args": ["code"]}) == "submit_referral(code)"


def test_the_raw_record_shows_the_calls_with_their_values():
    _, replay = build(RUNS, ONTOLOGY, mutates)
    block = render_record(replay["runs"][0])
    assert block.startswith("<earlier_conversation>\n") and block.endswith("\n</earlier_conversation>")
    assert 'That customer\'s first message: "I lost my card"' in block
    assert '1. agent: get_user_information_by_name(customer_name="Ann")' in block
    assert '5. agent: call_discoverable_agent_tool(agent_tool_name="pay_card_6666", arguments=\'{"account_id": "acc_9", "amount": 40.5}\')' in block


def test_nearest_picks_the_record_with_the_closest_first_utterance():
    replay = {"runs": [{"task": "a", "embedding": [1.0, 0.0]}, {"task": "b", "embedding": [0.6, 0.8]}, {"task": "c", "embedding": [0.0, 5.0]}]}
    assert nearest(replay, [0.1, 2.0])["task"] == "c" and nearest(replay, [3.0, 0.2])["task"] == "a"


@pytest.fixture
def split(tmp_path, monkeypatch):
    path = tmp_path / "split.json"
    path.write_text(json.dumps({"train": ["task_001", "task_002", "task_003"], "test": ["task_050"]}))
    monkeypatch.setattr(plan_cache, "SPLIT_PATH", path)


def test_builds_from_runs_with_reward_1_or_from_listed_runs(split):
    results = {"simulations": RUNS + [sim("task_002", 1, *VERIFY, passed=False)]}
    assert len(passing(results, None)) == 4
    assert [(s["task_id"], s["trial"]) for s in passing(results, [["task_002", 1], ["task_001", 0]])] == [("task_001", 0), ("task_002", 1)]
    with pytest.raises(SystemExit, match="lists 1 runs, the results file has 0"):
        passing(results, [["task_002", 7]])


def test_refuses_runs_of_tasks_outside_the_train_split(split):
    with pytest.raises(SystemExit, match="outside the train split: task_050"):
        passing({"simulations": RUNS + [sim("task_050", 0, *VERIFY)]}, None)


def test_cli_builds_the_stores_and_shows_a_block(split, tmp_path, monkeypatch, capsys):
    ontology, results, out = tmp_path / "ontology.json", tmp_path / "results.json", tmp_path / "cache"
    ontology.write_text(json.dumps(ONTOLOGY))
    results.write_text(json.dumps({"simulations": RUNS}))
    monkeypatch.setattr(plan_cache, "ONTOLOGY_PATH", ontology)
    monkeypatch.setattr(sys, "argv", ["plan_cache", "build", str(results), "--out", str(out)])
    plan_cache.main()
    plans, replay = plan_cache.load(out, "plans.json"), plan_cache.load(out, "replay.json")
    assert set(plans["fragments"]) == {"doc_a#1", "doc_d#1"} and len(replay["runs"]) == 4
    assert plans["meta"]["passes"] == "reward 1" and plans["meta"]["results"] == str(results)
    assert "fragments 2 of 6 procedures" in capsys.readouterr().out
    monkeypatch.setattr(sys, "argv", ["plan_cache", "show", "--dir", str(out), "doc_a#1"])
    plan_cache.main()
    assert 'Procedure: Order a replacement card (source document: "Title A", doc_a)' in capsys.readouterr().out


def test_values_are_recognised_standing_alone_and_numbers_only_as_amounts():
    assert mentions("txn_77", "id txn_77: 12 points") and not mentions("txn_7", "id txn_77")
    assert mentions("05", "Record ID: 05    account_id: 05") and not mentions("05", "born 05/12/1991")
    assert mentions(40.5, "balance $40.50") and mentions(1000, "limit 1,000.00") and mentions(25.0, "costs $25") and mentions(3.5, "amount: -3.5")
    # each of these was matched in the train runs of 2026-12-02 before a bare integer stopped counting
    assert not mentions(25.0, "costs 25 dollars") and not mentions(14.0, "14. Record ID: btxn_7") and not mentions(5.0, "id e3f4a5b6c7")
    assert not mentions(400, "from $4,000 to $4,400") and not mentions(0, '"pin_attempts_remaining": 0, "fee": $0.00')
    assert not mentions(14, "2025-11-14 03:40:00 EST") and not mentions(3, "3.5%") and not mentions(40, "03:40")


ROOT = Path(__file__).resolve().parents[4]
SAVED = ROOT / "experiment-notes/plan-cache/corrected"
SAVED_RESULTS = ROOT / "data/simulations/bk_plan_train_G_sonnet55-low_haiku55-low/results.json"
sha = lambda text: hashlib.sha256(text.encode()).hexdigest()


def test_the_fixture_cache_and_blocks_are_those_the_arms_were_run_with():
    # Hashes taken on the fixtures above with the code the plan-cache arms were first run with (2026-12-03).
    plans, replay = build(RUNS, ONTOLOGY, mutates)
    assert sha(json.dumps(plans, indent=1)) == "3e0628b022d1ab9948918a755e95ff9efe693f37698e631909b0a61fdea0baff"
    assert sha(json.dumps(replay, indent=1)) == "a81c79f05e82f34089dc13da3bb092dd1c9e525f43ecd7baf6bc4814a33291d0"
    assert sha(render(plans, list(plans["fragments"]), common=True)) == "2953058ece3a40e90af23da02680d21243e2ad6b18f46e7e46d14695f4535c27"


@pytest.mark.skipif(not (SAVED / "plans.json").exists() or not SAVED_RESULTS.exists(), reason="the saved cache and its train runs are not here")
def test_the_saved_cache_is_rebuilt_byte_for_byte():
    from experiments.tau_knowledge.ontology import ONTOLOGY_PATH
    from experiments.tau_knowledge.plan_cache_analysis import mutates as real_mutates

    saved = plan_cache.load(SAVED, "plans.json")
    passes = json.loads((ROOT / saved["meta"]["passes"]).read_text())
    sims = plan_cache.passing(json.loads(SAVED_RESULTS.read_text()), passes)
    plans, _ = build(sims, json.loads(ONTOLOGY_PATH.read_text()), real_mutates)
    plans["meta"].update({key: saved["meta"][key] for key in ("results", "passes", "created_at")})
    assert json.dumps(plans, indent=1) + "\n" == (SAVED / "plans.json").read_text()
    for pid in saved["fragments"]:  # and the agent is shown the same blocks
        assert render(plans, [pid], common=True) == render(saved, [pid], common=True)
