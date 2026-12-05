"""The switches of plan cache v2: off they change nothing, on each does what plan_cache's docstring says."""

import hashlib
import json
import sys
from pathlib import Path

import pytest

from experiments.tau_knowledge import plan_cache
from experiments.tau_knowledge.plan_agents import PlanCacheAgent
from experiments.tau_knowledge.plan_cache import SWITCHES, attribute, build, evidence, mentions, render, run_steps
from experiments.tau_knowledge.tests.test_plan_agents import GREETING, FixedResolver, Model, customer, says
from experiments.tau_knowledge.tests.test_plan_cache import (
    ACCOUNTS, CREDIT, DISPUTE, ONTOLOGY, ORDER, PAY, RUNS, VERIFY, call, give, mutates, procedure, sim, unlock,
)

ROOT = Path(__file__).resolve().parents[4]
V1 = ROOT / "experiment-notes/plan-cache/corrected"
V1_RESULTS = ROOT / "data/simulations/bk_plan_train_G_sonnet55-low_haiku55-low/results.json"
sha = lambda text: hashlib.sha256(text.encode()).hexdigest()


# --- off: the v1 cache and blocks, byte for byte ----------------------------------------------------------

def test_with_every_switch_off_the_fixture_cache_and_blocks_are_those_of_v1():
    # Hashes taken with the v1 code (before the switches existed) on the fixtures of test_plan_cache.
    plans, replay = build(RUNS, ONTOLOGY, mutates, switches=())
    assert sha(json.dumps(plans, indent=1)) == "3e0628b022d1ab9948918a755e95ff9efe693f37698e631909b0a61fdea0baff"
    assert sha(json.dumps(replay, indent=1)) == "a81c79f05e82f34089dc13da3bb092dd1c9e525f43ecd7baf6bc4814a33291d0"
    assert sha(render(plans, list(plans["fragments"]), common=True)) == "2953058ece3a40e90af23da02680d21243e2ad6b18f46e7e46d14695f4535c27"
    assert "switches" not in plans["meta"]


@pytest.mark.skipif(not (V1 / "plans.json").exists() or not V1_RESULTS.exists(), reason="the saved v1 cache and its train runs are not here")
def test_with_every_switch_off_the_saved_v1_cache_is_rebuilt_byte_for_byte():
    from experiments.tau_knowledge.ontology import ONTOLOGY_PATH
    from experiments.tau_knowledge.plan_cache_analysis import mutates as real_mutates

    saved = plan_cache.load(V1, "plans.json")
    passes = json.loads((ROOT / saved["meta"]["passes"]).read_text())
    sims = plan_cache.passing(json.loads(V1_RESULTS.read_text()), passes)
    plans, _ = build(sims, json.loads(ONTOLOGY_PATH.read_text()), real_mutates)
    plans["meta"].update({key: saved["meta"][key] for key in ("results", "passes", "created_at")})
    assert json.dumps(plans, indent=1) + "\n" == (V1 / "plans.json").read_text()
    for pid in saved["fragments"]:  # and the agent is shown the same blocks
        assert render(plans, [pid], common=True) == render(saved, [pid], common=True)


# --- shared_tool_keys ----------------------------------------------------------------------------------------

def owners(*steps, shared=False):
    return attribute(run_steps(sim("t", 0, *steps)), ONTOLOGY["procedures"], mutates, shared)


def test_shared_tool_keys_files_a_state_changing_tool_under_the_sibling_procedures_that_name_it():
    assert owners(unlock(ORDER), call(ORDER)) == [("doc_a#1",), ("doc_a#1",)]  # v1: the procedure the run used completely
    # "File a dispute" has a state-changing tool only it names, and the run did not use it: it was not carried out.
    assert owners(unlock(ORDER), call(ORDER), shared=True) == [("doc_a#1",), ("doc_a#1",)]
    assert owners(unlock(DISPUTE), call(DISPUTE), unlock(ORDER), call(ORDER), shared=True)[-1] == ("doc_a#1", "doc_b#1")
    # A sibling with no such tool of its own gets the steps, though the run left one of its tools unused.
    siblings = {**ONTOLOGY["procedures"], "doc_a#2": procedure("Order a card and pay for it", "doc_a", [ORDER, PAY])}
    steps = run_steps(sim("t", 0, unlock(ORDER), call(ORDER)))
    assert attribute(steps, siblings, mutates) == [("doc_a#1",)] * 2
    assert attribute(steps, siblings, mutates, True) == [("doc_a#1", "doc_a#2")] * 2
    # A read-only shared tool keeps rule 1 and rule 2.
    assert owners(call(ACCOUNTS), call(PAY, amount=1), shared=True) == owners(call(ACCOUNTS), call(PAY, amount=1))
    plans, _ = build(RUNS, {**ONTOLOGY, "procedures": siblings}, mutates, switches=["shared_tool_keys"])
    assert set(plans["fragments"]) == {"doc_a#1", "doc_a#2", "doc_d#1"}
    assert ORDER in {step["tool"] for step in plans["fragments"]["doc_a#2"]["steps"]}
    assert plans["meta"]["switches"] == ["shared_tool_keys"]


# --- argument_sources ------------------------------------------------------------------------------------

def conversation(task_id, trial, *items):
    """A saved simulation from ("customer", text), ("agent", text) and (role, tool, arguments, result) items."""
    messages = [{"role": "assistant", "content": "Hi!", "tool_calls": None}]
    for i, item in enumerate(items):
        if item[0] in ("customer", "agent"):
            messages.append({"role": "user" if item[0] == "customer" else "assistant", "content": item[1], "tool_calls": None})
            continue
        role, name, arguments, result = item
        call_id = f"{task_id}-{trial}-{i}"
        messages.append({"role": role, "content": None, "tool_calls": [{"id": call_id, "name": name, "arguments": arguments}]})
        messages.append({"role": "tool", "id": call_id, "content": result, "error": False})
    return {"task_id": task_id, "trial": trial, "reward_info": {"reward": 1.0}, "messages": messages}


def lookup(tool, result, **arguments):
    return ("assistant", tool, arguments, result)


def wrapped(item, result):
    role, name, arguments = item
    return (role, name, arguments, result)


def dispute_run(trial, paced, txn="txn_77", name="Ann Lee"):
    """Look-ups, then the customer files two disputes, with or without the agent speaking in between."""
    files = [wrapped(call(DISPUTE, actor="user", user_id="u_123", transaction_id=txn), "filed"),
             wrapped(call(DISPUTE, actor="user", user_id="u_123", transaction_id="txn_88"), "filed")]
    return conversation(
        "task_010", trial,
        ("customer", f"I am {name} and I was not paid my cash back"),
        lookup("get_user_information_by_name", "user_id: u_123", customer_name=name),
        lookup("get_current_time", "2025-11-14 03:40:00 EST"),
        lookup("log_verification", "logged", user_id="u_123", time_verified="2025-11-14 03:40:00 EST"),
        lookup("get_credit_card_transactions_by_user", f"{txn}: 12 points, txn_88: 3 points", user_id="u_123"),
        wrapped(give(DISPUTE), "given"),
        files[0], *([("agent", "Thanks. Now the second one.")] if paced else []), files[1],
    )


DISPUTE_RUNS = [dispute_run(0, paced=True), dispute_run(1, paced=False, txn="txn_55", name="Bo Park")]
LOGS = mutates.__self__ | {"log_verification"}  # log_verification changes state, as in the banking tools


@pytest.fixture
def no_banking_text(monkeypatch):
    """The fake tools list no options and no document holds their values."""
    monkeypatch.setattr(plan_cache, "tool_options", lambda tool, argument: frozenset({"express", "standard"}) if argument == "speed" else frozenset())
    monkeypatch.setattr(plan_cache, "documents_text", lambda: "Fees: a replacement costs 25.00 under code FEE-REPL.")


def test_values_are_recognised_standing_alone_and_numbers_only_as_amounts():
    assert mentions("txn_77", "id txn_77: 12 points") and not mentions("txn_7", "id txn_77")
    assert mentions("05", "Record ID: 05    account_id: 05") and not mentions("05", "born 05/12/1991")
    assert mentions(40.5, "balance $40.50") and mentions(1000, "limit 1,000.00") and mentions(25.0, "costs $25") and mentions(3.5, "amount: -3.5")
    # each of these was matched in the train runs of 2026-12-02 before a bare integer stopped counting
    assert not mentions(25.0, "costs 25 dollars") and not mentions(14.0, "14. Record ID: btxn_7") and not mentions(5.0, "id e3f4a5b6c7")
    assert not mentions(400, "from $4,000 to $4,400") and not mentions(0, '"pin_attempts_remaining": 0, "fee": $0.00')
    assert not mentions(14, "2025-11-14 03:40:00 EST") and not mentions(3, "3.5%") and not mentions(40, "03:40")


def test_each_argument_value_is_traced_to_where_it_was_first_seen(no_banking_text):
    saved = conversation(
        "task_011", 0,
        ("customer", "My card ending 4242 is lost, send it express please"),
        lookup("get_credit_card_accounts_by_user", "card cc_9 balance 40.50", user_id="u_1"),
        lookup("KB_search", "Replacement fee 25.00", query="fee"),
        wrapped(call(ORDER, card_id="cc_9", speed="express", fee=25.0, code="FEE-REPL", rush=True, total=65.5, note="lost card", last4="4242"), "ordered"),
    )
    origins = [e["origin"] for e in evidence(saved, LOGS.__contains__)]
    assert len(origins) == 2 and origins[0] is None  # the look-up; the search is not a step
    assert origins[1] == {  # the fee was in the search result, the code only in the knowledge base
        "card_id": "from get_credit_card_accounts_by_user", "speed": "an option the tool lists", "fee": "from a document",
        "code": "from a document", "rush": "yes-no", "total": "computed by the agent", "note": "written by the agent",
        "last4": "said by the customer",
    }
    # A number that only the knowledge base holds is not traced to it: every usual amount is in some document.
    assert plan_cache.origin(ORDER, "fee", 25.0, []) == "computed by the agent"


def test_argument_sources_count_conversations_and_list_required_look_ups_without_any_value(no_banking_text):
    # The pay run has no transactions look-up, so that look-up is not a common step.
    plans, _ = build(DISPUTE_RUNS + [sim("task_001", 0, *VERIFY, unlock(PAY), call(PAY, amount=1))], ONTOLOGY, LOGS.__contains__,
                     switches=["argument_sources"])
    filed = plans["fragments"]["doc_b#1"]["steps"][-1]
    assert (filed["actor"], filed["via"], filed["tool"]) == ("customer", "call", DISPUTE)
    assert filed["source_runs"] == 2 and filed["sources"] == {
        "user_id": {"from get_user_information_by_name": 2}, "transaction_id": {"from get_credit_card_transactions_by_user": 2},
    }
    # get_user_information_by_name is a common step, so only the transactions look-up is listed as required.
    assert filed["look_up_first"] == ["get_credit_card_transactions_by_user"]
    logged = plans["common"]["steps"][-1]
    # The pay run's tools answered "done", so its time was not seen before the call.
    assert logged["tool"] == "log_verification" and logged["sources"]["time_verified"] == {"from get_current_time": 2, "computed by the agent": 1}
    assert logged["look_up_first"] == []
    block = render(plans, ["doc_b#1"], common=True)
    assert plan_cache.SOURCES_NOTE in block
    assert "Procedure: File a dispute (source document: \"Title B\", doc_b)\nLook up first (required): get_credit_card_transactions_by_user\nSteps, from" in block
    assert "   values, in 2 conversation(s):\n     user_id: from get_user_information_by_name (2)\n     transaction_id: from get_credit_card_transactions_by_user (2)" in block
    assert "     time_verified: from get_current_time (2), computed by the agent (1)" in block
    stored = json.dumps({key: plans[key] for key in ("common", "fragments")})
    for value in ("txn_77", "txn_55", "txn_88", "u_123", "Ann Lee", "Bo Park", "2025-11-14", "12 points"):
        assert value not in stored and value not in block
    assert "for each record" not in block  # that is ordered_loop's


# --- ordered_loop ------------------------------------------------------------------------------------

def test_ordered_loop_shows_a_repeated_customer_step_one_record_at_a_time(no_banking_text):
    plans, _ = build(DISPUTE_RUNS + [sim("task_001", 0, *VERIFY, unlock(PAY), call(PAY, amount=1), call(PAY, amount=2))],
                     ONTOLOGY, LOGS.__contains__, switches=["ordered_loop"])
    filed = plans["fragments"]["doc_b#1"]["steps"][-1]
    assert filed["per_item"] and filed["loop"] == {"runs": 2, "one_at_a_time": 1}  # the agent spoke between the calls in one run
    assert all("loop" not in step for step in plans["fragments"]["doc_d#1"]["steps"])  # the agent's own repeated calls
    assert all("sources" not in step for f in plans["fragments"].values() for step in f["steps"])  # that is argument_sources'
    block = render(plans, ["doc_b#1"], common=False)
    assert "2. [fixed, per item] for each record, one at a time (1 of the 2 conversation(s) that repeated it went this way):\n" in block
    assert "   a. agent: hand over one record and say which one\n" in block
    assert '   b. customer: call_discoverable_user_tool(discoverable_tool_name="file_dispute_2222", arguments=\'{"user_id": ..., "transaction_id": ...}\')\n' in block
    assert "   c. agent: confirm the result the customer reports, then go on to the next record" in block


# --- common_steps_always ---------------------------------------------------------------------------------

def v2_agent(*answers, switches=("common_steps_always",)):
    plans, _ = build(RUNS, ONTOLOGY, mutates, switches=switches)
    resolver = FixedResolver(*answers)
    agent = PlanCacheAgent(tools=[], domain_policy="policy", llm="model", plans=plans, resolver=resolver)
    return agent, plans, agent.get_init_state([GREETING])


def test_common_steps_always_come_at_the_first_utterance_on_a_miss_and_never_twice(monkeypatch):
    model = Model(monkeypatch, says("one"), says("two"), says("three"))
    agent, plans, state = v2_agent([], ["doc_d#1"], ["doc_d#1", "doc_a#1"])
    first, state = agent.generate_next_message(customer("Hello"), state)
    second, state = agent.generate_next_message(customer("I want to pay my card"), state)
    third, state = agent.generate_next_message(customer("and order a new one"), state)
    assert model.requests[0][-1] == ("UserMessage", "Hello\n\n" + render(plans, [], common=True))
    assert "Common steps" in model.requests[0][-1][1] and "Procedure:" not in model.requests[0][-1][1]
    assert model.requests[1][-1] == ("UserMessage", "I want to pay my card\n\n" + render(plans, ["doc_d#1"], common=False))
    assert model.requests[2][-1] == ("UserMessage", "and order a new one\n\n" + render(plans, ["doc_a#1"], common=False))
    assert [r.raw_data["plan_cache"]["common"] for r in (first, second, third)] == [True, False, False]
    assert (first.raw_data["plan_cache"]["hit"], first.raw_data["plan_cache"]["shown"]) == ("none", [])


def test_common_steps_always_with_a_hit_at_the_first_utterance_is_the_v1_block(monkeypatch):
    model = Model(monkeypatch, says("one"), says("two"))
    agent, plans, state = v2_agent(["doc_d#1"], [])
    _, state = agent.generate_next_message(customer("I want to pay my card"), state)
    second, _ = agent.generate_next_message(customer("thanks"), state)
    assert model.requests[0][-1] == ("UserMessage", "I want to pay my card\n\n" + render(plans, ["doc_d#1"], common=True))
    assert model.requests[1][-1] == ("UserMessage", "thanks") and second.raw_data["plan_cache"]["common"] is False


def test_without_the_switch_a_first_miss_still_adds_nothing(monkeypatch):
    model = Model(monkeypatch, says("one"))
    agent, _, state = v2_agent([], switches=("shared_tool_keys", "argument_sources", "ordered_loop"))
    reply, _ = agent.generate_next_message(customer("Hello"), state)
    assert model.requests[0][-1] == ("UserMessage", "Hello") and "common" not in reply.raw_data["plan_cache"]


# --- the build command -----------------------------------------------------------------------------------

def test_the_build_command_turns_on_one_switch_or_all_four(tmp_path, monkeypatch):
    path = tmp_path / "split.json"
    path.write_text(json.dumps({"train": ["task_001", "task_002", "task_003"], "test": []}))
    monkeypatch.setattr(plan_cache, "SPLIT_PATH", path)
    ontology, results = tmp_path / "ontology.json", tmp_path / "results.json"
    ontology.write_text(json.dumps(ONTOLOGY))
    results.write_text(json.dumps({"simulations": RUNS}))
    monkeypatch.setattr(plan_cache, "ONTOLOGY_PATH", ontology)
    for flags, expected in ((["--ordered-loop"], ["ordered_loop"]), (["--v2"], list(SWITCHES)), ([], None)):
        out = tmp_path / "-".join(flags or ["v1"])
        monkeypatch.setattr(sys, "argv", ["plan_cache", "build", str(results), "--out", str(out), *flags])
        plan_cache.main()
        assert plan_cache.load(out, "plans.json")["meta"].get("switches") == expected
    with pytest.raises(ValueError, match="unknown switches"):
        build(RUNS, ONTOLOGY, mutates, switches=["typo"])
