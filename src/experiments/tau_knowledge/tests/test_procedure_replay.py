"""Replaying procedure graphs against gold (procedure_replay.py): the hand-written graphs on their train tasks, in the real environment."""

import copy
import json
from pathlib import Path

import pytest

from experiments.tau_knowledge import procedure_graph as pg
from experiments.tau_knowledge import procedure_replay as pr
from tau2.domains.banking_knowledge.utils import KNOWLEDGE_TASK_SET_PATH

SEED = pg.load(Path(pr.__file__).parent / "procedure_graphs_seed.json")
CARD, DISPUTE = "doc_credit_cards_credit_card_replacements_001#1", "doc_credit_cards_credit_cards_(general)_003#1"
ORDER = "order_replacement_credit_card_7291"
STOP = "verify.user: " + repr(SEED["entries"]["verify"]["nodes"][2]["set"]) + " raised ValueError: expected one, got "
LOOKUP = {"name": "Look up the accounts", "needs": ["verify"], "nodes": [{"id": "accounts", "tool": "get_all_user_accounts_by_user_id_3847", "args": {"user_id": "user['user_id']"}}]}
LIANG = {"customer_name": "Liang Jinhai", "date_of_birth": "04/12/2002", "email": "jinhai.liang@techventures.com", "phone_number": None, "address": None}  # the customer of task_072


def task(task_id: str) -> dict:
    return json.load(open(Path(KNOWLEDGE_TASK_SET_PATH) / f"{task_id}.json"))


def with_slot(task_id: str, slot: str, value) -> list[dict]:
    """The example activations of a task with one slot of its last entry changed."""
    activations = copy.deepcopy(SEED["examples"][task_id])
    activations[-1]["slots"][slot] = value
    return activations


def test_the_hand_written_examples_are_train_tasks():
    assert set(SEED["examples"]) <= set(json.load(open(pr.SPLIT_PATH))["train"])


def test_the_discoverable_tools_are_those_the_toolkits_mark():
    assert {ORDER, "submit_cash_back_dispute_0589", "get_all_user_accounts_by_user_id_3847"} <= pr.DISCOVERABLE
    assert not {"log_verification", "get_credit_card_accounts_by_user", "apply_for_credit_card", "call_discoverable_agent_tool"} & pr.DISCOVERABLE


@pytest.mark.parametrize("task_id", sorted(SEED["examples"]))
def test_a_hand_written_graph_makes_exactly_the_graded_calls_of_its_train_task(task_id):
    activations = SEED["examples"][task_id]
    result = pr.replay(task(task_id), SEED, activations)
    assert {name: found for name, found in result.items() if name != "calls"} == {
        "exact": True, "db_match": True, "db_corrected": True, "stopped": None, "missing": [], "faults": {activation["entry"]: [] for activation in activations}, "wider": {},
    }
    assert result["calls"][0][2] == "assistant" and all(len(call) == 3 for call in result["calls"])  # name, arguments, who called


def test_every_entry_of_the_seed_is_promoted():
    results, promoted = pr.check(SEED, {task_id: task(task_id) for task_id in SEED["examples"]})
    assert all(result["exact"] for result in results.values())
    assert promoted == {"verify": True, CARD: True, DISPUTE: True}


def test_a_wrong_argument_is_a_fault_of_the_entry_that_made_the_call_and_of_no_other():
    result = pr.replay(task("task_036"), SEED, with_slot("task_036", "reason", "lost"))
    assert (result["exact"], result["db_match"], result["stopped"]) == (False, False, None)
    assert result["faults"]["verify"] == []
    assert [(kind, tool, json.loads(arguments)["reason"]) for kind, tool, arguments in result["faults"][CARD]] == [("extra", ORDER, "lost"), ("missing", ORDER, "fraud_suspected")]
    assert [tool for tool, _ in result["missing"]] == [ORDER]


def test_an_entry_that_stops_is_at_fault_and_what_ran_before_it_still_counts():
    result = pr.replay(task("task_036"), SEED, with_slot("task_036", "card_type", "Gold Rewards Card"))  # the customer has no such card
    assert result["stopped"].startswith(f"{CARD}.card: ") and result["stopped"].endswith("raised ValueError: expected one, got 0")
    assert [fault[0] for fault in result["faults"][CARD]] == ["stopped", "missing"]
    assert result["faults"]["verify"] == [] and [tool for tool, _ in result["missing"]] == [ORDER]  # log_verification was made
    assert not result["exact"]


def test_verification_takes_the_customer_two_of_whose_four_fields_match_what_was_said():
    marcus = {"customer_name": "Marcus Thompson", "date_of_birth": "03/15/1990", "email": "marcus.thompson@techdev.io", "phone_number": None, "address": None}
    assert pr.replay(task("task_087"), SEED, [{"entry": "verify", "slots": marcus}])["faults"] == {"verify": []}  # two customers have this name
    one_field = pr.replay(task("task_087"), SEED, [{"entry": "verify", "slots": {**marcus, "email": None}}])
    assert one_field["stopped"] == STOP + "0"  # one matching field verifies nobody
    other_field = pr.replay(task("task_087"), SEED, [{"entry": "verify", "slots": {**marcus, "email": "marcus.thompson@gmail.com"}}])
    assert other_field["stopped"] == STOP + "0"  # one field of each of the two customers


def test_an_entry_after_one_that_stopped_is_not_started_and_gets_no_verdict_from_the_task():
    activations = [{"entry": "verify", "slots": {**SEED["examples"]["task_036"][0]["slots"], "customer_name": "Nobody"}}, SEED["examples"]["task_036"][1]]
    results, promoted = pr.check({**SEED, "examples": {"task_036": activations}}, {"task_036": task("task_036")})
    assert list(results["task_036"]["faults"]) == ["verify"]
    assert [fault[:2] for fault in results["task_036"]["faults"]["verify"]] == [["stopped", STOP + "0"], ["missing", "log_verification"]]
    assert promoted == {"verify": False, CARD: False, DISPUTE: False}


def test_gold_calls_of_tools_no_entry_covers_leave_the_task_inexact_with_no_entry_at_fault():
    graphs = {**SEED, "examples": {"task_036": SEED["examples"]["task_036"][:1]}}
    results, promoted = pr.check(graphs, {"task_036": task("task_036")})
    assert not results["task_036"]["exact"] and results["task_036"]["faults"] == {"verify": []}
    assert promoted == {"verify": True, CARD: False, DISPUTE: False}  # an entry no example runs is not promoted


def test_a_look_up_gold_makes_may_be_made_again_and_with_other_arguments_it_is_noted_as_wider_and_is_no_fault():
    other = {**LOOKUP, "nodes": [{**LOOKUP["nodes"][0], "args": {"user_id": "'someone_else'"}}]}
    graphs = {"entries": {"verify": SEED["entries"]["verify"], "lookup": LOOKUP, "lookup_again": copy.deepcopy(LOOKUP), "lookup_other": other}}
    assert pg.problems(graphs) == []
    activations = [{"entry": "verify", "slots": LIANG}, *({"entry": entry_id, "slots": {}} for entry_id in ("lookup", "lookup_again", "lookup_other"))]
    result = pr.replay(task("task_072"), graphs, activations)  # gold looks the accounts up once
    assert all(result["faults"][entry_id] == [] for entry_id in ("verify", "lookup", "lookup_again", "lookup_other"))
    assert result["wider"] == {"lookup_other": [["get_all_user_accounts_by_user_id_3847", '{"user_id": "someone_else"}']]}
    assert {tool for tool, _ in result["missing"]} == {"get_bank_account_transactions_9173", "apply_checking_account_credit_5829"}
    widened = {"entries": {**SEED["entries"], "lookup_other": other}, "examples": {"task_036": [*SEED["examples"]["task_036"], {"entry": "lookup_other", "slots": {}}]}}
    results, promoted = pr.check(widened, {"task_036": task("task_036")})  # the task is no longer exact; no entry is at fault
    assert results["task_036"]["wider"] == {} and results["task_036"]["exact"] and promoted["lookup_other"]  # gold never calls this tool: dropped
    assert not results["task_036"]["db_match"] and results["task_036"]["db_corrected"]  # the call left a row, which the corrected grading takes out


def test_when_two_entries_make_the_same_state_change_the_later_one_carries_the_call_beyond_gold():
    tool = "apply_checking_account_credit_5829"
    credit = {"name": "Apply one credit", "slots": {name: name for name in ("account_id", "amount", "credit_type")}}
    credit["nodes"] = [{"id": "applied", "tool": tool, "args": {name: name for name in credit["slots"]}}]
    graphs = {"entries": {"verify": SEED["entries"]["verify"], "credit": credit, "credit_again": copy.deepcopy(credit)}}
    assert pg.problems(graphs) == []
    gold = [json.loads(a["arguments"]["arguments"]) for a in task("task_072")["evaluation_criteria"]["actions"] if a["arguments"].get("agent_tool_name") == tool and "arguments" in a["arguments"]]
    activations = [{"entry": "verify", "slots": LIANG}, {"entry": "credit", "slots": gold[0]}, {"entry": "credit_again", "slots": gold[0]}]
    result = pr.replay(task("task_072"), graphs, activations)  # gold applies this credit once, and another one
    assert [fault[:2] for fault in result["faults"]["credit"]] == [["missing", tool]]  # the other credit, which nothing applied
    assert [fault[:2] for fault in result["faults"]["credit_again"]] == [["extra", tool], ["missing", tool]]
