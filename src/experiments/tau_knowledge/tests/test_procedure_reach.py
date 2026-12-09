"""procedure_reach: the key of a task from gold, the slot requests, and the outcome of a replay. Train tasks only,
no model call; the checks on the plan cache are skipped where it is not on disk."""
import copy
import json
from pathlib import Path

import pytest

from experiments.tau_knowledge import plan_cache as pc
from experiments.tau_knowledge import procedure_graph as pg
from experiments.tau_knowledge import procedure_reach as reach

PLANS = Path("experiment-notes/plan-cache/corrected-v2")
SEED = pg.load(Path(reach.__file__).with_name("procedure_graphs_seed.json"))
CARD = "doc_credit_cards_credit_card_replacements_001#1"
CREDIT, REPORT, HISTORY = (f"doc_bank_accounts_bank_accounts_(general)_{number}#1" for number in ("043", "044", "018"))
LOOKUP = {"name": "x", "needs": ["verify"], "nodes": [{"id": "accounts", "tool": "get_all_user_accounts_by_user_id_3847", "args": {"user_id": "user['user_id']"}}]}


@pytest.fixture(scope="module")
def cache():
    if not (PLANS / "plans.json").exists():
        pytest.skip("the plan cache is not on disk")
    entries = {"verify": SEED["entries"]["verify"], CARD: SEED["entries"][CARD], **{pid: LOOKUP for pid in (CREDIT, REPORT, HISTORY)}}
    return reach.Cache(pc.load(PLANS, "plans.json"), {"entries": entries})


@pytest.fixture(scope="module")
def train():
    return reach.tasks("train")


def test_the_key_of_a_task_has_its_promoted_fragments_by_unit_in_the_order_of_gold(cache, train):
    assert reach.key(train["task_094"], cache) == [[CREDIT, REPORT], [HISTORY]]  # the two share their steps and tasks
    assert reach.key(train["task_036"], cache) == [[CARD]]
    without = reach.Cache(cache.plans, {"entries": {pid: entry for pid, entry in cache.graphs["entries"].items() if pid != CREDIT}})
    assert reach.key(train["task_094"], without) == [[REPORT], [HISTORY]]


def test_a_task_is_covered_when_the_fragments_of_its_key_have_every_graded_gold_tool(cache, train):
    assert [reach.covered(train[task_id], cache) for task_id in ("task_036", "task_094", "task_067")] == ["covered", "covered", "not covered"]  # 067 applies for a card: no fragment has that


def test_verify_starts_with_the_fields_of_golds_verification(train):
    assert reach.verified(train["task_036"]) == {"customer_name": "Fatima Al-Hassan", "date_of_birth": "12/05/1993", "email": "coffeelover_fati@protonmail.com", "phone_number": "313-555-0246", "address": "1923 Oak Park Boulevard, Detroit, MI 48226"}
    assert reach.verified({"evaluation_criteria": {"actions": []}}) is None


def test_a_request_has_the_customers_instructions_and_golds_calls_with_their_answers_then_the_entry(train):
    task = train["task_036"]
    text = reach.system(task)
    assert text.startswith(reach.INSTRUCTIONS) and task["user_scenario"]["instructions"] in text
    assert 'agent calls order_replacement_credit_card_7291({"credit_card_account_id": "cc_890389b165_silver"' in text and "answer to order_replacement_credit_card_7291:\n" in text
    assert "unlock_discoverable_agent_tool" not in text
    asked = reach.request("task_036", CARD, SEED["entries"][CARD])
    assert asked.startswith(f"Fill in the slots of entry {CARD} for conversation task_036.\n") and '"card_type"' in asked


def test_an_answer_is_one_set_of_slot_values_per_time_the_entry_runs():
    entry = {"slots": {"card_type": "", "reason": ""}}
    once = [{"card_type": "Silver Rewards Card", "reason": "lost"}]
    assert reach.slot_sets(json.dumps(once), entry) == once and reach.slot_sets("It is not carried out.\n[]", entry) == []
    assert reach.slot_sets("Twice:\n```json\n" + json.dumps(once * 2) + "\n```", entry) == once * 2
    assert reach.slot_sets('[{"card_type": "Silver Rewards Card"}]', entry) is None and reach.slot_sets("no array", entry) is None
    assert reach.slot_sets("Not [] here: it is carried out [once].\n" + json.dumps(once), entry) == once  # the last array is the answer
    lists = [{"card_type": [], "reason": ["lost", []]}]
    assert reach.slot_sets(json.dumps(lists), entry) == lists  # a list inside the answer is not an answer of its own


def test_the_outcome_of_a_replay_is_a_match_a_harm_a_stop_or_short(cache, train):
    task, slots = train["task_036"], SEED["examples"]["task_036"][1]["slots"]

    def best(sets):
        return reach.reach(task, cache, {CARD: sets})["best"]

    assert best([slots]) == {"entries": [CARD], "outcome": "match", "exact": True, "db_match": True, "stopped": None, "missing": [], "extra": []}
    wrong = best([{**slots, "reason": "lost"}])  # another card is ordered than gold's
    assert wrong["outcome"] == "harm" and [tool for tool, _ in wrong["extra"]] == ["order_replacement_credit_card_7291"]
    assert best([{**slots, "card_type": "Platinum Rewards Card"}])["outcome"] == "stopped"  # the customer has no such card
    assert best([])["outcome"] == "short" and best([])["missing"][0][0] == "order_replacement_credit_card_7291"


def test_of_the_fragments_of_a_unit_the_one_with_the_best_outcome_counts_and_the_first_is_kept_beside_it(cache, train):
    stops = copy.deepcopy(LOOKUP)
    stops["nodes"].append({"id": "none", "set": "only([])"})
    graphs = {"entries": {**cache.graphs["entries"], REPORT: stops}}
    found = reach.reach(train["task_094"], reach.Cache(cache.plans, graphs), {CREDIT: [{}], REPORT: [{}], HISTORY: [{}]})
    assert (found["first"]["entries"], found["first"]["outcome"]) == ([CREDIT, HISTORY], "short")  # look-ups only: gold's credit is not applied
    assert (found["best"]["entries"], found["best"]["outcome"]) == ([REPORT, HISTORY], "stopped")  # an entry that says it cannot go on, before one that ends having done too little



def test_an_earlier_compile_stands_in_for_a_fragment_the_later_one_did_not_promote(tmp_path):
    if not (PLANS / "plans.json").exists():
        pytest.skip("the plan cache is not on disk")

    def compiled(name: str, entry: dict, promoted: bool) -> Path:
        folder = tmp_path / name
        folder.mkdir()
        (folder / "graphs.json").write_text(json.dumps({"entries": {"verify": SEED["entries"]["verify"], CARD: entry}, "examples": {}}))
        (folder / "report.json").write_text(json.dumps({"meta": {"plans": str(PLANS)}, "entries": {CARD: {"promoted": promoted}}}))
        return folder

    first, second = SEED["entries"][CARD], {**SEED["entries"][CARD], "name": "written from wider documents"}
    earlier = compiled("earlier", first, True)
    assert reach.load(compiled("promoted", second, True), earlier).graphs["entries"][CARD] == second
    assert reach.load(compiled("not_promoted", second, False), earlier).graphs["entries"][CARD] == first
    assert list(reach.load(tmp_path / "not_promoted").graphs["entries"]) == ["verify"]
