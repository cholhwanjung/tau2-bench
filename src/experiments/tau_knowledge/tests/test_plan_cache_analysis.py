"""Analysis of the plan-cache experiment, on synthetic simulations shaped like tau2's results.json."""

import json
import math
from collections import Counter

import pytest

from experiments.tau_knowledge import plan_cache_analysis as pca
from experiments.tau_knowledge.plan_cache_analysis import (
    agreement, break_even, calls, changes, contrast, estimate, executed, failure, gold_keys, graded_tools, hold_rate, load_arm,
    outcomes, pass_k, per_sim, report, resolver_scores, tool_counts,
)

MODEL = "anthropic/claude-haiku-5-5"
DISPUTE = "submit_cash_back_dispute_0589"  # customer-side discoverable tool that changes state
HISTORY = "get_user_dispute_history_7291"  # agent-side discoverable tool that only reads


def verify():
    return ("assistant", "log_verification", {"user_id": "u1", "name": "A"}, "Verification logged successfully.")


def give():
    return ("assistant", "give_discoverable_user_tool", {"discoverable_tool_name": DISPUTE}, "Tool given to user")


def dispute(transaction, result="Dispute submitted."):
    arguments = {"discoverable_tool_name": DISPUTE, "arguments": json.dumps({"user_id": "u1", "transaction_id": transaction})}
    return ("user", "call_discoverable_user_tool", arguments, result)


def history():
    return ("assistant", "call_discoverable_agent_tool", {"agent_tool_name": HISTORY, "arguments": '{"user_id": "u1"}'}, "No disputes.")


def transfer():
    return ("assistant", "transfer_to_human_agents", {"summary": "s"}, "Transfer successful")


def search(*doc_ids):
    return ("assistant", "KB_search", {"query": "q"}, "".join(f"{i}. Title\n   ID: {d}\n   Score: 0.5\n   Content: text\n" for i, d in enumerate(doc_ids, 1)))


def actions(*steps):
    return [(name, arguments) for _, name, arguments, _ in steps]


def task(task_id, *steps):
    gold = [{"name": name, "arguments": arguments, "requestor": requestor} for requestor, name, arguments, _ in steps]
    return {"id": task_id, "required_documents": ["doc_a", "doc_b"], "evaluation_criteria": {"actions": gold}}


def run(task_id, trial, passed, *steps, seconds=2.0, error_at=()):
    """A saved simulation: one message per step, each followed by its tool result."""
    messages = [{"role": "assistant", "content": "Hi!", "tool_calls": None, "usage": None}]
    for i, (requestor, name, arguments, result) in enumerate(steps):
        call_id = f"{task_id}-{trial}-{i}"
        message = {"role": requestor, "content": None, "tool_calls": [{"id": call_id, "name": name, "arguments": arguments, "requestor": requestor}]}
        if requestor == "assistant":
            message.update(
                usage={"prompt_tokens": 1000, "completion_tokens": 100}, generation_time_seconds=seconds,
                raw_data={"usage": {"prompt_tokens_details": {"cached_tokens": 600}}},
            )
        messages += [message, {"role": "tool", "id": call_id, "content": result, "requestor": requestor, "error": i in error_at}]
    return {
        "task_id": task_id, "trial": trial, "reward_info": {"reward": 1.0 if passed else 0.0}, "termination_reason": "user_stop",
        "duration": 30.0, "agent_cost": 0.002, "user_cost": 0.001, "messages": messages,
    }


# t1: four disputes. Train task_021 has the same tools with two disputes (strata.json: its contrast task).
T1 = task("t1", verify(), give(), dispute("txn_1"), dispute("txn_2"), dispute("txn_3"), dispute("txn_4"))
T2 = task("t2", verify(), history())
STRATA = {"t1": {"stratum": "A", "repeats_differ": True, "contrast": ["task_021"]}, "t2": {"stratum": "B", "repeats_differ": False, "contrast": []}}
ALL_FOUR = (search("doc_a"), verify(), give(), dispute("txn_1"), dispute("txn_2"), dispute("txn_3"), dispute("txn_4"))
TWO_ONLY = (search("doc_a", "doc_b"), verify(), give(), dispute("txn_1"), dispute("txn_2"))


def test_calls_resolve_wrappers_and_drop_access_steps():
    got = calls(actions(verify(), give(), dispute("txn_1"), history(), transfer()))
    assert [(tool, discoverable) for tool, _, discoverable in got] == [
        ("log_verification", False), (DISPUTE, True), (HISTORY, True), ("transfer_to_human_agents", False),
    ]
    assert got[1][1] == {"user_id": "u1", "transaction_id": "txn_1"}


def test_state_changing_calls_exclude_reads_and_transfers():
    got = changes(actions(verify(), give(), dispute("txn_1"), dispute("txn_1"), history(), transfer(), search("doc_a")))
    assert tool_counts(got) == {"log_verification": 1, DISPUTE: 2}
    assert graded_tools(actions(verify(), dispute("txn_1"), history(), transfer(), search("doc_a"))) == {"log_verification", DISPUTE, HISTORY}


def test_whole_numbers_match_as_int_or_float():
    def pay(amount):
        return [("call_discoverable_agent_tool", {"agent_tool_name": "apply_checking_account_credit_5829", "arguments": json.dumps({"amount": amount})})]
    assert changes(pay(100)) == changes(pay(100.0)) != changes(pay(100.5))


def test_a_call_counts_only_when_its_result_is_not_an_error():
    sim = run("t1", 0, False, verify(), dispute("txn_1", "Error: Transaction not found."), dispute("txn_2"), dispute("txn_3"), error_at=(3,))
    sim["messages"].append({"role": "user", "content": None, "tool_calls": [{"id": "no-result", "name": "submit_referral", "arguments": {}, "requestor": "user"}]})
    assert [(name, a.get("arguments")) for name, a in executed(sim)] == [
        ("log_verification", None), ("call_discoverable_user_tool", '{"user_id": "u1", "transaction_id": "txn_2"}'),
    ]


def test_failure_kinds():
    gold = changes(actions(verify(), dispute("txn_1"), dispute("txn_2")))
    kind = lambda *steps, transferred=False: failure(gold, changes(actions(*steps)), transferred)
    assert kind(verify(), dispute("txn_1"), dispute("txn_2"), dispute("txn_3")) == "wrong action"
    assert kind(verify(), dispute("txn_1"), dispute("txn_9")) == "wrong arguments"
    assert kind(verify(), dispute("txn_1"), transferred=True) == "transfer"
    assert kind(verify(), dispute("txn_1")) == "incomplete"
    assert kind() == "incomplete"


def test_row_reports_latency_cost_recall_and_misapplication():
    train_counts = [Counter({"log_verification": 1, DISPUTE: 2})]
    copied = pca.row(T1, run("t1", 0, False, *TWO_ONLY, seconds=1.5), MODEL, STRATA["t1"], train_counts)
    assert copied["failure"] == "incomplete" and copied["misapplied"] is True
    assert copied["agent_latency"] == pytest.approx(3 * 1.5)  # search, verification, give
    assert copied["agent_cost_uncached"] == pytest.approx(3 * (1000 * 0.10e-6 + 100 * 0.50e-6))
    assert copied["agent_cached_tokens"] == 1800 and copied["agent_prompt_tokens"] == 3000
    assert copied["recall"] == 1.0 and copied["search_calls"] == 1
    assert (copied["excess_tools"], copied["missing_tools"]) == (0, 0)

    other = pca.row(T1, run("t1", 1, False, verify(), history(), transfer()), MODEL, STRATA["t1"], train_counts)
    assert other["failure"] == "transfer" and other["misapplied"] is False
    assert (other["excess_tools"], other["missing_tools"]) == (1, 1)  # read the history; never disputed

    passed = pca.row(T1, run("t1", 2, True, *ALL_FOUR), MODEL, STRATA["t1"], train_counts)
    assert passed["failure"] is None and passed["misapplied"] is None and passed["stratum"] == "A"
    # a contrast train task with the same counts as the task's own gold cannot show a misapplication
    same = pca.row(T1, run("t1", 3, False, verify()), MODEL, STRATA["t1"], [tool_counts(changes(pca.gold_actions(T1)))])
    assert same["misapplied"] is None


# The procedure list of plans.json: what the resolver chooses from and what a correct run is cached under.
PROCEDURES = {
    "p_dispute#1": {"name": "Submit a cash back dispute", "trigger": "", "tools": [DISPUTE]},
    "p_history#1": {"name": "Check dispute history", "trigger": "", "tools": [HISTORY]},
    "p_other#1": {"name": "Order a card", "trigger": "", "tools": ["order_card_1111"]},
    "p_advice#1": {"name": "Recommend an account", "trigger": "", "tools": []},
}


def looked_up(sim, *events):
    """The simulation with one look-up record on each of its first assistant messages, as plan_agents.py leaves them."""
    answers = [m for m in sim["messages"] if m["role"] == "assistant" and m.get("raw_data")]
    for message, event in zip(answers, events):
        message["raw_data"]["plan_cache"] = event
    return sim


def resolver_call(resolved, shown, cost=0.001, seconds=0.5):
    return {"resolved": resolved, "hit": "recorded per call, not read", "shown": shown, "cost": cost, "seconds": seconds}


def test_the_resolver_is_scored_against_the_procedures_of_the_gold_tools():
    assert gold_keys(T1, PROCEDURES) == [frozenset({"p_dispute#1"})] and gold_keys(T2, PROCEDURES) == [frozenset({"p_history#1"})]
    keys = gold_keys(T1, PROCEDURES)
    # A procedure that names no tool can never be a key, so it does not count against precision.
    assert resolver_scores({"p_dispute#1", "p_other#1", "p_advice#1"}, keys, PROCEDURES) == (0.5, 1.0)
    assert resolver_scores({"p_advice#1"}, keys, PROCEDURES) == (None, 0.0)
    assert resolver_scores({"p_other#1"}, [], PROCEDURES) == (0.0, None)  # a task with base tools only has no key


def test_row_adds_the_look_ups_to_cost_and_latency_and_reports_the_hit():
    sim = looked_up(run("t1", 0, True, *ALL_FOUR), resolver_call(["p_dispute#1"], ["p_dispute#1"]), resolver_call(["p_dispute#1", "p_other#1"], []))
    got = pca.row(T1, sim, MODEL, STRATA["t1"], [], PROCEDURES)
    assert (got["lookup_cost"], got["lookup_latency"]) == (pytest.approx(0.002), pytest.approx(1.0))
    assert got["task_cost"] == pytest.approx(0.004) and got["task_latency"] == pytest.approx(got["agent_latency"] + 1.0)
    assert (got["hit"], got["resolved"], got["shown"]) == ("some", 2, 1)  # a fragment for one of the two resolved procedures
    assert (got["resolver_precision"], got["resolver_recall"]) == (0.5, 1.0)
    # A resolved procedure that names no tool cannot have a fragment and does not make the hit partial.
    whole = pca.row(T1, looked_up(run("t1", 1, True, *ALL_FOUR), resolver_call(["p_dispute#1", "p_advice#1"], ["p_dispute#1"])), MODEL, STRATA["t1"], [], PROCEDURES)
    missed = pca.row(T1, looked_up(run("t1", 2, True, *ALL_FOUR), resolver_call(["p_other#1"], [])), MODEL, STRATA["t1"], [], PROCEDURES)
    assert (whole["hit"], missed["hit"]) == ("all", "none")
    # No look-up: the totals are the agent's own. A raw replay has a look-up time and no hit kind.
    plain = pca.row(T1, run("t1", 3, True, *ALL_FOUR), MODEL, STRATA["t1"], [], PROCEDURES)
    assert (plain["hit"], plain["lookup_cost"], plain["task_cost"], plain["resolver_recall"]) == (None, 0, plain["agent_cost"], None)
    replayed = pca.row(T1, looked_up(run("t1", 4, True, *ALL_FOUR), {"replayed": "task_021/0", "cost": 0.0, "seconds": 0.3}), MODEL, STRATA["t1"], [])
    assert (replayed["hit"], replayed["lookup_latency"]) == (None, pytest.approx(0.3))


def test_break_even_is_the_build_cost_over_the_saving_per_task():
    assert break_even(17.0, 0.097, 0.012) == pytest.approx(200)
    assert break_even(17.0, 0.012, 0.012) is None and break_even(17.0, 0.010, 0.012) is None


def rows(*passes, calls_of=None):
    return [{"success": p, "calls": (calls_of or {}).get(i, [])} for i, p in enumerate(passes)]


def test_pass_k_hold_rate_outcomes_and_agreement():
    groups = [rows(True, False, False, True), rows(True, True, True, True), rows(False, False, False, False)]
    assert pass_k(1)(groups) == pytest.approx((0.5 + 1 + 0) / 3)
    assert pass_k(2)(groups) == pytest.approx((1 / 6 + 1 + 0) / 3)
    assert pass_k(4)(groups) == pytest.approx(1 / 3)
    # pass at t: task 1 trials 0 (then fail), task 2 trials 0-2 (then pass): 3 of 4 held
    assert hold_rate(groups) == pytest.approx(3 / 4)
    assert math.isnan(hold_rate([rows(False, False)]))
    assert outcomes(groups) == {"mixed": 1, "always pass": 1, "always fail": 1}
    assert math.isnan(pass_k(4)([rows(True, True)]))  # fewer than 4 trials
    same, other = [("a", "{}")], [("a", '{"x": 1}')]
    assert agreement([rows(True, True, True, calls_of={0: same, 1: same, 2: other})]) == pytest.approx(1 / 3)


def test_estimate_and_contrast_bootstrap_over_tasks():
    arm_a = {"t1": rows(True, False), "t2": rows(False, False), "t3": rows(True, True)}
    arm_b = {"t1": rows(True, True), "t2": rows(True, False), "t3": rows(True, True), "only_b": rows(False, False)}
    value, (low, high) = estimate(arm_a, pass_k(1))
    assert value == pytest.approx(0.5) and 0 <= low <= value <= high <= 1
    assert math.isnan(estimate(arm_a, pass_k(1), [])[0])  # no tasks
    diff, (low, high), n = contrast(arm_a, arm_b, pass_k(1))
    assert n == 3 and diff == pytest.approx(1 / 3) and 0 <= low <= diff <= high
    assert contrast(arm_a, arm_a, pass_k(1))[:2] == (0, (0, 0))
    cost_a = {"t1": [{"agent_cost": 0.02}], "t2": [{"agent_cost": 0.02}]}
    cost_b = {"t1": [{"agent_cost": 0.01}], "t2": [{"agent_cost": 0.01}]}
    assert contrast(cost_a, cost_b, per_sim("agent_cost"), relative=True)[:2] == (pytest.approx(-0.5), (pytest.approx(-0.5), pytest.approx(-0.5)))


@pytest.fixture
def results(tmp_path):
    def write(name, sims, retrieval_kwargs=None):
        path = tmp_path / f"{name}.json"
        info = {"agent_info": {"llm": MODEL, "llm_args": {}}, "user_info": {"llm": MODEL}, "retrieval_config": "openai_embeddings", "retrieval_config_kwargs": retrieval_kwargs}
        path.write_text(json.dumps({"info": info, "tasks": [T1, T2], "simulations": sims}))
        return str(path)

    good2, bad2 = (verify(), history()), (verify(),)
    baseline = [run("t1", 0, True, *ALL_FOUR), run("t1", 1, False, *TWO_ONLY), run("t1", 2, False, verify(), transfer()), run("t1", 3, True, *ALL_FOUR)]
    baseline += [run("t2", i, False, *bad2) for i in range(4)]
    baseline.append({"task_id": "t2", "trial": 4, "termination_reason": "infrastructure_error", "messages": []})
    ontology = [run("t1", i, True, *ALL_FOUR, seconds=1.0) for i in range(4)]
    ontology += [run("t2", 0, True, *good2), run("t2", 1, True, *good2), run("t2", 2, False, *bad2), run("t2", 3, False, *bad2)]
    return write("A0", baseline), write("A1", ontology, {"ontology_dir": "x"})


def test_load_arm_groups_by_task_and_reads_the_contrast_train_gold(results):
    arm, infra, info = load_arm(results[0], STRATA)
    assert infra == 1 and info["agent_info"]["llm"] == MODEL
    assert [[r["trial"] for r in arm[t]] for t in ("t1", "t2")] == [[0, 1, 2, 3], [0, 1, 2, 3]]
    assert [r["failure"] for r in arm["t1"]] == [None, "incomplete", "transfer", None]
    assert [r["misapplied"] for r in arm["t1"]] == [None, True, False, None]  # two disputes: what train task_021 does
    assert [r["recall"] for r in arm["t2"]] == [0.0] * 4  # a search arm: not searching counts as recall 0


def test_report_end_to_end(results):
    arms, infra, infos = {}, {}, {}
    for name, path in zip(("A0", "A1"), results):
        arms[name], infra[name], infos[name] = load_arm(path, STRATA)
    text = report(arms, infra, infos)
    line = lambda label: next(l for l in text.splitlines() if l.startswith(f"| {label} |"))
    cells = lambda label: [c.strip().split(" ")[0] for c in line(label).split("|")[2:-1]]
    assert cells("pass^1") == ["0.250", "0.750"] and cells("pass^4") == ["0.000", "0.500"]
    assert cells("hold rate") == ["0.000", "0.800"]
    assert cells("tasks: always pass") == ["0", "1"] and cells("tasks: mixed") == ["1", "1"] and cells("tasks: always fail") == ["1", "0"]
    assert cells("infrastructure errors excluded") == ["1", "0"]
    # agent seconds per simulation: A0 6 6 4 6 2 2 2 2, A1 3 3 3 3 4 4 2 2
    assert cells("agent latency, median (s)") == ["3.0", "3.0"] and cells("agent latency, p90 (s)") == ["6.0", "4.0"]
    assert cells("cache read share of agent prompt tokens") == ["0.600", "0.600"]
    assert line("misapplied / failed on contrast tasks").split("|")[2:-1] == [" 1 / 2 (0.500) ", " 0 / 0 "]
    assert line("harmful (wrong action or arguments) / failed").split("|")[2].strip() == "0 / 6 (0.000)"
    assert "| A same sequence as a train task | 1 | 0.500 [" in text and "| B new sequence" in text
    contrast_rows = [l for l in text.splitlines() if l.startswith("| A1 - A0 |")]
    assert any("| pass^1 | 0.500 |" in l for l in contrast_rows) and any("| pass^1, stratum B | 0.500 |" in l for l in contrast_rows)
    assert "| t1 | A | 2/4 | 4/4 |" in text and "| t2 | B | 0/4 | 2/4 |" in text
    assert 'retrieval=openai_embeddings {"ontology_dir": "x"}' in text


def test_the_plan_cache_arm_is_contrasted_with_the_large_model_baseline(results):
    arms, infra, infos = {}, {}, {}
    for name, path in zip(("S0", "A2"), results):
        arms[name], infra[name], infos[name] = load_arm(path, STRATA)
    rows = [l for l in report(arms, infra, infos).splitlines() if l.startswith("| A2 - S0 |")]
    assert any("| pass^1 | 0.500 |" in l for l in rows)
    assert any("| agent + look-up cost, mean, relative |" in l for l in rows) and any("| agent + look-up latency, median, relative |" in l for l in rows)


def test_report_shows_the_look_ups_and_the_break_even(results, tmp_path):
    sims = [looked_up(run("t1", i, True, *ALL_FOUR), resolver_call(["p_dispute#1"], ["p_dispute#1"])) for i in range(2)]
    sims += [looked_up(run("t2", i, False, verify()), resolver_call(["p_other#1", "p_advice#1"], [])) for i in range(2)]
    path = tmp_path / "A2.json"
    info = {"agent_info": {"llm": MODEL, "llm_args": {}}, "user_info": {"llm": MODEL}, "retrieval_config": "openai_embeddings", "retrieval_config_kwargs": None}
    path.write_text(json.dumps({"info": info, "tasks": [T1, T2], "simulations": sims}))
    arms, infra, infos = {}, {}, {}
    for name, source in (("A0", results[0]), ("A2", str(path))):
        arms[name], infra[name], infos[name] = load_arm(source, STRATA, PROCEDURES)
    text = report(arms, infra, infos, build_cost=17.0)
    line = lambda label: next(l for l in text.splitlines() if l.startswith(f"| {label} |"))
    assert "## 7. Plan cache look-ups" in text and "| metric | A2 |" in text  # only the arm that looked anything up
    assert line("simulations with a fragment for all of the resolved procedures").split("|")[2].strip() == "2 / 4 (0.500)"
    assert line("simulations with a fragment for none of the resolved procedures").split("|")[2].strip() == "2 / 4 (0.500)"
    assert line("resolver precision").split("|")[2].strip() == "0.500" and line("resolver recall").split("|")[2].strip() == "0.500"
    assert line("pass^1 when the hit is all").split("|")[2].strip() == "1.000" and line("pass^1 when the hit is none").split("|")[2].strip() == "0.000"
    assert [c.strip() for c in line("look-up cost, mean ($)").split("|")[2:-1]] == ["0.0000", "0.0010"]
    assert [c.strip() for c in line("agent + look-up cost, mean ($)").split("|")[2:-1]] == ["0.0020", "0.0030"]
    assert "Break-even of A2 against A0: build cost $17.00 / ($0.0020 - $0.0030 per task) = never: A2 does not cost less per task" in text
    assert "Plan cache look-ups" not in report({"A0": arms["A0"]}, infra, infos)
    # Both tasks have a discoverable gold tool that a procedure names, so both have a key.
    assert [r["keyed"] for r in arms["A2"]["t1"]] == [True, True]
    assert next(l for l in text.splitlines() if "| pass^1, tasks with a procedure key |" in l).split("|")[-2].strip() == "2"
    unkeyed = pca.row(T1, run("t1", 0, True, *ALL_FOUR), MODEL, STRATA["t1"], [], {"p_other#1": PROCEDURES["p_other#1"]})
    assert unkeyed["keyed"] is False and pca.row(T1, run("t1", 0, True, *ALL_FOUR), MODEL, STRATA["t1"], [])["keyed"] is None
