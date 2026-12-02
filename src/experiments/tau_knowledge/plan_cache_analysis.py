"""Analysis for the ontology and plan-cache experiment on banking_knowledge (PLAN-banking-ontology-plan-cache.md).

usage:
  uv run python -m experiments.tau_knowledge.plan_cache_analysis \
      A0=data/simulations/bk_plan_test_A0_haiku55-none_haiku55-none/results.json A1=... [--out FILE] [--json FILE] \
      [--plans DIR] [--build-cost DOLLARS]

Any arm names work; the contrasts A1-A0, A2-A1, A2-A0, A2-R1, A2-S0 and S0-A0 appear when both arms are
given. S0 is the baseline run with the large model; the other arms run with the small one.
Infrastructure-error simulations are excluded and counted. Intervals are 95% percentile intervals
of a bootstrap over tasks, paired over tasks for a contrast.

Definitions
  pass^k            mean over tasks of C(passes, k) / C(trials, k). With 4 trials pass^4 is the share of
                    tasks passed every time.
  hold rate         P(pass at trial t+1 | pass at trial t), pooled over the consecutive trial pairs of all tasks.
  state-changing call  an executed call of a tool that changes state, with its arguments. A call through a
                    `call_discoverable_*` wrapper counts as the tool it names. Unlocking a tool, giving a tool
                    and transfers to a human are not state changes. A call was executed when its result has
                    neither the error flag nor an error text (the banking tools report failure as text).
                    100 and 100.0 are the same value. Gold `compare_args` is ignored.
  action agreement  share of same-task trial pairs with the same state-changing calls (order ignored).
  failure kinds     for a failed simulation, the first that applies:
                      wrong action     a state-changing tool was executed more often than gold has it
                      wrong arguments  a state-changing call has arguments gold does not have
                      transfer         the conversation was handed to a human
                      incomplete       none of the above
                    harmful = wrong action + wrong arguments.
  misapplication    on the contrast tasks of strata.json: failed simulations whose state-changing tools, with
                    counts, are those of a contrast train task's gold and not the task's own.
  excess / missing tools  among discoverable tools and tools that change state: executed but not in gold /
                    in gold but not executed. The grader records every discoverable tool that was called, so
                    one excess discoverable tool fails the task even when the tool only reads.
  agent cost        the agent's LLM cost per simulation as recorded, prompt caching included. "Uncached" prices
                    the same tokens without caching. Cache read share = prompt tokens read from the cache /
                    prompt tokens.
  agent latency     sum of the agent's generation times in a simulation.
  look-up           what an arm does before the agent answers: the resolver call of the plan-cache arm, the
                    embedding call of the raw-replay arm (plan_agents.py records each one). Its cost and time
                    are added to the agent's wherever arms are compared.
  hit kind          per simulation of the plan-cache arm: the cache had a fragment for all, some or none of
                    the procedures the resolver named during the conversation. Procedures that name no tool
                    are left out: a fragment is made of tool calls, so they cannot have one.
  resolver precision, recall  against the procedures the task's gold discoverable tools belong to (the keys a
                    correct run would be cached under; a tool named by several procedures counts as found when
                    any of them is resolved). Precision is over the resolved procedures that name a tool.
  task with a procedure key  a task whose gold has a discoverable tool that a procedure names. Only these can
                    be hit; a task with base tools only has no key, and the plan-cache arm acts on it as A1.
  break-even        build cost / (baseline cost per task - plan-cache cost per task), in tasks. Build cost is
                    given with --build-cost: the ontology extraction plus the runs that collected successes.
  recall, searches  required documents surfaced by KB_search and search calls, per simulation (analysis.py).
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import random
import statistics as st
from collections import Counter, defaultdict
from pathlib import Path

import litellm

from experiments.tau_knowledge.analysis import INFRA, fmt, sim_metrics
from experiments.tau_knowledge.plan_cache import PLAN_CACHE_DIR, attribute, gold_steps
from experiments.tau_knowledge.strata import LABELS, STRATA_PATH
from tau2.domains.banking_knowledge.tools import KnowledgeTools, KnowledgeUserTools
from tau2.domains.banking_knowledge.utils import KNOWLEDGE_TASK_SET_PATH
from tau2.environment.toolkit import MUTATES_STATE_ATTR
from tau2.metrics.agent_metrics import pass_hat_k

CONTRASTS = [("A1", "A0"), ("A2", "A1"), ("A2", "A0"), ("A2", "R1"), ("A2", "S0"), ("S0", "A0")]
ACCESS = {"unlock_discoverable_agent_tool", "give_discoverable_user_tool"}
WRAPPED = {"call_discoverable_agent_tool": "agent_tool_name", "call_discoverable_user_tool": "discoverable_tool_name"}
TRANSFERS = {
    "transfer_to_human_agents", "request_human_agent_transfer", "initial_transfer_to_human_agent_0218",
    "initial_transfer_to_human_agent_1822", "emergency_credit_bureau_incident_transfer_1114",
}
FAILURES = ("wrong action", "wrong arguments", "transfer", "incomplete")
NAN = float("nan")


# --- what a simulation did, next to gold ---------------------------------------------------------

def mutates(tool: str) -> bool:
    """Whether a banking tool changes state: the flag tau2 sets on every tool."""
    for kit in (KnowledgeTools, KnowledgeUserTools):
        if hasattr(kit, tool):
            return getattr(getattr(kit, tool), MUTATES_STATE_ATTR, False)
    return False


def calls(actions: list[tuple[str, dict]]) -> list[tuple[str, dict, bool]]:
    """(tool, arguments, discoverable) per action: a call wrapper becomes the tool it names, access steps are dropped."""
    out = []
    for name, arguments in actions:
        if name in WRAPPED:
            out.append((arguments[WRAPPED[name]], json.loads(arguments.get("arguments") or "{}"), True))
        elif name not in ACCESS:
            out.append((name, arguments, False))
    return out


def canonical(arguments) -> str:
    """Arguments as text; a whole number is the same value written as 100 or 100.0."""
    def norm(value):
        if isinstance(value, float) and value.is_integer():
            return int(value)
        if isinstance(value, dict):
            return {key: norm(v) for key, v in value.items()}
        if isinstance(value, list):
            return [norm(v) for v in value]
        return value
    return json.dumps(norm(arguments), sort_keys=True)


def changes(actions: list[tuple[str, dict]]) -> Counter:
    """The state-changing calls among the actions, as (tool, arguments) with counts."""
    return Counter((tool, canonical(args)) for tool, args, _ in calls(actions) if mutates(tool) and tool not in TRANSFERS)


def graded_tools(actions: list[tuple[str, dict]]) -> set[str]:
    return {tool for tool, _, discoverable in calls(actions) if discoverable or mutates(tool)}


def tool_counts(state_calls: Counter) -> Counter:
    out = Counter()
    for (tool, _), n in state_calls.items():
        out[tool] += n
    return out


def gold_actions(task: dict) -> list[tuple[str, dict]]:
    return [(a["name"], a.get("arguments") or {}) for a in task["evaluation_criteria"]["actions"] or []]


def executed(sim: dict) -> list[tuple[str, dict]]:
    """(name, arguments) of the tool calls that ran, by the agent or the customer, in order."""
    ran = {
        m["id"] for m in sim["messages"]
        if m["role"] == "tool" and not m.get("error") and not (m.get("content") or "").startswith(("Error", "Failed"))
    }
    return [(c["name"], c["arguments"]) for m in sim["messages"] for c in m.get("tool_calls") or [] if c["id"] in ran]


def failure(gold: Counter, done: Counter, transferred: bool) -> str:
    if tool_counts(done) - tool_counts(gold):
        return "wrong action"
    if done - gold:
        return "wrong arguments"
    return "transfer" if transferred else "incomplete"


def gold_keys(task: dict, procedures: dict) -> list[frozenset[str]]:
    """The procedures a correct run of the task would be cached under: one set per discoverable gold tool."""
    owners = attribute(gold_steps(task), procedures, mutates)
    return list(dict.fromkeys(frozenset(o) for o in owners if o))


def resolver_scores(resolved: set[str], keys: list[frozenset[str]], procedures: dict) -> tuple[float | None, float | None]:
    """Precision over the resolved procedures that name a tool, recall over the gold sets; None when undefined."""
    judged = {pid for pid in resolved if procedures[pid]["tools"]}
    wanted = set().union(*keys)
    precision = len(judged & wanted) / len(judged) if judged else None
    recall = sum(bool(resolved & k) for k in keys) / len(keys) if keys else None
    return precision, recall


def break_even(build_cost: float, baseline: float, cached: float) -> float | None:
    """Tasks after which the build cost is paid back, or None when the plan-cache arm does not cost less."""
    return build_cost / (baseline - cached) if baseline > cached else None


def row(task: dict, sim: dict, model: str, stratum: dict | None, train_counts: list[Counter], procedures: dict | None = None) -> dict:
    """One simulation: the metrics of analysis.sim_metrics plus what this experiment reports.

    train_counts: the state-changing tool counts in the gold of the task's contrast train tasks.
    procedures: the procedure list of plans.json, for scoring the resolver; without it the scores are None.
    """
    out = sim_metrics(task, sim)
    ran = executed(sim)
    gold, done = changes(gold_actions(task)), changes(ran)
    wanted, used = graded_tools(gold_actions(task)), graded_tools(ran)
    agent = [m for m in sim["messages"] if m["role"] == "assistant" and m.get("usage")]
    failed = not out["success"]
    others = [c for c in train_counts if c != tool_counts(gold)]  # the same counts as its own gold cannot be told apart
    lookups = [m["raw_data"]["plan_cache"] for m in sim["messages"] if m["role"] == "assistant" and (m.get("raw_data") or {}).get("plan_cache")]
    resolver_calls = [e for e in lookups if "resolved" in e]
    resolved = {pid for e in resolver_calls for pid in e["resolved"]}
    shown = {pid for e in resolver_calls for pid in e["shown"]}
    could_hit = {pid for pid in resolved if procedures[pid]["tools"]} if procedures else resolved
    keys = gold_keys(task, procedures) if procedures else None
    precision, recall = resolver_scores(resolved, keys, procedures) if procedures and resolver_calls else (None, None)
    latency = sum(m.get("generation_time_seconds") or 0.0 for m in agent)
    out.update(
        stratum=stratum["stratum"] if stratum else None,
        agent_latency=latency,
        lookup_cost=sum(e["cost"] for e in lookups),
        lookup_latency=sum(e["seconds"] for e in lookups),
        task_cost=out["agent_cost"] + sum(e["cost"] for e in lookups),
        task_latency=latency + sum(e["seconds"] for e in lookups),
        keyed=bool(keys) if procedures else None,
        hit=("none" if not shown else "all" if shown == could_hit else "some") if resolver_calls else None,
        resolved=len(resolved) if resolver_calls else None,
        shown=len(shown) if resolver_calls else None,
        resolver_precision=precision,
        resolver_recall=recall,
        agent_cost_uncached=sum(
            sum(litellm.cost_per_token(model=model, prompt_tokens=m["usage"]["prompt_tokens"], completion_tokens=m["usage"]["completion_tokens"]))
            for m in agent
        ),
        calls=sorted(done.elements()),
        excess_tools=len(used - wanted),
        missing_tools=len(wanted - used),
        failure=failure(gold, done, any(tool in TRANSFERS for tool, _, _ in calls(ran))) if failed else None,
        misapplied=tool_counts(done) in others if failed and others else None,
    )
    return out


def load_arm(path: str, strata: dict, procedures: dict | None = None) -> tuple[dict[str, list[dict]], int, dict]:
    """Rows of one results file by task, in trial order; the number of excluded simulations; the run info."""
    res = json.loads(Path(path).read_text())
    tasks = {t["id"]: t for t in res["tasks"]}
    model = res["info"]["agent_info"]["llm"]
    task_dir = Path(KNOWLEDGE_TASK_SET_PATH)
    groups, infra = defaultdict(list), 0
    for sim in sorted(res["simulations"], key=lambda s: s.get("trial", 0)):
        if sim.get("termination_reason") == INFRA or not sim.get("messages"):
            infra += 1
            continue
        stratum = strata.get(sim["task_id"])
        train_counts = [
            tool_counts(changes(gold_actions(json.loads((task_dir / f"{t}.json").read_text()))))
            for t in (stratum["contrast"] if stratum else [])
        ]
        groups[sim["task_id"]].append(row(tasks[sim["task_id"]], sim, model, stratum, train_counts, procedures))
    rows = [r for g in groups.values() for r in g]
    if any(r["search_calls"] for r in rows):  # a search arm: not searching counts as recall 0
        for r in rows:
            if r["recall"] is None and r["n_required"]:
                r["recall"] = 0.0
    return dict(groups), infra, res.get("info") or {}


# --- statistics over tasks (groups: one list of rows per task) -----------------------------------

def mean(values) -> float:
    values = list(values)
    return float(st.mean(values)) if values else NAN


def median(values) -> float:
    return float(st.median(values)) if values else NAN


def p90(values) -> float:
    return st.quantiles(values, n=10, method="inclusive")[-1] if len(values) > 1 else median(values)


def pass_k(k: int):
    return lambda groups: mean(pass_hat_k(len(g), sum(r["success"] for r in g), k) for g in groups if len(g) >= k)


def hold_rate(groups) -> float:
    return mean(b["success"] for g in groups for a, b in zip(g, g[1:]) if a["success"])


def agreement(groups) -> float:
    return mean(a["calls"] == b["calls"] for g in groups for a, b in itertools.combinations(g, 2))


def per_sim(key: str, summary=mean):
    return lambda groups: summary([r[key] for g in groups for r in g if r[key] is not None])


def outcomes(groups) -> Counter:
    """Tasks that always pass, always fail, or do both over their trials."""
    return Counter(
        "always pass" if all(r["success"] for r in g) else "mixed" if any(r["success"] for r in g) else "always fail"
        for g in groups
    )


def interval(tasks: list[str], stat, n_boot: int = 2000, seed: int = 0) -> tuple[float, float]:
    """95% percentile interval of stat(task ids) over tasks resampled with replacement."""
    rnd = random.Random(seed)
    draws = sorted(v for v in (stat(rnd.choices(tasks, k=len(tasks))) for _ in range(n_boot)) if not math.isnan(v))
    return (draws[int(0.025 * len(draws))], draws[int(0.975 * len(draws)) - 1]) if draws else (NAN, NAN)


def estimate(arm: dict[str, list[dict]], stat, tasks: list[str] | None = None) -> tuple[float, tuple[float, float]]:
    """A statistic of one arm with its interval, on the given tasks (default: all)."""
    tasks = sorted(arm) if tasks is None else tasks
    of = lambda ids: stat([arm[t] for t in ids])
    return (of(tasks), interval(tasks, of)) if tasks else (NAN, (NAN, NAN))


def contrast(arm_a: dict, arm_b: dict, stat, relative: bool = False, tasks: list[str] | None = None):
    """stat(B) - stat(A) on the tasks both arms ran, or stat(B) / stat(A) - 1, with its interval and the task count."""
    tasks = sorted(set(arm_a) & set(arm_b)) if tasks is None else [t for t in tasks if t in arm_a and t in arm_b]

    def of(ids):
        a, b = stat([arm_a[t] for t in ids]), stat([arm_b[t] for t in ids])
        return (b / a - 1 if a else NAN) if relative else b - a

    return (of(tasks), interval(tasks, of), len(tasks)) if tasks else (NAN, (NAN, NAN), 0)


# --- report ---------------------------------------------------------------------------------------

def with_interval(value: float, ci: tuple[float, float], nd: int = 3) -> str:
    return f"{fmt(value, nd)} [{fmt(ci[0], nd)}, {fmt(ci[1], nd)}]"


def table(header: list[str], rows: list[list]) -> list[str]:
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + ["| " + " | ".join(map(str, r)) + " |" for r in rows]


def report(arms: dict[str, dict[str, list[dict]]], infra: dict[str, int], infos: dict[str, dict], build_cost: float | None = None) -> str:
    names = list(arms)
    groups = {c: list(arms[c].values()) for c in names}
    rows = {c: [r for g in groups[c] for r in g] for c in names}
    trials = {c: min(len(g) for g in groups[c]) for c in names}
    ks = [k for k in (1, 2, 4) if k <= max(trials.values())]
    per_arm = lambda label, get: [label] + [get(c) for c in names]
    L = ["## 0. Runs\n"]
    for c in names:
        info = infos[c]
        L.append(f"- {c}: agent={(info.get('agent_info') or {}).get('llm')} {json.dumps((info.get('agent_info') or {}).get('llm_args'))}, "
                 f"user={(info.get('user_info') or {}).get('llm')}, retrieval={info.get('retrieval_config')} {json.dumps(info.get('retrieval_config_kwargs'))}")

    L += ["\n## 1. Outcomes\n"] + table(["metric"] + names, [
        per_arm("tasks", lambda c: len(groups[c])),
        per_arm("trials per task", lambda c: f"{trials[c]}" if trials[c] == max(len(g) for g in groups[c]) else f"{trials[c]}-{max(len(g) for g in groups[c])}"),
        per_arm("simulations", lambda c: len(rows[c])),
        per_arm("infrastructure errors excluded", lambda c: infra[c]),
        *[per_arm(f"pass^{k}", lambda c, k=k: with_interval(*estimate(arms[c], pass_k(k))) if k <= trials[c] else "n/a") for k in ks],
        per_arm("hold rate", lambda c: with_interval(*estimate(arms[c], hold_rate)) if trials[c] > 1 else "n/a"),
        *[per_arm(f"tasks: {kind}", lambda c, kind=kind: outcomes(groups[c])[kind]) for kind in ("always pass", "mixed", "always fail")],
        per_arm("action agreement", lambda c: fmt(agreement(groups[c])) if trials[c] > 1 else "n/a"),
    ])

    cached = lambda c: sum(r["agent_cached_tokens"] for r in rows[c]) / (sum(r["agent_prompt_tokens"] for r in rows[c]) or NAN)
    L += ["\n## 2. Cost and latency per simulation\n"] + table(["metric"] + names, [
        per_arm("agent cost, mean ($)", lambda c: fmt(per_sim("agent_cost")(groups[c]), 4)),
        per_arm("agent cost without caching, mean ($)", lambda c: fmt(per_sim("agent_cost_uncached")(groups[c]), 4)),
        per_arm("cache read share of agent prompt tokens", lambda c: fmt(cached(c))),
        per_arm("look-up cost, mean ($)", lambda c: fmt(per_sim("lookup_cost")(groups[c]), 4)),
        per_arm("agent + look-up cost, mean ($)", lambda c: fmt(per_sim("task_cost")(groups[c]), 4)),
        per_arm("user simulator cost, mean ($)", lambda c: fmt(per_sim("user_cost")(groups[c]), 4)),
        per_arm("total cost, all simulations ($)", lambda c: fmt(sum(r["task_cost"] + r["user_cost"] for r in rows[c]), 2)),
        per_arm("agent latency, median (s)", lambda c: fmt(per_sim("agent_latency", median)(groups[c]), 1)),
        per_arm("agent latency, p90 (s)", lambda c: fmt(per_sim("agent_latency", p90)(groups[c]), 1)),
        per_arm("agent + look-up latency, median (s)", lambda c: fmt(per_sim("task_latency", median)(groups[c]), 1)),
        per_arm("wall clock, median (s)", lambda c: fmt(per_sim("duration_s", median)(groups[c]), 1)),
        per_arm("agent LLM calls, mean", lambda c: fmt(per_sim("agent_msgs")(groups[c]), 1)),
        per_arm("agent output tokens, mean", lambda c: fmt(per_sim("agent_completion_tokens")(groups[c]), 0)),
        per_arm("agent prompt tokens, mean", lambda c: fmt(per_sim("agent_prompt_tokens")(groups[c]), 0)),
    ])

    L += ["\n## 3. Mechanism per simulation\n"] + table(["metric"] + names, [
        per_arm("required-document recall", lambda c: fmt(per_sim("recall")(groups[c]))),
        per_arm("search calls", lambda c: fmt(per_sim("search_calls")(groups[c]), 2)),
        per_arm("tool calls", lambda c: fmt(per_sim("tool_calls")(groups[c]), 2)),
        per_arm("excess tools (used, not in gold)", lambda c: fmt(per_sim("excess_tools")(groups[c]), 2)),
        per_arm("missing tools (in gold, not used)", lambda c: fmt(per_sim("missing_tools")(groups[c]), 2)),
    ])

    kinds = {c: Counter(r["failure"] for r in rows[c] if r["failure"]) for c in names}
    judged = {c: [r["misapplied"] for r in rows[c] if r["misapplied"] is not None] for c in names}
    share = lambda n, d: f"{n} / {d}" + (f" ({n / d:.3f})" if d else "")
    L += ["\n## 4. Failed simulations\n"] + table(["metric"] + names, [
        per_arm("failed", lambda c: sum(kinds[c].values())),
        *[per_arm(kind, lambda c, kind=kind: kinds[c][kind]) for kind in FAILURES],
        per_arm("harmful (wrong action or arguments) / failed", lambda c: share(kinds[c]["wrong action"] + kinds[c]["wrong arguments"], sum(kinds[c].values()))),
        per_arm("misapplied / failed on contrast tasks", lambda c: share(sum(judged[c]), len(judged[c]))),
    ])

    stratum_of = {t: g[0]["stratum"] for c in names for t, g in arms[c].items()}
    strata = [s for s in LABELS if s in stratum_of.values()]
    members = {s: sorted(t for t, v in stratum_of.items() if v == s) for s in strata}
    if strata:
        L += ["\n## 5. pass^1 by stratum\n"] + table(["stratum", "tasks"] + names, [
            [f"{s} {LABELS[s]}", len(members[s])]
            + [with_interval(*estimate(arms[c], pass_k(1), [t for t in members[s] if t in arms[c]])) for c in names]
            for s in strata
        ])

    pairs = [(b, a) for b, a in CONTRASTS if a in arms and b in arms]
    if pairs:
        out = []
        for b, a in pairs:
            both = min(trials[a], trials[b])
            stats = [(f"pass^{k}", pass_k(k), False, 3) for k in ks if k <= both]
            stats += [("hold rate", hold_rate, False, 3)] if both > 1 else []
            stats += [
                ("action agreement", agreement, False, 3), ("required-document recall", per_sim("recall"), False, 3),
                ("search calls", per_sim("search_calls"), False, 2), ("agent + look-up cost, mean, relative", per_sim("task_cost"), True, 3),
                ("agent + look-up latency, median, relative", per_sim("task_latency", median), True, 3),
            ]
            for label, stat, relative, nd in stats:
                value, ci, n = contrast(arms[a], arms[b], stat, relative)
                out.append([f"{b} - {a}", label, fmt(value, nd), f"[{fmt(ci[0], nd)}, {fmt(ci[1], nd)}]", n])
            for s in strata:
                value, ci, n = contrast(arms[a], arms[b], pass_k(1), tasks=members[s])
                out.append([f"{b} - {a}", f"pass^1, stratum {s}", fmt(value), f"[{fmt(ci[0])}, {fmt(ci[1])}]", n])
            keyed = sorted(t for t, g in arms[a].items() if g[0]["keyed"])
            if keyed:
                value, ci, n = contrast(arms[a], arms[b], pass_k(1), tasks=keyed)
                out.append([f"{b} - {a}", "pass^1, tasks with a procedure key", fmt(value), f"[{fmt(ci[0])}, {fmt(ci[1])}]", n])
        L += ["\n## 6. Contrasts (an interval that contains 0 shows no difference)\n"] + table(["contrast", "metric", "difference", "95% interval", "tasks"], out)

    looked = [c for c in names if any(r["hit"] for r in rows[c])]
    if looked:
        hits = {c: Counter(r["hit"] for r in rows[c] if r["hit"]) for c in looked}
        per_hit = lambda label, get: [label] + [get(c) for c in looked]
        L += ["\n## 7. Plan cache look-ups\n"] + table(["metric"] + looked, [
            *[per_hit(f"simulations with a fragment for {kind} of the resolved procedures", lambda c, kind=kind: share(hits[c][kind], sum(hits[c].values()))) for kind in ("all", "some", "none")],
            per_hit("procedures resolved per simulation", lambda c: fmt(per_sim("resolved")(groups[c]), 2)),
            per_hit("fragments shown per simulation", lambda c: fmt(per_sim("shown")(groups[c]), 2)),
            per_hit("resolver precision", lambda c: fmt(per_sim("resolver_precision")(groups[c]))),
            per_hit("resolver recall", lambda c: fmt(per_sim("resolver_recall")(groups[c]))),
            *[per_hit(f"pass^1 when the hit is {kind}", lambda c, kind=kind: fmt(mean(r["success"] for r in rows[c] if r["hit"] == kind))) for kind in ("all", "some", "none")],
        ])
        if build_cost is not None:
            cost = lambda c: per_sim("task_cost")(groups[c])
            for c, base in [(c, base) for c in looked for base in ("A0", "S0") if base in arms]:
                tasks_needed = break_even(build_cost, cost(base), cost(c))
                L.append(f"\nBreak-even of {c} against {base}: build cost ${build_cost:.2f} / (${cost(base):.4f} - ${cost(c):.4f} per task) = "
                         + (f"{tasks_needed:,.0f} tasks" if tasks_needed else f"never: {c} does not cost less per task"))

    L += ["\n## 8. Passes per task\n"] + table(["task", "stratum"] + names, [
        [t, stratum_of[t] or "-"] + [f"{sum(r['success'] for r in arms[c][t])}/{len(arms[c][t])}" if t in arms[c] else "-" for c in names]
        for t in sorted(stratum_of)
    ])
    return "\n".join(L)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help="NAME=path/to/results.json")
    ap.add_argument("--out", help="write the report to this file")
    ap.add_argument("--json", help="write the per-simulation rows to this file")
    ap.add_argument("--plans", default=str(PLAN_CACHE_DIR), help="directory of plans.json, for scoring the resolver")
    ap.add_argument("--build-cost", type=float, help="dollars spent building the ontology and the cache, for the break-even")
    args = ap.parse_args()
    strata = json.loads(STRATA_PATH.read_text())["tasks"]
    plans = Path(args.plans) / "plans.json"
    procedures = json.loads(plans.read_text())["procedures"] if plans.exists() else None
    arms, infra, infos = {}, {}, {}
    for spec in args.runs:
        name, path = spec.split("=", 1)
        arms[name], infra[name], infos[name] = load_arm(path, strata, procedures)
    text = report(arms, infra, infos, args.build_cost)
    print(text)
    if args.out:
        Path(args.out).write_text(text + "\n")
    if args.json:
        Path(args.json).write_text(json.dumps(arms, indent=1, default=str))


if __name__ == "__main__":
    main()
