"""Plan cache for banking_knowledge: plan fragments from passing runs, keyed by ontology procedure
(PLAN-banking-ontology-plan-cache.md §5).

usage:
  uv run python -m experiments.tau_knowledge.plan_cache build RESULTS.json [--passes FILE] [--out DIR]
  uv run python -m experiments.tau_knowledge.plan_cache embed [--dir DIR]        # billed: OpenAI embeddings
  uv run python -m experiments.tau_knowledge.plan_cache show [--dir DIR] [PROCEDURE_ID ...]

build reads one results file of train runs and writes plans.json (the fragments, arm A2) and replay.json (the
same runs as raw records, control arm R1). It calls no model. The runs it builds from are those with reward 1
or, with --passes, the [task id, trial] pairs of that file (another grader's verdicts). Only the verdict and the
conversation are used; gold actions are not read, and a run of a task outside the train split is refused.
embed adds to replay.json the embedding of each run's first customer utterance, which arm R1 searches.

A step is one executed tool call without its values: who calls (agent or customer), how (a base tool, or one
of the wrappers that unlock, give or call a discoverable tool), which tool, and the argument names.

How the steps of a run are shared out
  1. A discoverable tool belongs to the procedures the ontology names it under. Named under one procedure:
     that one. Named under several: those whose tools the run used completely; if there is none and the tool
     changes state, those of which the run used the largest share of tools.
  2. A read-only discoverable tool that rule 1 leaves without a procedure (a look-up used outside the
     procedures that name it) goes, with all its steps in the run, to the procedures of the next step that has
     one after its first call, or else of the previous one. Without either it is dropped and counted.
  3. Base tools go to the common fragment, which keeps the steps present in every run that has a fragment.
     Runs with base tools only give no fragment: the ontology links no procedure to them.
How the runs of one procedure become one fragment
  4. A step is fixed when every run has it the same number of times and variable otherwise. A step that some
     run repeats is marked per item. Counts are not kept.
  5. Steps are listed in the order of the run with the most distinct steps; a step that run lacks follows the
     step it followed where it was first seen.
  6. A fragment carries the precondition and exception sentences of its procedure record and the title of the
     source document. Procedures that received the same steps are printed together, each with its own sentences.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

from experiments.tau_knowledge.analysis import SEARCH_TOOLS
from experiments.tau_knowledge.ontology import ONTOLOGY_PATH
from tau2.domains.banking_knowledge.utils import KNOWLEDGE_DATA_DIR

PLAN_CACHE_DIR = KNOWLEDGE_DATA_DIR / "plan_cache"
SPLIT_PATH = Path(__file__).with_name("split.json")
EMBEDDING_MODEL = "text-embedding-3-large"  # the model of the openai_embeddings retrieval
WRAPPERS = {  # wrapper tool -> (how the step is written, the argument that names the discoverable tool)
    "unlock_discoverable_agent_tool": ("unlock", "agent_tool_name"),
    "give_discoverable_user_tool": ("give", "discoverable_tool_name"),
    "call_discoverable_agent_tool": ("call", "agent_tool_name"),
    "call_discoverable_user_tool": ("call", "discoverable_tool_name"),
}
NOTE = "This block was added by the support system, not by the customer. Do not mention it to the customer."
DEFER = (
    "The policy and the knowledge base decide. Where they disagree with this block, or this customer's "
    "situation is not the one it describes, follow them and not the block."
)
PLAN_HEADER = f"""<plan_cache>
{NOTE}
It lists the tool steps of earlier conversations, with other customers, that were resolved correctly for the procedures this request appears to involve. Use it as a starting plan.
- Arguments are shown as names without values. Take every value from this customer's own records and messages; never reuse a value or a count from another conversation.
- [fixed]: every one of those conversations had the step, the same number of times. [variable]: only some had it, or the number of times differed.
- per item: the step ran once for each item (an account, a card, a transaction). How often it runs here depends on this customer.
- Before a [variable] or per-item step, check this customer's account state against the preconditions and exceptions listed under the procedure and against its source document.
- {DEFER}"""
RECORD_HEADER = f"""<earlier_conversation>
{NOTE}
It is the record of an earlier conversation, with another customer, that was resolved correctly and began with the request most similar to this one: the tool calls of that conversation in order, with that customer's values.
- {DEFER}"""


# --- from a saved conversation to steps ------------------------------------------------------------

def run_steps(sim: dict) -> list[dict]:
    """The executed tool calls of a saved simulation in order: actor, via, tool, arguments. Searches are left out."""
    ran = {
        m["id"] for m in sim["messages"]
        if m["role"] == "tool" and not m.get("error") and not (m.get("content") or "").startswith(("Error", "Failed"))
    }
    out = []
    for m in sim["messages"]:
        for call in m.get("tool_calls") or []:
            if call["id"] not in ran or call["name"] in SEARCH_TOOLS:
                continue
            actor = "agent" if m["role"] == "assistant" else "customer"
            if call["name"] in WRAPPERS:
                via, name_key = WRAPPERS[call["name"]]
                arguments = json.loads(call["arguments"].get("arguments") or "{}") if via == "call" else {}
                out.append({"actor": actor, "via": via, "tool": call["arguments"][name_key], "arguments": arguments})
            else:
                out.append({"actor": actor, "via": "base", "tool": call["name"], "arguments": call["arguments"]})
    return out


def gold_steps(task: dict) -> list[dict]:
    """The gold actions of a task as steps. For scoring a resolver's answer; nothing that is built reads this."""
    out = []
    for action in task["evaluation_criteria"]["actions"] or []:
        actor = "customer" if action.get("requestor") == "user" else "agent"
        arguments = action.get("arguments") or {}
        if action["name"] in WRAPPERS:
            via, name_key = WRAPPERS[action["name"]]
            out.append({"actor": actor, "via": via, "tool": arguments[name_key], "arguments": {}})
        else:
            out.append({"actor": actor, "via": "base", "tool": action["name"], "arguments": arguments})
    return out


def first_utterance(sim: dict) -> str:
    return next((m["content"] for m in sim["messages"] if m["role"] == "user" and m.get("content")), "")


# --- a value in a text (record_graph.py and tree_agents.py: what a customer has said) ---

def mentions(value, text: str) -> bool:
    """Whether a value is written in a text, standing alone: not a piece of a word, a date, a time or a longer
    number ("05" is not in "05/12/1991", nor 400 in "$4,400").

    A number counts only as a decimal or after a currency sign ("14.0", "14.00", "$14"): a bare "14" is as often a
    list index, a day or a count. Zero and the empty text are in no text.
    """
    if not value:
        return False
    if isinstance(value, (int, float)):
        forms = {str(float(value)), f"{value:.2f}", f"{value:,.2f}"}
        if float(value).is_integer():
            forms |= {f"${int(value)}", f"${int(value):,}"}
    else:
        forms = {value}
    written = "|".join(map(re.escape, sorted(forms, key=len, reverse=True)))
    return re.search(rf"(?<!\w)(?<!\d[/:.,-])(?:{written})(?!\w|[/:.,-]\d)", text, re.IGNORECASE) is not None


# --- steps to procedures (rules 1 and 2) -----------------------------------------------------------

def attribute(steps: list[dict], procedures: dict, mutates) -> list[tuple[str, ...] | None]:
    """The procedures each step belongs to: None for a base tool, () for a look-up that is dropped."""
    named = defaultdict(list)
    for pid, record in procedures.items():
        for tool in record["tools"]:
            named[tool].append(pid)
    used = {s["tool"] for s in steps if s["via"] != "base"}
    share = lambda pid: len(used & set(procedures[pid]["tools"])) / len(procedures[pid]["tools"])
    out: list = []
    for step in steps:
        if step["via"] == "base":
            out.append(None)
            continue
        candidates = named.get(step["tool"], [])
        chosen = [pid for pid in candidates if share(pid) == 1]
        if not chosen and candidates and (len(candidates) == 1 or mutates(step["tool"])):
            best = max(map(share, candidates))
            chosen = [pid for pid in candidates if share(pid) == best]
        out.append(tuple(chosen))
    placed = list(out)
    for tool in {s["tool"] for s, owners in zip(steps, placed) if owners == ()}:
        mine = [i for i, s in enumerate(steps) if s["tool"] == tool and s["via"] != "base"]
        anchor = next((i for i in mine if steps[i]["via"] == "call"), mine[0])
        owners = next((o for o in placed[anchor + 1:] if o), None) or next((o for o in reversed(placed[:anchor]) if o), ())
        for i in mine:
            out[i] = owners
    return out


# --- runs to fragments (rules 3 to 5) --------------------------------------------------------------

def key(step: dict) -> tuple[str, str, str]:
    return step["actor"], step["via"], step["tool"]


def align(runs: list[list[dict]]) -> list[dict]:
    """One step list from the step lists of several runs: order, fixed or variable, per item, argument names."""
    counts = [Counter(map(key, run)) for run in runs]
    order: list[tuple] = []
    for run in sorted(runs, key=lambda run: -len(set(map(key, run)))):
        previous = None
        for k in map(key, run):
            if k not in order:
                order.insert(order.index(previous) + 1 if previous else 0, k)
            previous = k
    out = []
    for k in order:
        calls = [list(s["arguments"]) for run in runs for s in run if key(s) == k]
        names = list(dict.fromkeys(name for call in calls for name in call))
        always = [name for name in names if all(name in call for call in calls)]
        per_run = [c[k] for c in counts]
        out.append({
            "actor": k[0], "via": k[1], "tool": k[2],
            "args": always, "optional_args": [name for name in names if name not in always],
            "status": "fixed" if len(set(per_run)) == 1 else "variable",
            "per_item": max(per_run) > 1,
            "runs": sum(1 for n in per_run if n),
        })
    return out


def stated(text: str | None) -> str:
    """A slot's text, or nothing when the document does not state it."""
    text = (text or "").rstrip()
    return "" if text.strip().lower() == "not stated" else text


def build(sims: list[dict], ontology: dict, mutates) -> tuple[dict, dict]:
    """plans (fragments, the common fragment, every procedure's name, trigger and tools) and the raw records of the runs."""
    procedures = ontology["procedures"]
    by_procedure, base_runs, records, with_fragment, dropped = defaultdict(list), [], [], set(), 0
    for sim in sorted(sims, key=lambda s: (s["task_id"], s.get("trial", 0))):
        steps = run_steps(sim)
        owners = attribute(steps, procedures, mutates)
        dropped += sum(o == () for o in owners)
        records.append({"task": sim["task_id"], "trial": sim.get("trial", 0), "utterance": first_utterance(sim), "steps": steps})
        mine = defaultdict(list)
        for step, pids in zip(steps, owners):
            for pid in pids or ():
                mine[pid].append(step)
        if mine:
            with_fragment.add(sim["task_id"])
            base_runs.append([s for s, o in zip(steps, owners) if o is None])
        for pid, part in mine.items():
            by_procedure[pid].append((sim["task_id"], part))
    fragments = {}
    for pid in sorted(by_procedure):
        record, runs = procedures[pid], by_procedure[pid]
        fragments[pid] = {
            "name": record["name"],
            "document": record["document"],
            "title": ontology["documents"][record["document"]]["title"],
            "runs": len(runs),
            "tasks": sorted({task for task, _ in runs}),
            "steps": align([part for _, part in runs]),
            "preconditions": stated(record["slots"].get("preconditions")),
            "exceptions": stated(record["slots"].get("exceptions")),
        }
    tasks = sorted({s["task_id"] for s in sims})
    meta = {
        "built_from": "passing runs of train tasks: the verdict and the conversation only, no gold actions",
        "runs": len(sims),
        "runs_with_a_fragment": len(base_runs),
        "tasks": tasks,
        "tasks_without_a_fragment": [t for t in tasks if t not in with_fragment],
        "dropped_steps": dropped,
        "ontology_sha256": hashlib.sha256(json.dumps(ontology, sort_keys=True).encode()).hexdigest(),
    }
    plans = {
        "meta": meta,
        "common": {"runs": len(base_runs), "steps": [s for s in align(base_runs) if s["runs"] == len(base_runs)]},
        "fragments": fragments,
        "procedures": {
            pid: {"name": p["name"], "trigger": stated(p["slots"].get("trigger")), "tools": p["tools"]}
            for pid, p in sorted(procedures.items())
        },
    }
    return plans, {"meta": meta, "runs": records}


# --- look-up and what the agent is shown -------------------------------------------------------------

def lookup(plans: dict, resolved: list[str]) -> tuple[list[str], str]:
    """The resolved procedures the cache has a fragment for, and the hit kind: all, some or none of them.

    The kind is judged over the resolved procedures that name a tool: a fragment is made of tool calls, so the
    others cannot have one.
    """
    hits = [pid for pid in resolved if pid in plans["fragments"]]
    could = [pid for pid in resolved if plans["procedures"][pid]["tools"]]
    return hits, "none" if not hits else "all" if len(hits) == len(could) else "some"


def call_text(step: dict, values: dict | None = None) -> str:
    """A step as the call it stands for: argument names only, or with the values of a raw record."""
    if values is None:
        inner = ", ".join(f'"{name}": ...' for name in step["args"])
        plain = ", ".join(step["args"])
    else:
        inner = json.dumps(values)[1:-1]
        plain = ", ".join(f"{name}={json.dumps(value)}" for name, value in values.items())
    if step["via"] == "base":
        return f"{step['tool']}({plain})"
    by_customer = "call_discoverable_user_tool" if step["actor"] == "customer" else "call_discoverable_agent_tool"
    wrapper = {"unlock": "unlock_discoverable_agent_tool", "give": "give_discoverable_user_tool", "call": by_customer}[step["via"]]
    arguments = f", arguments='{{{inner}}}'" if step["via"] == "call" else ""
    return f'{wrapper}({WRAPPERS[wrapper][1]}="{step["tool"]}"{arguments})'


def numbered(steps: list[dict], tags: bool = True) -> str:
    lines = []
    for n, step in enumerate(steps, 1):
        tag = f"[{step['status']}{', per item' if step['per_item'] else ''}] " if tags else ""
        also = f" (some conversations also passed: {', '.join(step['optional_args'])})" if step["optional_args"] else ""
        lines.append(f"{n}. {tag}{step['actor']}: {call_text(step)}{also}")
    return "\n".join(lines)


def render(plans: dict, pids: list[str], common: bool) -> str:
    """The block the agent is shown for these cached procedures (rule 6); common adds the common fragment."""
    groups: dict[str, list[dict]] = {}
    for pid in pids:
        fragment = plans["fragments"][pid]
        groups.setdefault(json.dumps(fragment["steps"]), []).append(fragment)
    parts = [PLAN_HEADER]
    if common and plans["common"]["steps"]:
        parts.append("Common steps (in every one of those conversations):\n" + numbered(plans["common"]["steps"], tags=False))
    for members in groups.values():
        first = members[0]
        lines = [f'Procedure: {f["name"]} (source document: "{f["title"]}", {f["document"]})' for f in members]
        shared = " that used these tools under one of the procedures above" if len(members) > 1 else ""
        lines.append(f"Steps, from {first['runs']} conversation(s) of {len(first['tasks'])} customer scenario(s){shared}:")
        lines.append(numbered(first["steps"]))
        for f in members:
            lines += [f'{slot.capitalize()} of "{f["name"]}":\n{f[slot]}' for slot in ("preconditions", "exceptions") if f[slot]]
        parts.append("\n".join(lines))
    return "\n\n".join(parts) + "\n</plan_cache>"


def render_record(record: dict) -> str:
    """The block of control arm R1: one passing conversation's tool calls as they were made."""
    lines = [f"{n}. {step['actor']}: {call_text(step, step['arguments'])}" for n, step in enumerate(record["steps"], 1)]
    return "\n".join([RECORD_HEADER, "", f"That customer's first message: {json.dumps(record['utterance'])}", "Tool calls:", *lines, "</earlier_conversation>"])


def nearest(replay: dict, vector: list[float]) -> dict:
    """The record whose first utterance is closest to the vector (cosine); ties go to the first."""
    matrix = np.array([r["embedding"] for r in replay["runs"]], dtype=float)
    query = np.array(vector, dtype=float)
    scores = matrix @ query / (np.linalg.norm(matrix, axis=1) * np.linalg.norm(query))
    return replay["runs"][int(np.argmax(scores))]


def embed(texts: list[str]) -> list[list[float]]:
    from tau2.knowledge.embedders.openai_embedder import OpenAIEmbedder

    return OpenAIEmbedder(model=EMBEDDING_MODEL).embed(texts).tolist()


def load(directory: str | Path, name: str) -> dict:
    return json.loads((Path(directory) / name).read_text())


# --- command line ------------------------------------------------------------------------------------

def passing(results: dict, passes: list | None) -> list[dict]:
    """The simulations to build from: reward 1, or the listed (task id, trial) pairs. Train tasks only."""
    train = set(json.loads(SPLIT_PATH.read_text())["train"])
    if passes is None:
        chosen = [s for s in results["simulations"] if ((s.get("reward_info") or {}).get("reward") or 0) >= 1]
    else:
        wanted = {tuple(p) for p in passes}
        chosen = [s for s in results["simulations"] if (s["task_id"], s.get("trial", 0)) in wanted]
        if len(chosen) != len(wanted):
            raise SystemExit(f"--passes lists {len(wanted)} runs, the results file has {len(chosen)} of them")
    outside = sorted({s["task_id"] for s in chosen} - train)
    if outside:
        raise SystemExit(f"refusing to build from tasks outside the train split: {', '.join(outside)}")
    return chosen


def summary(plans: dict) -> str:
    meta, fragments = plans["meta"], plans["fragments"]
    steps = [s for f in fragments.values() for s in f["steps"]]
    lines = [
        f"runs {meta['runs']} ({meta['runs_with_a_fragment']} with a fragment) from {len(meta['tasks'])} tasks; "
        f"tasks without a fragment: {', '.join(meta['tasks_without_a_fragment']) or 'none'}; dropped look-up steps: {meta['dropped_steps']}",
        f"fragments {len(fragments)} of {len(plans['procedures'])} procedures; steps {len(steps)}: "
        f"{sum(s['status'] == 'fixed' for s in steps)} fixed, {sum(s['status'] == 'variable' for s in steps)} variable, "
        f"{sum(s['per_item'] for s in steps)} per item; fragments from one task: {sum(len(f['tasks']) == 1 for f in fragments.values())}",
        "common steps: " + (", ".join(s["tool"] for s in plans["common"]["steps"]) or "none"),
    ]
    lines += [f"  {pid}  runs {f['runs']:3d}  tasks {len(f['tasks'])}  steps {len(f['steps']):2d}  {f['name']}" for pid, f in fragments.items()]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build", help="plans.json and replay.json from the passing runs of a results file")
    b.add_argument("results", help="results.json of train runs")
    b.add_argument("--passes", help="JSON list of [task id, trial]: build from these runs instead of those with reward 1")
    b.add_argument("--out", default=str(PLAN_CACHE_DIR))
    e = sub.add_parser("embed", help="billed: embed the first utterance of every record in replay.json")
    e.add_argument("--dir", default=str(PLAN_CACHE_DIR))
    s = sub.add_parser("show", help="print the block an agent is shown for the given procedures (default: all)")
    s.add_argument("--dir", default=str(PLAN_CACHE_DIR))
    s.add_argument("procedures", nargs="*")
    args = ap.parse_args()
    if args.command == "build":
        from experiments.tau_knowledge.plan_cache_analysis import mutates

        passes = json.loads(Path(args.passes).read_text()) if args.passes else None
        sims = passing(json.loads(Path(args.results).read_text()), passes)
        plans, replay = build(sims, json.loads(ONTOLOGY_PATH.read_text()), mutates)
        for payload in (plans, replay):
            payload["meta"].update(results=args.results, passes=args.passes or "reward 1", created_at=datetime.now().isoformat())
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "plans.json").write_text(json.dumps(plans, indent=1) + "\n")
        (out / "replay.json").write_text(json.dumps(replay, indent=1) + "\n")
        print(summary(plans))
        print("->", out / "plans.json", "and", out / "replay.json")
    elif args.command == "embed":
        replay = load(args.dir, "replay.json")
        for record, vector in zip(replay["runs"], embed([r["utterance"] for r in replay["runs"]])):
            record["embedding"] = vector
        replay["meta"]["embedding_model"] = EMBEDDING_MODEL
        (Path(args.dir) / "replay.json").write_text(json.dumps(replay) + "\n")
        print(f"embedded {len(replay['runs'])} first utterances with {EMBEDDING_MODEL}")
    else:
        plans = load(args.dir, "plans.json")
        print(summary(plans), end="\n\n")
        print(render(plans, args.procedures or list(plans["fragments"]), common=True))


if __name__ == "__main__":
    main()
