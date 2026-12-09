"""What the promoted entries reach on tasks, given the best key and slots (PLAN 24.15, stage 0c).

usage:
  PYTHONPATH=src uv run python -m experiments.tau_knowledge.procedure_reach prompts [--split test] [--earlier DIR]
        COMPILE_DIR OUT_DIR
  PYTHONPATH=src uv run python -m experiments.tau_knowledge.procedure_reach run --budget DOLLARS [--split test]
        [--model sonnet55] [--effort high] [--earlier DIR] COMPILE_DIR OUT_DIR                            # billed

COMPILE_DIR has the graphs.json and report.json of procedure_compile. --earlier names the directory of an earlier
compile: a fragment with no promoted entry in COMPILE_DIR runs the entry promoted there (a compile from wider
documents may add to what the cache reaches and takes nothing away). prompts writes what would be asked to
OUT_DIR/prompts/ and prints how much that is: no model call, and no entry is run. run asks a model for the slots,
replays the entries on each task and writes OUT_DIR/reach.json. Answers are kept in OUT_DIR/answers/ by request.

The question is what the entries can do, not how well a key or a slot is found, so both are given as well as they
can be. With --split test this is the first time entries meet tasks they were not written from.
  key      the fragments the task's gold is cached under (plan_cache_analysis.gold_keys) that have a promoted
           entry. Fragments with the same steps and tasks are one unit, of which one runs (procedure_compile);
           every choice of one fragment per unit is replayed and the best outcome counts. Units run in the order
           gold first calls a tool of theirs.
  covered  every graded gold tool is a step of a fragment of the task's key or a common step: the tasks an
           executable cache could determine, as counted before any entry existed
           (experiment-notes/scripts/executable_cache_reach_2026-12-09.py: 21 of the 66 test tasks)
  slots    asked of a model that reads the customer's instructions and gold's calls with their answers: for an
           entry with slots, one set of values per time the conversation carries the procedure out, none when it
           does not. An entry without slots runs once. verify runs first, with the fields of gold's verification.
  outcome  of a task, from the replay (procedure_replay.replay):
             match    the databases equal gold's in the corrected grading (db_corrected)
             harm     no match, and a state change was made that gold does not have
             stopped  neither, and an entry stopped
             short    none of these: the entries ran to their end and something gold does was not done
           Every task whose key has a promoted entry is replayed; a task that is not covered cannot match.
"""
import argparse
import itertools
import json
import re
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from loguru import logger

from experiments.tau_knowledge import plan_cache as pc
from experiments.tau_knowledge import procedure_compile as comp
from experiments.tau_knowledge import procedure_graph as pg
from experiments.tau_knowledge import procedure_replay as pr
from experiments.tau_knowledge.plan_cache_analysis import calls, gold_keys
from tau2.data_model.message import ToolCall
from tau2.data_model.tasks import Task
from tau2.domains.banking_knowledge.utils import KNOWLEDGE_TASK_SET_PATH

OUTCOMES = ("match", "stopped", "short", "harm")  # best first: what decides among the fragments of a unit
INSTRUCTIONS = """You fill in the slots of one entry of a procedure graph for one customer conversation of a bank's customer support.

An entry is a small program for one support procedure. A deterministic engine runs it in place of the support agent once the customer's request is known to be that procedure. A slot holds what only the customer can supply: which account or card they mean, an address, a choice among the options a tool lists, a yes or no. Everything else the entry computes from the outputs of the tools it calls and from the rules written into it.

Below are the customer's instructions for this conversation (what they want, what they know and how they answer) and the reference calls: the tool calls of an agent that handled the conversation correctly, in order, each with the tool's answer. Then comes one entry.

Say how many times this conversation carries the entry's procedure out, and with which slot values each time.
- Answer [] only when the conversation does not involve this procedure at all: the customer does not ask for it and none of the reference calls belongs to it.
- Otherwise answer one object per time, in the order of the reference calls, each with every slot of the entry: [{slot: value, ...}, ...]. Most procedures are carried out once.
- A slot's value is what this customer says or chooses, written as the slot's description asks and as the entry uses it: read the entry's expressions to see what a slot is compared with or passed to. Use the reference calls and their answers to tell which account, card or option the customer means. Give null only where the description allows it.
- Do not put into a slot what the entry is meant to work out itself.

Answer with one JSON array and nothing else."""


@dataclass
class Cache:
    plans: dict
    graphs: dict  # verify and the promoted entries


def load(compile_dir: str | Path, earlier: str | Path | None = None) -> Cache:
    """The plan cache with verify and the promoted entries of a compile; earlier: the directory of an earlier
    compile, whose promoted entry stands in for a fragment that has none in this one."""
    def promoted(directory: str | Path) -> tuple[dict, dict, dict]:
        report = json.loads((Path(directory) / "report.json").read_text())
        entries = pg.load(Path(directory) / "graphs.json")["entries"]
        return report, entries, {pid: entries[pid] for pid, found in report["entries"].items() if found["promoted"]}

    report, entries, mine = promoted(compile_dir)
    before = promoted(earlier)[2] if earlier is not None else {}
    return Cache(pc.load(report["meta"]["plans"], "plans.json"), {"entries": {"verify": entries["verify"], **before, **mine}})


def tasks(split: str) -> dict[str, dict]:
    return {task_id: json.loads((Path(KNOWLEDGE_TASK_SET_PATH) / f"{task_id}.json").read_text()) for task_id in json.loads(pr.SPLIT_PATH.read_text())[split]}


def key(task: dict, cache: Cache) -> list[list[str]]:
    """The units of the task's key that have a promoted entry, in the order gold first calls a tool of theirs;
    of each unit, its promoted fragments in the key."""
    procedures, steps = cache.plans["procedures"], pc.gold_steps(task)
    first = lambda pid: next((place for place, step in enumerate(steps) if step["tool"] in procedures[pid]["tools"]), len(steps))
    mine = {pid for owners in gold_keys(task, procedures) for pid in owners if pid in cache.graphs["entries"]}
    return comp.grouped(sorted(mine, key=lambda pid: (first(pid), pid)), cache.plans["fragments"])


def covered(task: dict, cache: Cache) -> str:
    """'covered', 'not covered' or 'no graded call', as the count made before any entry existed."""
    want = {tool for tool, _ in pr.graded(pr.gold_actions(task))}
    fragments = cache.plans["fragments"]
    have = [fragments[pid] for owners in gold_keys(task, cache.plans["procedures"]) for pid in owners if pid in fragments]
    steps = {step["tool"] for fragment in [*have, cache.plans["common"]] for step in fragment["steps"] if step["via"] in ("call", "base")}
    return "no graded call" if not want else "covered" if want <= steps else "not covered"


def verified(task: dict) -> dict | None:
    """verify's slots, from gold's own verification call."""
    given = next((action["arguments"] for action in task["evaluation_criteria"]["actions"] or [] if action["name"] == "log_verification"), None)
    return given and {"customer_name": given["name"], **{field: given.get(field) for field in ("date_of_birth", "email", "phone_number", "address")}}


def reference(task: dict) -> str:
    """Gold's calls in order with the tools' answers, made on a fresh environment."""
    model = Task.model_validate(task)
    env, lines = pr.environment(model), []
    for action in model.evaluation_criteria.actions or []:
        answer = env.get_response(ToolCall(id="gold", name=action.name, arguments=action.arguments, requestor=action.requestor)).content
        who = "customer" if action.requestor == "user" else "agent"
        lines += [f"{who} calls {tool}({json.dumps(arguments)})\nanswer to {tool}:\n{answer}" for tool, arguments, _ in calls([(action.name, action.arguments)])]
    return "\n\n".join(lines)


def system(task: dict) -> str:
    """The part of a request that is the same for every entry of a task: the preset caches it."""
    return f"{INSTRUCTIONS}\n\n<customer>\n{task['user_scenario']['instructions']}\n</customer>\n\n<reference_calls>\n{reference(task)}\n</reference_calls>"


def request(task_id: str, pid: str, entry: dict) -> str:
    return f"Fill in the slots of entry {pid} for conversation {task_id}.\n\n<entry>\n{json.dumps(entry, indent=1)}\n</entry>"


def slot_sets(text: str, entry: dict) -> list[dict] | None:
    """The answer as the entry's slot values, one object per time it runs; None when it is not that. The array is
    read wherever it stands, and the last one counts: a model that explains itself first has still answered."""
    decoder, found, past = json.JSONDecoder(), None, 0
    for start in (match.start() for match in re.finditer(r"\[", text)):
        if start < past:
            continue  # a list inside the array just read
        try:
            answer, past = decoder.raw_decode(text, start)
        except json.JSONDecodeError:
            continue
        if all(isinstance(one, dict) and set(one) == set(entry["slots"]) for one in answer):
            found = answer
    return found


def outcome(result: dict) -> str:
    if result["db_corrected"]:
        return "match"
    if any(kind == "extra" for found in result["faults"].values() for kind, *_ in found):
        return "harm"
    return "stopped" if result["stopped"] else "short"


def reach(task: dict, cache: Cache, slots: dict[str, list[dict]]) -> dict:
    """The replay of the task with one fragment per unit of its key: `first` takes the first fragment of every
    unit, `best` the choice with the best outcome. slots: per fragment, the slot values of each time it runs."""
    start = [{"entry": "verify", "slots": verified(task)}] if verified(task) else []
    tried = []
    for choice in itertools.product(*key(task, cache)):
        result = pr.replay(task, cache.graphs, start + [{"entry": pid, "slots": given} for pid in choice for given in slots[pid]])
        tried.append({
            "entries": list(choice),
            "outcome": outcome(result),
            **{name: result[name] for name in ("exact", "db_match", "stopped", "missing")},
            "extra": [what for found in result["faults"].values() for kind, *what in found if kind == "extra"],
        })
    return {"first": tried[0], "best": min(tried, key=lambda one: OUTCOMES.index(one["outcome"]))}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    for name, about in (("prompts", "write what would be asked, call no model, run no entry"), ("run", "billed: ask for the slots, replay")):
        command = sub.add_parser(name, help=about)
        command.add_argument("--split", default="test", choices=("train", "test"))
        command.add_argument("--earlier", help="the directory of an earlier compile: its promoted entry runs for a fragment that has none in COMPILE_DIR")
        command.add_argument("compile_dir", help="the directory of procedure_compile's graphs.json and report.json")
        command.add_argument("out", help="where prompts/, answers/ and reach.json go")
    run = sub.choices["run"]
    run.add_argument("--budget", type=float, required=True, help="dollars of new model calls after which no further call is made")
    run.add_argument("--model", default="sonnet55")
    run.add_argument("--effort", default="high")
    args = ap.parse_args()
    logger.disable("tau2")  # the environment logs every tool answer
    cache, out = load(args.compile_dir, args.earlier), Path(args.out)
    every = tasks(args.split)
    keyed = {task_id: task for task_id, task in every.items() if key(task, cache)}
    entries = cache.graphs["entries"]
    asked = [(task_id, pid) for task_id, task in keyed.items() for unit in key(task, cache) for pid in unit if entries[pid].get("slots")]
    print(f"{args.split}: {len(every)} tasks, {dict(Counter(covered(task, cache) for task in every.values()))}; a promoted entry in the key of {len(keyed)}, of which covered {sum(covered(task, cache) == 'covered' for task in keyed.values())}; {len(asked)} slot requests")
    if args.command == "prompts":
        (out / "prompts").mkdir(parents=True, exist_ok=True)
        for task_id, pid in asked:
            (out / "prompts" / f"{task_id}__{re.sub(r'[^A-Za-z0-9]+', '_', pid)}.txt").write_text(f"{system(keyed[task_id])}\n\n=== user ===\n{request(task_id, pid, entries[pid])}\n")
        for task_id, task in keyed.items():
            print(task_id, covered(task, cache), f"system {len(system(task))}", *(f"{pid.removeprefix('doc_')} {len(request(task_id, pid, entries[pid])) if entries[pid].get('slots') else 0}" for unit in key(task, cache) for pid in unit))
        return
    ask, found = comp.Answers(out / "answers", args.model, args.effort, args.budget), {}
    for task_id, task in keyed.items():
        slots, answers, unread, cost = {}, {}, [], 0.0
        try:
            for pid in (pid for unit in key(task, cache) for pid in unit):
                if not entries[pid].get("slots"):
                    slots[pid] = [{}]
                    continue
                reply = ask(system(task), request(task_id, pid, entries[pid]))
                cost += reply["cost"]
                answers[pid] = reply["content"]
                slots[pid] = slot_sets(reply["content"], entries[pid])
                if slots[pid] is None:  # an answer that cannot be read runs nothing
                    unread.append(pid)
                    slots[pid] = []
        except comp.OverBudget as stop:
            print(f"{task_id}: not asked: {stop}")
            continue
        said = task["user_scenario"]["instructions"]
        found[task_id] = {
            "covered": covered(task, cache) == "covered",
            "reward_basis": task["evaluation_criteria"].get("reward_basis"),
            **reach(task, cache, slots),
            "slots": slots,
            "answers": answers,  # as the model wrote them: an answer with more than the array is read by eye
            "unread": unread,
            "not_in_the_instructions": {pid: sorted({slot for given in sets for slot in comp.unsaid(entries[pid], given, said)}) for pid, sets in slots.items() if any(comp.unsaid(entries[pid], given, said) for given in sets)},
            "cost": cost,
        }
        best = found[task_id]["best"]
        print(f"{task_id}: {'covered' if found[task_id]['covered'] else 'not covered'}, {best['outcome']} (the first fragments: {found[task_id]['first']['outcome']}) {best['stopped'] or ''}"[:260], flush=True)
    made = {"split": args.split, "compile": args.compile_dir, "earlier": args.earlier, "model": args.model, "effort": args.effort, "budget": args.budget, "new_calls_cost": ask.spent, "created_at": datetime.now().isoformat()}
    totals = {
        f"{name}, {which}": dict(Counter(one[which]["outcome"] for one in found.values() if one["covered"] == (name == "covered")))
        for name in ("covered", "not covered") for which in ("best", "first")
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "reach.json").write_text(json.dumps({"meta": made, "totals": totals, "tasks": found}, indent=1) + "\n")
    print(json.dumps(totals, indent=1))
    print(f"answers cost ${sum(one['cost'] for one in found.values()):.2f}, of which new ${ask.spent:.2f} -> {out / 'reach.json'}")


if __name__ == "__main__":
    main()
