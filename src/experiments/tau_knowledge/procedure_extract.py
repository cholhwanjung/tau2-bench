"""What the entries would do with the key and slots a live agent gets (PLAN 24.15, stage 1).

usage:
  PYTHONPATH=src uv run python -m experiments.tau_knowledge.procedure_extract prompts [--earlier DIR]
        RESULTS COMPILE_DIR OUT_DIR
  PYTHONPATH=src uv run python -m experiments.tau_knowledge.procedure_extract run --budget DOLLARS [--model haiku55]
        [--effort low] [--workers 6] [--key resolver|model] [--earlier DIR] RESULTS COMPILE_DIR OUT_DIR    # billed

RESULTS is the results.json of saved arm A2 conversations (plan_agents.plan_cache_agent), COMPILE_DIR and
--earlier as in procedure_reach. Stage 0c gave the entries the best key and slots, taken from gold. Here both come
from what the agent of a conversation had, as a live engine arm would get them; nothing is read from gold until
the replay is graded.
  key      with --key resolver (the default), the procedures A2's resolver named in that conversation (recorded
           in each look-up), in the order they were first named, that have a promoted entry. With --key model, the
           entries a model names when asked with KEY over what the agent has seen (below), in the order it gives.
           Of fragments with the same steps and tasks (one unit, procedure_compile.grouped) the first one named
           runs. verify runs first whenever the key is not empty.
  seen     the conversation up to the first call of a tool that changes state, by the agent or the customer,
           other than the verification record (log_verification, which the verify entry makes and agents make
           before anything else): what the agent knows when it would hand the procedure to the engine. It has what the customer and
           the agent said and the tool calls with their answers, without the knowledge-base tools (document
           text, which no slot needs).
  slots    asked of a model (by default the agent's model and effort of A2) for each entry of the key that
           has slots, verify included, with EXTRACT. An answer that cannot be read runs nothing.
  outcome  of the replay on the task's initial state, as in stage 0c (procedure_reach.outcome); 'idle' when
           the key is empty, so the engine would not run and the agent would act as in A2.
  calls    the calls the replay made, so that the trials of a task can be compared: the same key, the same
           slots and the same state give the same calls.
Answers are kept in OUT_DIR/answers/ by request; OUT_DIR/extract.json has one row per conversation.
"""
import argparse
import json
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

from loguru import logger

from experiments.tau_knowledge import procedure_compile as comp
from experiments.tau_knowledge import procedure_reach as reach
from experiments.tau_knowledge import procedure_replay as pr
from experiments.tau_knowledge.plan_cache_analysis import calls, mutates
from tau2.user.user_simulator_base import OUT_OF_SCOPE, STOP, TRANSFER

EXTRACT = """You fill in the slots of one entry of a procedure graph for one customer conversation of a bank's customer support.

An entry is a small program for one support procedure. A deterministic engine runs it in place of the support agent once the customer's request is known to be that procedure. A slot holds what only the customer can supply: which account or card they mean, an address, a choice among the options a tool lists, a yes or no. Everything else the entry computes from the outputs of the tools it calls and from the rules written into it.

Below is the conversation so far: what the customer and the agent said, and the tool calls made with each tool's answer. It stops where the procedure would be handed to the engine, so the customer may already have said what they want while nothing has been changed yet. Then comes one entry.

Say how many times this conversation needs the entry's procedure carried out, and with which slot values each time.
- Answer [] only when the conversation does not involve this procedure at all: the customer does not ask for it and nothing they said needs it.
- Otherwise answer one object per time, in the order the customer needs them, each with every slot of the entry: [{slot: value, ...}, ...]. Most procedures are carried out once.
- A slot's value is what this customer says or chooses, written as the slot's description asks and as the entry uses it: read the entry's expressions to see what a slot is compared with or passed to. Use the tool answers in the conversation to tell which account, card or option the customer means. Give null only where the description allows it.
- Do not put into a slot what the entry is meant to work out itself.

Answer with one JSON array and nothing else."""
KEY = """You decide which procedures a deterministic engine should carry out for one customer conversation of a bank's customer support.

Each line of <procedures> is one procedure the engine can carry out: an id, its name, and when it applies. Below them is the conversation so far: what the customer and the agent said, and the tool calls made with each tool's answer. It stops where the engine would take over, so nothing has been changed yet.

List the procedures this customer's requests need, in the order they should be carried out.
- Include a procedure only when the conversation shows the customer needs it: they ask for it, or what they ask for cannot be done without it.
- Leave out procedures that would only fit a request the customer has not made. The engine changes accounts, so a procedure named without need does harm.
- Answer with a JSON array of ids and nothing else, for example ["E03", "E11"] or []."""
RETRIEVAL = re.compile(r"^KB_")  # the knowledge-base tools: their answers are document text


def resolved(sim: dict) -> list[str]:
    """The procedures the resolver named over the conversation, in the order first named."""
    named = [pid for m in sim["messages"] for pid in ((m.get("raw_data") or {}).get("plan_cache") or {}).get("resolved", [])]
    return list(dict.fromkeys(named))


def engine_key(named: list[str], cache: reach.Cache) -> list[str]:
    """One fragment per unit of the named procedures that have a promoted entry: the first one named."""
    mine = [pid for pid in dict.fromkeys(named) if pid in cache.graphs["entries"] and pid != "verify"]
    return [unit[0] for unit in comp.grouped(mine, cache.plans["fragments"])]


def catalogue(cache: reach.Cache) -> dict[str, str]:
    """Short ids for the promoted entries: E01, E02, ..."""
    return {f"E{n:02d}": pid for n, pid in enumerate(sorted(pid for pid in cache.graphs["entries"] if pid != "verify"), 1)}


def key_system(sim: dict, cache: reach.Cache) -> str:
    procedures = cache.plans["procedures"]
    lines = [f"{short} | {procedures[pid]['name']} | {' '.join(procedures[pid]['trigger'].split())}" for short, pid in catalogue(cache).items()]
    return f"{KEY}\n\n<procedures>\n" + "\n".join(lines) + f"\n</procedures>\n\n<conversation>\n{seen(sim)}\n</conversation>"


def key_ids(text: str, cache: reach.Cache) -> list[str] | None:
    """The entries in the last JSON array of the answer; None when there is no array."""
    arrays = re.findall(r"\[[^\[\]]*\]", text or "")
    if not arrays:
        return None
    short = catalogue(cache)
    return [short[found] for found in re.findall(r"E\d{2}", arrays[-1]) if found in short]


def seen(sim: dict) -> str:
    """The conversation up to the first call that changes state, without the knowledge-base tools."""
    lines, skip = [], set()
    for m in sim["messages"]:
        who = "customer" if m["role"] == "user" else "agent"
        if m["role"] == "tool":
            if m.get("id") not in skip:
                lines.append(f"answer:\n{m.get('content') or ''}")
            continue
        if m["role"] not in ("user", "assistant"):
            continue
        for call in m.get("tool_calls") or []:
            arguments = call["arguments"] if isinstance(call["arguments"], dict) else json.loads(call["arguments"] or "{}")
            if any(mutates(tool) and tool != "log_verification" for tool, _, _ in calls([(call["name"], arguments)])):
                return "\n".join(lines)
            if RETRIEVAL.match(call["name"]):
                skip.add(call["id"])
                continue
            lines.append(f"{who} calls {call['name']}({json.dumps(arguments)})")
        if m.get("content"):
            if m["role"] == "user" and any(token in m["content"] for token in (STOP, TRANSFER, OUT_OF_SCOPE)):
                break
            lines.append(f"{who}: {m['content']}")
    return "\n".join(lines)


def system(sim: dict) -> str:
    return f"{EXTRACT}\n\n<conversation>\n{seen(sim)}\n</conversation>"


def name(sim: dict) -> str:
    return f"{sim['task_id']}/{sim.get('trial', 0)}"


def extract(sim: dict, task: dict, cache: reach.Cache, ask, by: str = "resolver") -> dict:
    """Find the key, ask for the slots of its entries, replay them, and grade the replay."""
    entries, cost, key_answer = cache.graphs["entries"], 0.0, None
    if by == "model":
        reply = ask(key_system(sim, cache), f"Which procedures does conversation {name(sim)} need?")
        cost, key_answer = reply["cost"], reply["content"]
        named = key_ids(key_answer, cache) or []
    else:
        named = resolved(sim)
    order = engine_key(named, cache)
    row = {"conversation": name(sim), "task": sim["task_id"], "trial": sim.get("trial", 0), "key": order, "key_by": by, "key_answer": key_answer,
           "resolver_key": engine_key(resolved(sim), cache), "covered": reach.covered(task, cache) == "covered",
           "gold_key": [pid for unit in reach.key(task, cache) for pid in unit], "a2_reward": (sim.get("reward_info") or {}).get("reward"), "slots": {}, "answers": {}, "unread": [], "cost": cost}
    if not order:
        return {**row, "outcome": "idle", "calls": []}
    activations = []
    for pid in ["verify", *order]:
        if not entries[pid].get("slots"):
            given = [{}]
        else:
            reply = ask(system(sim), reach.request(name(sim), pid, entries[pid]))
            row["cost"] += reply["cost"]
            row["answers"][pid] = reply["content"]
            given = reach.slot_sets(reply["content"], entries[pid])
            if given is None:
                row["unread"].append(pid)
                given = []
        row["slots"][pid] = given
        activations += [{"entry": pid, "slots": one} for one in given]
    result = pr.replay(task, cache.graphs, activations)
    return {**row, "outcome": reach.outcome(result), **{key: result[key] for key in ("exact", "db_match", "db_corrected", "stopped", "missing", "calls")},
            "extra": [what for found in result["faults"].values() for kind, *what in found if kind == "extra"]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    for command_name, about in (("prompts", "write what would be asked, call no model, run no entry"), ("run", "billed: ask for the slots, replay")):
        command = sub.add_parser(command_name, help=about)
        command.add_argument("--earlier", help="an earlier compile, whose promoted entry runs for a fragment that has none in COMPILE_DIR")
        command.add_argument("results", help="results.json of saved A2 conversations")
        command.add_argument("compile_dir")
        command.add_argument("out")
    run = sub.choices["run"]
    run.add_argument("--budget", type=float, required=True)
    run.add_argument("--model", default="haiku55")
    run.add_argument("--effort", default="low")
    run.add_argument("--workers", type=int, default=6)
    run.add_argument("--key", default="resolver", choices=("resolver", "model"))
    args = ap.parse_args()
    logger.disable("tau2")
    cache, out = reach.load(args.compile_dir, args.earlier), Path(args.out)
    sims = json.loads(Path(args.results).read_text())["simulations"]
    tasks = {**reach.tasks("train"), **reach.tasks("test")}
    entries = cache.graphs["entries"]
    asked = [(sim, pid) for sim in sims for pid in (["verify", *engine_key(resolved(sim), cache)] if engine_key(resolved(sim), cache) else []) if entries[pid].get("slots")]
    print(f"{len(sims)} conversations, {sum(bool(engine_key(resolved(sim), cache)) for sim in sims)} with a resolver key, {len(asked)} slot requests with it, "
          f"key prompts {sum(len(key_system(sim, cache)) for sim in sims):,} characters, "
          f"system prompts {sum(len(system(sim)) for sim, _ in asked):,} characters in all, the longest {max((len(system(sim)) for sim, _ in asked), default=0):,}")
    if args.command == "prompts":
        (out / "prompts").mkdir(parents=True, exist_ok=True)
        for sim, pid in asked:
            (out / "prompts" / f"{sim['task_id']}_{sim.get('trial', 0)}__{re.sub(r'[^A-Za-z0-9]+', '_', pid)}.txt").write_text(f"{system(sim)}\n\n=== user ===\n{reach.request(name(sim), pid, entries[pid])}\n")
        return
    ask = comp.Answers(out / "answers", args.model, args.effort, args.budget)

    def one(sim: dict) -> dict | None:
        try:
            return extract(sim, tasks[sim["task_id"]], cache, ask, args.key)
        except comp.OverBudget as stop:
            print(f"{name(sim)}: not asked: {stop}", flush=True)
            return None

    with ThreadPoolExecutor(args.workers) as pool:
        rows = [row for row in pool.map(one, sims) if row]
    made = {"results": args.results, "compile": args.compile_dir, "earlier": args.earlier, "key": args.key, "model": args.model, "effort": args.effort, "budget": args.budget,
            "new_calls_cost": ask.spent, "conversations": len(sims), "created_at": datetime.now().isoformat()}
    out.mkdir(parents=True, exist_ok=True)
    (out / "extract.json").write_text(json.dumps({"meta": made, "rows": rows}, indent=1) + "\n")
    for group in ("covered", "not covered"):
        print(group, dict(Counter(row["outcome"] for row in rows if row["covered"] == (group == "covered"))))
    print(f"answers cost ${sum(row['cost'] for row in rows):.2f}, of which new ${ask.spent:.2f}; unread {sum(len(row['unread']) for row in rows)} -> {out / 'extract.json'}")


if __name__ == "__main__":
    main()
