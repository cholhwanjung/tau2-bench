"""Records of graded-correct conversations, and the graph that repeats them (PLAN 24.15, the wider graph).

A record is a conversation that was graded correct, kept as its turns: what the customer said, then the calls the
agent made that change something, then what the agent said. The graph is the records, found by a key that code
makes: the customer the agent verified and a snapshot of that customer's records, read with the same look-ups in
every conversation. A live conversation whose key has a record, and whose customer has said what the recorded
customer had said (ALIGN, one small model call per customer message), gets the record's calls and replies
repeated by code (record_agents.py). The same key and the same customer answers give the same calls.

  state        (customer id, snapshot, how far the record has been repeated, what the customer has said)
  observation  the customer's message; the model is asked only whether, taken with the earlier ones, it says what
               the recorded customer had said up to a point: SAME, NOT_YET or DIFFERENT
  action       SAME: the record's next calls and reply, as recorded. NOT_YET: the agent's model answers and the
               record waits. DIFFERENT: the record is left and the agent's model goes on alone.
  feedback     a conversation graded correct that did not come from a record becomes a record; a record that was
               repeated to its end in a conversation graded wrong is taken out

usage:
  PYTHONPATH=src uv run python -m experiments.tau_knowledge.record_graph add [--graph GRAPH] [--offline] [--label L] RESULTS OUT
  PYTHONPATH=src uv run python -m experiments.tau_knowledge.record_graph check RESULTS        # no model call
add writes to OUT the graph in GRAPH (none: an empty one) after the feedback of the conversations in RESULTS, graded
with the corrected grading (procedure_replay.corrected). --offline reads the snapshot from the task's initial state
instead of the conversation (for conversations of agents that took none). check prints, for saved conversations,
whether repeating a record's calls on its own task gives the graded state, and how well the key and the customer's
values hold between the trials of a task.

A record's name ("source": the label of its run, the task and the trial) tells records apart and is read by the
analysis; the agent never reads a task from it.
"""
import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from loguru import logger

from experiments.tau_knowledge import procedure_graph as pg
from experiments.tau_knowledge import procedure_replay as pr
from experiments.tau_knowledge.plan_cache import mentions
from experiments.tau_knowledge.plan_cache_analysis import canonical, mutates
from tau2.data_model.message import ToolCall
from tau2.data_model.tasks import Task
from tau2.user.user_simulator_base import OUT_OF_SCOPE, STOP, TRANSFER

SNAPSHOT = ("get_user_information_by_id", "get_credit_card_accounts_by_user", "get_credit_card_transactions_by_user", "get_referrals_by_user")
VERDICTS = ("SAME", "NOT_YET", "DIFFERENT")
POINT = "=== point ==="
ALIGN = f"""You compare a live customer-support conversation of a bank with a recorded one. The recorded conversation handled its customer's request correctly. If the live customer is making the same request, the recorded handling is repeated for them step by step.

<recorded> is the recorded conversation. The line "{POINT}" marks the place in question: what the recorded agent did right after it is about to be repeated for the live customer. <live> is the live conversation so far. <values>, when given, lists values that the recorded agent's next actions took from what the recorded customer had said.

Decide whether the live customer has, by now, said everything the recorded customer had said up to the point.
- SAME: every request, piece of information, choice and confirmation that the recorded customer gave up to the point has been given by the live customer too, with the same values, and every value in <values> has been given by the live customer. Different wording, order or politeness does not matter. Saying early what the recorded customer says only after the point does not matter either.
- NOT_YET: nothing the live customer said conflicts with the recorded conversation, but something the recorded customer had given up to the point is still missing: a detail, a choice, a confirmation.
- DIFFERENT: the live customer asks for something the recorded customer never asks for, gives a different value, makes a different choice, or declines what the recorded customer accepted.

First write, in one or two sentences, what the recorded customer had given up to the point and whether the live customer has given each of those. Then answer on a last line with one word: SAME, NOT_YET or DIFFERENT."""


def call_key(name: str, arguments: dict) -> tuple[str, str]:
    """A call as it is counted: the name and the arguments, a wrapped tool's arguments read as values."""
    if isinstance(arguments.get("arguments"), str):
        try:
            arguments = {**arguments, "arguments": json.loads(arguments["arguments"])}
        except json.JSONDecodeError:
            pass
    return name, canonical(arguments)


def repeated(name: str) -> bool:
    """Whether a record's agent call is repeated: it changes something (opening a tool included) or hands the
    customer over, and is not the verification, which every conversation makes for itself."""
    return (mutates(name) or name == "transfer_to_human_agents") and name != "log_verification"


def turns(messages: list[dict]) -> list[dict]:
    """A saved conversation as turns: the customer's message (and the calls the customer made before it), the
    agent's successful repeated calls, the agent's reply. The last turn has no reply when the customer ended."""
    answers = {m["id"]: m.get("content") or "" for m in messages if m["role"] == "tool"}
    found, own = [], []
    for m in messages:
        if m["role"] == "user":
            own += [{"name": c["name"], "arguments": c["arguments"]} for c in m.get("tool_calls") or [] if not answers.get(c["id"], "").startswith(pg.FAILED)]
            if m.get("content"):
                end = any(token in m["content"] for token in (STOP, TRANSFER, OUT_OF_SCOPE))
                if found and not found[-1]["calls"] and found[-1]["reply"] is None:  # the customer spoke, made a call and spoke again: one turn
                    found[-1].update(customer=f"{found[-1]['customer']}\n{m['content']}", customer_calls=found[-1]["customer_calls"] + own, end=end)
                else:
                    found.append({"customer": m["content"], "customer_calls": own, "calls": [], "reply": None, "end": end})
                own = []
        elif m["role"] == "assistant" and found:
            found[-1]["calls"] += [{"name": c["name"], "arguments": c["arguments"]} for c in m.get("tool_calls") or []
                                   if repeated(c["name"]) and c["id"] in answers and not answers[c["id"]].startswith(pg.FAILED)]
            if m.get("content") and not m.get("tool_calls"):
                found[-1]["reply"] = m["content"]
    return found


def verification(messages: list[dict]) -> tuple[dict, int] | None:
    """The agent's first successful verification call and the turn it was made in."""
    answers = {m["id"]: m.get("content") or "" for m in messages if m["role"] == "tool"}
    turn = -1
    for m in messages:
        turn += m["role"] == "user" and bool(m.get("content"))
        for c in (m.get("tool_calls") or []) if m["role"] == "assistant" else []:
            if c["name"] == "log_verification" and c["id"] in answers and not answers[c["id"]].startswith(pg.FAILED):
                return c["arguments"], turn
    return None


def digest(answers: list[str]) -> str:
    return hashlib.sha256(json.dumps(answers).encode()).hexdigest()[:16]


def snapshot_of(task: dict, customer: str) -> str:
    """The snapshot an agent takes of a customer at the task's initial state."""
    env = pr.environment(Task.model_validate(task))
    return digest([env.get_response(ToolCall(id="snapshot", name=name, arguments={"user_id": customer}, requestor="assistant")).content or "" for name in SNAPSHOT])


def trace_of(sim: dict) -> dict:
    """What the record agent noted in a conversation: the last note."""
    notes = [(m.get("raw_data") or {}).get("record_graph") for m in sim["messages"] if m["role"] == "assistant"]
    return next((note for note in reversed(notes) if note), {})


def record(sim: dict, task: dict | None = None, label: str = "") -> dict:
    """A conversation as a record. task: read the snapshot from the task's initial state, not from the conversation.
    label: put before the record's name, which has to differ between the runs a graph is fed from."""
    verified = verification(sim["messages"])
    customer = verified[0].get("user_id") if verified else None
    snapshot = (snapshot_of(task, customer) if task else trace_of(sim).get("snapshot")) if customer else None
    return {"source": f"{label}{sim['task_id']}/{sim.get('trial', 0)}", "customer": customer, "snapshot": snapshot,
            "verified_at": verified[1] if verified else None, "turns": turns(sim["messages"])}


def candidates(graph: dict, customer: str | None, snapshot: str | None, said: str) -> list[dict]:
    """The records under a key, the one whose customer's words are the most like the live customer's first."""
    words = lambda text: set(re.findall(r"[a-z0-9']+", text.lower()))
    live = words(said)

    def likeness(one: dict) -> float:
        point = one["verified_at"] or 0
        recorded = words(" ".join(turn["customer"] for turn in one["turns"][: point + 1]))
        return len(live & recorded) / (len(live | recorded) or 1)

    mine = [one for one in graph["records"] if one["customer"] == customer and one["snapshot"] == snapshot]
    return sorted(mine, key=likeness, reverse=True)  # a stable sort: equal ones stay in the order they were added


def recorded_text(one: dict, point: int) -> str:
    lines = []
    for place, turn in enumerate(one["turns"]):
        lines.append(f"customer: {turn['customer']}")
        if place == point:
            lines.append(POINT)
        if turn["reply"]:
            lines.append(f"agent: {turn['reply']}")
    return "\n".join(lines)


def align_request(one: dict, point: int, transcript: list[str]) -> str:
    values = said_values(one, point)
    listed = f"\n\n<values>\n{json.dumps(values)}\n</values>" if values else ""
    return f"<recorded>\n{recorded_text(one, point)}\n</recorded>\n\n<live>\n" + "\n".join(transcript) + f"\n</live>{listed}"


def verdict(text: str | None) -> str:
    """The last verdict word of an answer; an answer without one is DIFFERENT: nothing is repeated on it."""
    found = re.findall(r"NOT[_ ]YET|SAME|DIFFERENT", text or "")
    return found[-1].replace(" ", "_") if found else "DIFFERENT"


def waiting(one: dict, point: int, done: Counter) -> list[dict]:
    """The record's calls up to a turn that the conversation has not made yet: a call already made (the same name
    and arguments) is not made again."""
    left, found = Counter(done), []
    for turn in one["turns"][: point + 1]:
        for call in turn["calls"]:
            key = call_key(call["name"], call["arguments"])
            if left[key]:
                left[key] -= 1
            else:
                found.append(call)
    return found


def said_values(one: dict, point: int) -> list:
    """The values in the calls of a turn that the recorded customer had said by then."""
    said = " ".join(turn["customer"] for turn in one["turns"][: point + 1])

    def leaves(value):
        if isinstance(value, dict):
            return [leaf for v in value.values() for leaf in leaves(v)]
        if isinstance(value, list):
            return [leaf for v in value for leaf in leaves(v)]
        return [value] if isinstance(value, (str, int, float)) and not isinstance(value, bool) else []

    values = [leaf for call in one["turns"][point]["calls"] for leaf in leaves(json.loads(call_key(call["name"], call["arguments"])[1]))]
    return [value for value in dict.fromkeys(values) if mentions(value, said)]


# --- grading and feedback ------------------------------------------------------------------------

def passes(sim: dict, task: dict) -> bool:
    """The corrected grading of a saved conversation (the grading of the earlier runs)."""
    info = sim.get("reward_info") or {}
    if task["evaluation_criteria"].get("reward_basis") != ["DB"]:
        return (info.get("reward") or 0) >= 1
    if (info.get("db_check") or {}).get("db_match"):
        return True
    model = Task.model_validate(task)
    reference = pr.environment(model)
    for action in model.evaluation_criteria.actions or []:
        reference.get_response(ToolCall(id="gold", name=action.name, arguments=action.arguments, requestor=action.requestor))
    made = [ToolCall(id=c["id"], name=c["name"], arguments=c["arguments"], requestor=c.get("requestor") or "assistant")
            for m in sim["messages"] for c in m.get("tool_calls") or [] if not c["name"].startswith("KB_")]
    return pr.corrected(model, made) == (reference.get_db_hash(), reference.get_user_db_hash())


def feedback(graph: dict, results: dict, offline: bool = False, label: str = "") -> tuple[dict, dict]:
    """The graph after the conversations of a run were graded, and what was done."""
    tasks = {task["id"]: task for task in results["tasks"]}
    records, did = list(graph["records"]), Counter()
    for sim in sorted(results["simulations"], key=lambda s: (s["task_id"], s.get("trial", 0))):
        task, note = tasks[sim["task_id"]], trace_of(sim)
        passed = passes(sim, task)
        did["conversations"] += 1
        did["passed"] += passed
        if note.get("record") and note.get("completed") and not passed:
            before = len(records)
            records = [one for one in records if one["source"] != note["record"]]
            did["records taken out"] += before - len(records)
        elif passed and not (note.get("record") and note.get("completed")):
            records.append(record(sim, task if offline else None, label))
            did["records added"] += 1
    return {"records": records}, dict(did)


# --- the offline check ---------------------------------------------------------------------------

def check(results: dict) -> None:
    tasks = {task["id"]: task for task in results["tasks"]}
    by = defaultdict(list)
    for sim in results["simulations"]:
        by[sim["task_id"]].append(sim)
    passed = {(sim["task_id"], sim.get("trial", 0)): passes(sim, tasks[sim["task_id"]]) for sim in results["simulations"]}
    print(f"{len(results['simulations'])} conversations, {sum(passed.values())} pass, tasks with a pass {len({t for (t, _), ok in passed.items() if ok})}")
    held = total = verified = shaped = 0
    guard = Counter()
    for task_id, sims in by.items():
        task = tasks[task_id]
        model = Task.model_validate(task)
        reference = pr.environment(model)
        for action in model.evaluation_criteria.actions or []:
            reference.get_response(ToolCall(id="gold", name=action.name, arguments=action.arguments, requestor=action.requestor))
        wanted = (reference.get_db_hash(), reference.get_user_db_hash())
        for sim in sims:
            if not passed[(task_id, sim.get("trial", 0))]:
                continue
            one, own = record(sim, task), verification(sim["messages"])
            verified += own is not None
            shaped += all(turn["reply"] or turn["end"] for turn in one["turns"])
            if task["evaluation_criteria"].get("reward_basis") == ["DB"]:  # only these are judged by the state
                made = [("assistant", "log_verification", own[0])] if own else []
                for turn in one["turns"]:
                    made += [("user", c["name"], c["arguments"]) for c in turn["customer_calls"]] + [("assistant", c["name"], c["arguments"]) for c in turn["calls"]]
                total += 1
                held += pr.corrected(model, [ToolCall(id=str(n), name=name, arguments=arguments, requestor=who) for n, (who, name, arguments) in enumerate(made)]) == wanted
            for other in sims:
                if other is sim:
                    continue
                said = " ".join(m["content"] for m in other["messages"] if m["role"] == "user" and m.get("content"))
                for point in range(len(one["turns"])):
                    values = said_values(one, point)
                    if values:
                        guard["turns with a value the recorded customer said"] += 1
                        guard["of which the other trial's customer says every value"] += all(mentions(value, said) for value in values)
    print(f"records (passing conversations): with a verification {verified}; with a reply in every turn but the last {shaped}")
    print(f"repeating a record's calls (its verification, the customer's calls, the agent's repeated calls) on its own task gives the graded state: {held} of {total} records of tasks graded by the state")
    print(f"values across trials: {dict(guard)}")
    keys = defaultdict(set)
    for task_id, task in tasks.items():
        gold = next((a["arguments"] for a in task["evaluation_criteria"]["actions"] or [] if a["name"] == "log_verification"), None)
        if gold:
            keys[(gold["user_id"], snapshot_of(task, gold["user_id"]))].add(task_id)
    print(f"keys (customer, snapshot) from the tasks' initial states: {len(keys)} keys for {sum(len(v) for v in keys.values())} tasks with a verification; "
          f"tasks that share their key with another task: {sorted(t for v in keys.values() if len(v) > 1 for t in v)}")
    logged = sum(verification(sim["messages"]) is not None for task_id, sims in by.items() for sim in sims if any(a["name"] == "log_verification" for a in tasks[task_id]["evaluation_criteria"]["actions"] or []))
    print(f"conversations of tasks with a verification in which the agent logged one: {logged} of {sum(len(sims) for task_id, sims in by.items() if any(a['name'] == 'log_verification' for a in tasks[task_id]['evaluation_criteria']['actions'] or []))}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    add = sub.add_parser("add", help="the graph after the feedback of a run's conversations")
    add.add_argument("--graph", help="the graph so far (default: empty)")
    add.add_argument("--offline", action="store_true", help="read snapshots from the tasks' initial states")
    add.add_argument("--label", default="", help="put before the names of the records this run adds (they must differ between runs)")
    add.add_argument("results")
    add.add_argument("out")
    look = sub.add_parser("check", help="no model call: what records of saved conversations would hold")
    look.add_argument("results")
    args = ap.parse_args()
    logger.disable("tau2")
    results = json.loads(Path(args.results).read_text())
    if args.command == "check":
        check(results)
        return
    graph = json.loads(Path(args.graph).read_text()) if args.graph else {"records": []}
    graph, did = feedback(graph, results, args.offline, args.label)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(graph, indent=1) + "\n")
    print(f"{did}; {len(graph['records'])} records -> {args.out}")


if __name__ == "__main__":
    main()
