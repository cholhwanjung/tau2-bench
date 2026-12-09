"""Replay procedure graphs on tasks and compare the calls with gold: the check that promotes an entry (PLAN 24.15, stage 0a).

usage: PYTHONPATH=src uv run python -m experiments.tau_knowledge.procedure_replay GRAPHS.json

No model call. For each task under "examples" in the file, the entries are run with the slots given there, in a
fresh environment at the task's initial state. Every call the engine asks for is executed for real, a call the
customer runs as the customer. The graded calls that ran are then compared with the task's gold.

  graded call  an executed call of a discoverable tool or of a state-changing tool, as (tool, arguments). A call
               that changes state is counted. A look-up (a read-only discoverable tool) is made or not made, however
               many times: entries look things up for themselves, and the databases do not show a look-up made again.
               As in the corrected grading: a whole number is one value however written, the free-text `reason`
               of close_bank_account_7392 is dropped, and a read-only discoverable tool gold never calls is dropped.
  exact        the entries ran to their end and the graded calls equal gold's
  db_match     the databases equal those after gold's actions, as tau2 compares them (shown beside `exact`)
  db_corrected the same once three grader artifacts are undone, as the corrected grading of the closed experiment
               does (experiment-notes/scripts/rescore_artifacts_2026-12-02.py): the calls that ran are made again
               on a fresh environment without the look-ups of a tool gold never calls (every call through the
               wrapper leaves a row), without the `reason` of close_bank_account_7392, and with gold's spelling
               of a whole number
  fault        what an entry did wrong on a task: it stopped, it changed state beyond gold's calls ("extra"), or a
               gold call of one of its tools was made by nothing ("missing"). Calls are matched to gold in the order
               they ran, so when two entries make the same state change the later one carries the extra call.
  wider        a look-up of a tool gold calls, with arguments gold never used: noted per entry, and the task is not
               exact, but it is no fault. The databases do not show it (train task_094: an entry that reads the
               transactions of every account leaves db_match true), a look-up tool gold never calls was already
               dropped, and an entry that reads more needs no slot to say which.
  promoted     an entry is promoted when at least one example task starts it and it has no fault on any of them.
               When an entry stops, the entries after it on that task are not started: the task says nothing of them.

A task can fail to be exact with no entry at fault: gold then has calls of tools that no entry run on it covers.
Only train tasks are replayed: promotion must not look at the test set.
"""
import json
import sys
from collections import Counter
from pathlib import Path

from loguru import logger

from experiments.tau_knowledge import procedure_graph as pg
from experiments.tau_knowledge.plan_cache_analysis import TRANSFERS, calls, canonical, gold_actions, mutates
from tau2.data_model.message import ToolCall
from tau2.data_model.tasks import Task
from tau2.domains.banking_knowledge.environment import get_environment
from tau2.domains.banking_knowledge.tools import KnowledgeTools, KnowledgeUserTools
from tau2.domains.banking_knowledge.utils import KNOWLEDGE_TASK_SET_PATH
from tau2.environment.toolkit import DISCOVERABLE_ATTR

SPLIT_PATH = Path(__file__).parent / "split.json"
DISCOVERABLE = {name for kit in (KnowledgeTools, KnowledgeUserTools) for name, tool in vars(kit).items() if getattr(tool, DISCOVERABLE_ATTR, False)}


def environment(task: Task):
    """A fresh environment at the task's initial state. Without knowledge tools: nothing is embedded or searched."""
    env = get_environment(retrieval_variant="no_knowledge")
    state = task.initial_state
    env.set_state(state and state.initialization_data, state and state.initialization_actions, (state and state.message_history) or [])
    return env


def graded(actions: list[tuple[str, dict]], gold_tools: set[str] | None = None) -> Counter:
    """The graded calls among the actions, with counts. gold_tools: drop read-only discoverable tools outside it."""
    out = Counter()
    for tool, args, discoverable in calls(actions):
        if tool in TRANSFERS or not (discoverable or mutates(tool)):
            continue
        if gold_tools is not None and not mutates(tool) and tool not in gold_tools:
            continue
        if tool == "close_bank_account_7392":
            args = {name: value for name, value in args.items() if name != "reason"}
        out[(tool, canonical(args))] += 1
    return out


def corrected(model: Task, made: list[ToolCall]) -> tuple[str, str]:
    """The database hashes after the calls that were made, with the three grader artifacts undone."""
    gold = {(a.name, tool, canonical(args)): a.arguments for a in model.evaluation_criteria.actions or [] for tool, args, _ in calls([(a.name, a.arguments)])}
    gold_tools = {tool for _, tool, _ in gold}
    env = environment(model)
    for call in made:
        arguments = call.arguments
        for tool, args, discoverable in calls([(call.name, arguments)]):
            if discoverable and not mutates(tool) and tool not in gold_tools:
                break
            if tool == "close_bank_account_7392" and "reason" in args:
                args = {name: value for name, value in args.items() if name != "reason"}
                arguments = {**arguments, "arguments": json.dumps(args)}
            arguments = gold.get((call.name, tool, canonical(args)), arguments)
        else:
            env.get_response(ToolCall(id=call.id, name=call.name, arguments=arguments, requestor=call.requestor))
    return env.get_db_hash(), env.get_user_db_hash()


def replay(task: dict, graphs: dict, activations: list[dict]) -> dict:
    """Run the entries on a task as the activations say and compare what ran with the task's gold."""
    model = Task.model_validate(task)
    env, conversation = environment(model), pg.Conversation(graphs, DISCOVERABLE)
    ran, faults, stopped = [], {}, None  # faults has the entries that were started, each with what it did wrong
    made = []  # every call the environment executed, also one whose answer stopped the entry

    def answer(call: pg.Call) -> str:
        made.append(ToolCall(id=str(len(made)), name=call.name, arguments=call.arguments, requestor="user" if call.actor == "customer" else "assistant"))
        return env.get_response(made[-1]).content

    for activation in activations:
        faults.setdefault(activation["entry"], [])
        try:
            for call in pg.drive(conversation.run(activation["entry"], activation["slots"]), answer):
                ran.append((activation["entry"], call.name, call.arguments))
        except pg.Stopped as stop:
            stopped = str(stop)
            faults[activation["entry"]].append(["stopped", stopped])
            break
    reference = environment(model)
    for action in model.evaluation_criteria.actions or []:
        reference.get_response(ToolCall(id="gold", name=action.name, arguments=action.arguments, requestor=action.requestor))
    gold = graded(gold_actions(task))
    left, extra, wider = Counter(gold), False, {}  # left: the gold calls nothing has made yet
    for entry_id, name, arguments in ran:
        for key in graded([(name, arguments)], {tool for tool, _ in gold}):
            if left[key]:
                left[key] = left[key] - 1 if mutates(key[0]) else 0
            elif mutates(key[0]):
                extra = True
                faults[entry_id].append(["extra", *key])
            elif key not in gold and list(key) not in wider.setdefault(entry_id, []):  # a look-up gold makes may be made again
                wider[entry_id].append(list(key))
    for entry_id in faults:
        tools = {node.get("tool") for node in graphs["entries"].get(entry_id, {}).get("nodes") or []}
        faults[entry_id] += [["missing", *key] for key in sorted(left.elements()) if key[0] in tools]
    wanted = (reference.get_db_hash(), reference.get_user_db_hash())
    db_match = (env.get_db_hash(), env.get_user_db_hash()) == wanted
    return {
        "exact": stopped is None and not extra and not any(wider.values()) and not any(left.values()),
        "db_match": db_match,
        "db_corrected": db_match or corrected(model, made) == wanted,
        "stopped": stopped,
        "missing": sorted(left.elements()),
        "faults": faults,
        "wider": {entry_id: keys for entry_id, keys in wider.items() if keys},
        "calls": [[call.name, call.arguments, call.requestor] for call in made],
    }


def check(graphs: dict, tasks: dict[str, dict]) -> tuple[dict[str, dict], dict[str, bool]]:
    """(the replay of every example task, whether each entry is promoted)."""
    examples = graphs.get("examples") or {}
    results = {task_id: replay(tasks[task_id], graphs, activations) for task_id, activations in examples.items()}
    promoted = {}
    for entry_id in graphs["entries"]:
        runs_it = [task_id for task_id in examples if entry_id in results[task_id]["faults"]]
        promoted[entry_id] = bool(runs_it) and not any(results[task_id]["faults"][entry_id] for task_id in runs_it)
    return results, promoted


def main() -> None:
    logger.disable("tau2")  # the environment logs every tool answer
    graphs = pg.load(sys.argv[1])
    outside = sorted(set(graphs.get("examples") or {}) - set(json.load(open(SPLIT_PATH))["train"]))
    if outside:
        sys.exit(f"examples outside the train split are not replayed: {outside}")
    tasks = {task_id: json.load(open(Path(KNOWLEDGE_TASK_SET_PATH) / f"{task_id}.json")) for task_id in graphs.get("examples") or {}}
    results, promoted = check(graphs, tasks)
    for task_id, result in results.items():
        print(f"{task_id}: exact {result['exact']}, db_match {result['db_match']}, db_corrected {result['db_corrected']}")
        for tool, arguments in result["missing"]:
            print(f"    gold call nothing made: {tool} {arguments}")
        for entry_id, found in result["faults"].items():
            for fault in [*found, *(["wider", *key] for key in result["wider"].get(entry_id, ()))]:
                print(f"    {entry_id}: {' '.join(fault)}")
    for entry_id, ok in promoted.items():
        print(f"{entry_id}: {'promoted' if ok else 'not promoted'}")


if __name__ == "__main__":
    main()
