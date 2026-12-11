"""The tree of a request's trajectories (PLAN 24.15, 2026-12-11): the record graph with GDP-Zero's open-loop tree.

GDP-Zero (arXiv 2305.13660) plans a dialogue turn with a tree whose node is the sequence of actions that reaches it,
not the utterances; a node keeps visit counts and values and a cache of the utterances that were made there. This
module keeps that structure and drops the search: a visit is a real conversation, and the value is its grade.

  path     a conversation as record_graph keeps one (turns: the customer's words, the agent's repeated calls, the
           agent's reply), with "grade": None until it is graded, then True or False. Every conversation is
           stored when it ends, graded or not, passed or not.
  key      (the customer the agent verified, the snapshot of that customer's records), as in record_graph;
           conversations that verified nobody share one key.
  node     under a key, the calls made so far that changed something for the customer, in any order and without
           the arguments the agent words itself (shape): the state. Paths that made exactly those first are the
           node's visits. Opening a tool and wrapped look-ups are repeated with a path but are not in the state.
  child    the calls of the next turn that has any (an action), or END. A child keeps N (paths through it), the
           graded ones and the passed ones: Q = passed / graded.
  history  a passed path of a child: the node's cache of real customer words and agent replies.

The tree is not stored: it is read off the paths each time (children). A choice among children and histories is
made by code and is the same for the same paths and the same conversation: only a child with a passed path is
repeated; histories whose customer's words are the most like the live customer's come first (which request it is),
and among those the child with the higher Q, then the higher N, then the path stored first (which branch).

usage:
  PYTHONPATH=src uv run python -m experiments.tau_knowledge.trajectory_tree add [--tree TREE] [--label L] [--ungraded] [--offline] RESULTS OUT
  PYTHONPATH=src uv run python -m experiments.tau_knowledge.trajectory_tree grade TREE RESULTS OUT [--label L]
  PYTHONPATH=src uv run python -m experiments.tau_knowledge.trajectory_tree show TREE
add stores every conversation of RESULTS (those without messages are skipped) with its corrected grade, or with
none (--ungraded). grade sets the grades of the stored paths of RESULTS's conversations. show prints the tree's size.
"""
import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from loguru import logger

from experiments.tau_knowledge import record_graph as rg
from experiments.tau_knowledge.plan_cache import NOTE
from experiments.tau_knowledge.plan_cache_analysis import canonical, mutates

END = "END"
CANDIDATES = 3  # histories tried at one customer message, the most alike first
UNLOCK, WRAPPER = "unlock_discoverable_agent_tool", "call_discoverable_agent_tool"
FREE = ("reason", "summary")  # arguments the agent words itself: passed conversations of one request differ in them


def source(sim: dict, label: str = "") -> str:
    return f"{label}{sim['task_id']}/{sim.get('trial', 0)}"


def path(sim: dict, task: dict | None = None, label: str = "", grade: bool | None = None) -> dict:
    """A conversation as a path. task: read the snapshot from the task's initial state, not from the conversation."""
    return {**rg.record(sim, task, label), "grade": grade}


def key_of(one: dict) -> tuple:
    return one["customer"], one["snapshot"]


def shape(key: tuple[str, str]) -> tuple[str, str] | None:
    """A call (as record_graph.call_key gives it) as the tree counts it for the state: without the arguments the
    agent words itself (FREE). None for a call that leaves the customer's records as they are: opening a tool, a
    wrapped look-up. Such calls are repeated with a path but are not part of where a conversation is."""
    name, arguments = key[0], json.loads(key[1])
    if name == UNLOCK or (name == WRAPPER and not mutates(arguments.get("agent_tool_name") or "")):
        return None

    def plain(value):
        if isinstance(value, dict):
            return {k: plain(v) for k, v in value.items() if k not in FREE}
        return [plain(v) for v in value] if isinstance(value, list) else value

    return name, canonical(plain(arguments))


def groups(one: dict) -> list[tuple[int, Counter]]:
    """A path's actions: (turn, the shapes of the turn's calls) for each turn that has a call with a shape."""
    found = []
    for place, turn in enumerate(one["turns"]):
        shapes = Counter(filter(None, (shape(rg.call_key(call["name"], call["arguments"])) for call in turn["calls"])))
        if shapes:
            found.append((place, shapes))
    return found


def live(made: Counter) -> Counter:
    """The state of a conversation: the shapes of the calls it made (made: by record_graph.call_key)."""
    found = Counter()
    for key, n in made.items():
        if rg.repeated(key[0]) and shape(key) is not None:
            found[shape(key)] += n
    return found


def waiting(one: dict, point: int, made: Counter) -> list[dict]:
    """The path's calls up to a turn that the conversation has not made yet. A call with a shape is made when a
    call of that shape was made (the agent's own words may differ); any other, when the very call was made."""
    exact, shaped, found = Counter(made), live(made), []
    for turn in one["turns"][: point + 1]:
        for call in turn["calls"]:
            key = rg.call_key(call["name"], call["arguments"])
            left, name = (shaped, shape(key)) if shape(key) is not None else (exact, key)
            if left[name]:
                left[name] -= 1
            else:
                found.append(call)
    return found


def position(one: dict, state: Counter) -> int | None:
    """How many of the path's actions a state (live) has made: the next action's number. The next one may be made
    in part. None: the state is not a beginning of the path."""
    left = Counter(state)
    for number, (_, calls) in enumerate(groups(one)):
        if calls - left:  # this action is not made in full
            return None if left - calls else number  # a live call outside it: the live calls went another way
        left = left - calls
    return None if left else len(groups(one))


def action(one: dict, number: int) -> str:
    found = groups(one)
    return json.dumps(sorted(found[number][1].elements())) if number < len(found) else END


def children(paths: list[dict], state: Counter) -> list[dict]:
    """The children of the node the live calls are at, among paths of one key: the action, its paths with their
    positions, N, graded, passed. The best first: Q, then N, then the path stored first."""
    found: dict[str, dict] = {}
    for order, one in enumerate(paths):
        number = position(one, state)
        if number is None:
            continue
        child = found.setdefault(action(one, number), {"paths": [], "first": order})
        child["paths"].append((one, number))
    for name, child in found.items():
        grades = [one["grade"] for one, _ in child["paths"]]
        child.update(action=name, n=len(grades), graded=sum(g is not None for g in grades), passed=sum(g is True for g in grades))
    q = lambda child: child["passed"] / child["graded"] if child["graded"] else -1.0
    return sorted(found.values(), key=lambda child: (-q(child), -child["n"], child["first"]))


def words(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9']+", text.lower()))


def histories(kids: list[dict], said: list[str], ruled_out=()) -> list[tuple[dict, int, dict]]:
    """The passed paths that may be repeated at a node: (path, the next action's number, its child). said: the live
    customer's messages so far. The CANDIDATES whose customer's first messages, as many as the live customer has
    sent, are the most like them in their words; then by their child's place among the children."""
    live, found = words(" ".join(said)), []
    for rank, child in enumerate(kids):
        for one, number in child["paths"]:
            if one["grade"] is True and (one["source"], number) not in ruled_out:
                recorded = words(" ".join(turn["customer"] for turn in one["turns"][: max(len(said), 1)]))
                found.append((-len(live & recorded) / (len(live | recorded) or 1), rank, one, number, child))
    alike = sorted(found, key=lambda row: row[0])[:CANDIDATES]  # stable: equal ones stay in the order stored
    return [(one, number, child) for _, _, one, number, child in sorted(alike, key=lambda row: row[1])]


def target(one: dict, number: int) -> int:
    """The turn of a path's action; for END, the path's last turn."""
    found = groups(one)
    return found[number][0] if number < len(found) else len(one["turns"]) - 1


def begun(one: dict, number: int) -> int:
    """The last turn of a path that lies before what is to be repeated at an action: the turn of the action
    before it, or the turn before the one in which the customer was verified."""
    found = groups(one)
    return max((one["verified_at"] or 0) - 1, found[number - 1][0] if number else -1)


def advice(one: dict, after: int, kids: list[dict]) -> str:
    """What a model that answers on its own is told about a request that was handled before: the passed path's
    calls and replies after a turn, and the actions here that were graded wrong and never right."""
    lines = ["<handled_before>", NOTE, "This customer's same request was handled before in a conversation that was graded correct. "
             "From this point on, that earlier conversation went as follows. If the customer still asks for the same thing, take the same steps "
             "with the same arguments and tell the customer the same; do not take the steps the customer has not yet asked for or agreed to."]
    for turn in one["turns"][after + 1:]:
        lines.append(f"then the customer said: {turn['customer']}")
        lines += [f"the agent called: {call['name']} {json.dumps(call['arguments'])}" for call in turn["calls"]]
        if turn["reply"]:
            lines.append(f"the agent answered: {turn['reply']}")
    wrong = [child["action"] for child in kids if child["graded"] and not child["passed"] and child["action"] != END]
    if wrong:
        lines.append("At this same point, these calls were made in conversations graded wrong, and never in one graded correct. Do not make them:")
        lines += [f"- {name}" for name in wrong]
    return "\n".join(lines + ["</handled_before>"])


# --- storing and grading ---------------------------------------------------------------------------

def add(tree: dict, results: dict, label: str = "", graded: bool = True, offline: bool = False) -> tuple[dict, dict]:
    """The tree after a run's conversations were stored, and what was done."""
    tasks = {task["id"]: task for task in results["tasks"]}
    paths, did = list(tree["paths"]), Counter()
    known = {one["source"] for one in paths}
    for sim in sorted(results["simulations"], key=lambda s: (s["task_id"], s.get("trial", 0))):
        if not sim["messages"] or source(sim, label) in known:
            did["skipped"] += 1
            continue
        task = tasks[sim["task_id"]]
        grade = rg.passes(sim, task) if graded else None
        paths.append(path(sim, task if offline else None, label, grade))
        did["stored"] += 1
        did["passed"] += grade is True
    return {"paths": paths}, dict(did)


def grade(tree: dict, results: dict, label: str = "") -> tuple[dict, dict]:
    """The tree after the stored paths of a run's conversations were graded."""
    tasks = {task["id"]: task for task in results["tasks"]}
    grades = {source(sim, label): rg.passes(sim, tasks[sim["task_id"]]) for sim in results["simulations"] if sim["messages"]}
    paths = [{**one, "grade": grades.get(one["source"], one["grade"])} for one in tree["paths"]]
    return {"paths": paths}, {"graded": sum(one["source"] in grades for one in paths)}


def by_key(tree: dict) -> dict[tuple, list[dict]]:
    found = defaultdict(list)
    for one in tree["paths"]:
        found[key_of(one)].append(one)
    return found


def show(tree: dict) -> None:
    keyed = by_key(tree)
    grades = Counter(one["grade"] for one in tree["paths"])
    print(f"{len(tree['paths'])} paths (passed {grades[True]}, failed {grades[False]}, not graded {grades[None]}) under {len(keyed)} keys")
    nodes = kinds = 0
    shape = Counter()
    for paths in keyed.values():
        seen = {}
        for one in paths:
            made = Counter()
            for number in range(len(groups(one)) + 1):
                seen.setdefault(json.dumps(sorted(made.elements())), Counter(made))
                if number < len(groups(one)):
                    made = made + groups(one)[number][1]
        for live in seen.values():
            kids = children(paths, live)
            nodes += 1
            kinds += len(kids)
            passed = sum(child["passed"] > 0 for child in kids)
            wrong = sum(child["graded"] > 0 and not child["passed"] for child in kids)
            shape["no child with a pass" if not passed else "one child with a pass" if passed == 1 else "several children with a pass"] += 1
            shape["a child graded only wrong, next to one with a pass"] += bool(passed and wrong)
    print(f"{nodes} nodes, {kinds} children; nodes by what they hold: {dict(shape)}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    put = sub.add_parser("add", help="store a run's conversations")
    put.add_argument("--tree", help="the tree so far (default: empty)")
    put.add_argument("--label", default="", help="put before the names of the paths (they must differ between runs)")
    put.add_argument("--ungraded", action="store_true", help="store without grades")
    put.add_argument("--offline", action="store_true", help="read snapshots from the tasks' initial states")
    put.add_argument("results")
    put.add_argument("out")
    mark = sub.add_parser("grade", help="grade the stored paths of a run's conversations")
    mark.add_argument("--label", default="")
    mark.add_argument("tree")
    mark.add_argument("results")
    mark.add_argument("out")
    look = sub.add_parser("show", help="the tree's size")
    look.add_argument("tree")
    args = ap.parse_args()
    logger.disable("tau2")
    tree = json.loads(Path(args.tree).read_text()) if args.tree else {"paths": []}
    if args.command == "show":
        show(tree)
        return
    results = json.loads(Path(args.results).read_text())
    tree, did = add(tree, results, args.label, not args.ungraded, args.offline) if args.command == "add" else grade(tree, results, args.label)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(tree, indent=1) + "\n")
    print(f"{did}; {len(tree['paths'])} paths -> {args.out}")


if __name__ == "__main__":
    main()
