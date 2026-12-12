"""The corrected grading of saved runs: pass counts, pass^1, pass^k and the hold rate. No model call.

usage:
  uv run python -m experiments.tau_knowledge.score RESULTS.json [RESULTS.json ...] [--tasks "task_001 task_002"] [--passes FILE]

A conversation is graded by record_graph.passes with the task stored in its own results file (the tasks of
tasks.json grade differently). A conversation without messages counts as failed.
  pass^1     the share of conversations that pass, averaged over tasks
  pass^k     C(passes, k) / C(trials, k) averaged over tasks, at the smallest number of trials a task has in the file
  hold rate  over the ordered pairs of trials of one task whose first passed, the share whose second passed too
--tasks grades only these tasks. --passes writes the [task id, trial] pairs that pass, the form
`plan_cache build --passes` reads (one results file).
"""
import argparse
import json
from itertools import permutations
from math import comb
from pathlib import Path

from loguru import logger

from experiments.tau_knowledge import record_graph as rg


def graded(results: dict, only: set[str]) -> dict[str, dict[int, bool]]:
    """task -> trial -> whether the conversation passes. only: the tasks to grade (empty: all)."""
    tasks = {task["id"]: task for task in results["tasks"]}
    found: dict[str, dict[int, bool]] = {}
    for sim in results["simulations"]:
        if not only or sim["task_id"] in only:
            found.setdefault(sim["task_id"], {})[sim.get("trial", 0)] = bool(sim["messages"]) and rg.passes(sim, tasks[sim["task_id"]])
    return found


def summary(runs: list[list[bool]]) -> str:
    """The scores of a run. runs: per task, whether each trial passed."""
    k = min(map(len, runs))
    pairs = [second for run in runs for first, second in permutations(run, 2) if first]
    out = [f"passed {sum(map(sum, runs))} / {sum(map(len, runs))}", f"pass^1 {sum(sum(run) / len(run) for run in runs) / len(runs):.3f}"]
    if k > 1:
        out.append(f"pass^{k} {sum(comb(sum(run), k) / comb(len(run), k) for run in runs) / len(runs):.3f}")
    if pairs:
        out.append(f"hold rate {sum(pairs) / len(pairs):.3f}")
    return ", ".join(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results", nargs="+", help="path/to/results.json")
    ap.add_argument("--tasks", default="", help="task ids separated by spaces: grade only these")
    ap.add_argument("--passes", help="write the [task id, trial] pairs that pass to this file")
    args = ap.parse_args()
    if args.passes and len(args.results) != 1:
        ap.error("--passes takes one results file")
    logger.disable("tau2")
    for path in args.results:
        found = graded(json.loads(Path(path).read_text()), set(args.tasks.split()))
        print(f"{path}: {summary([list(trials.values()) for trials in found.values()])}")
        if args.passes:
            passed = [[task, trial] for task, trials in found.items() for trial, ok in trials.items() if ok]
            Path(args.passes).write_text(json.dumps(passed) + "\n")


if __name__ == "__main__":
    main()
