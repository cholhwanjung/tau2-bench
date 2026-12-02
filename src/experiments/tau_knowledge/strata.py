"""How far a plan cache built from the train tasks could reach each test task: the reporting strata.

usage:
  uv run python -m experiments.tau_knowledge.strata            # print the table
  uv run python -m experiments.tau_knowledge.strata --write    # rewrite strata.json

This reads the gold actions of every task, test tasks included. Nothing here may
feed what is built or tuned; the strata only split reported results.

A step is one gold action: (kind, tool). For the four wrapper tools the tool is
the discoverable tool they name and the kind is unlock, call or give; any other
action is a base tool. A sequence is the steps in order with consecutive repeats
collapsed.

  A  same sequence as a train task (`repeats_differ`: only the repeat counts differ)
  B  new sequence, every discoverable tool appears in train gold
  C  some discoverable tools do not appear in train gold
  D  no discoverable tool, and the sequence is not in train
  E  none of the discoverable tools appears in train gold

`contrast` lists, for a test task, the train tasks that use exactly the same set
of tools in another order or with other repeat counts: copying that train plan
would be wrong here. An upper bound, since a real cache holds only the runs that
passed.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from tau2.domains.banking_knowledge.utils import KNOWLEDGE_TASK_SET_PATH

SPLIT_PATH = Path(__file__).with_name("split.json")
STRATA_PATH = Path(__file__).with_name("strata.json")
WRAPPERS = {
    "unlock_discoverable_agent_tool",
    "call_discoverable_agent_tool",
    "give_discoverable_user_tool",
    "call_discoverable_user_tool",
}
LABELS = {
    "A": "same sequence as a train task",
    "B": "new sequence, every discoverable tool seen in train",
    "C": "some discoverable tools unseen",
    "D": "base tools only, new sequence",
    "E": "no discoverable tool seen",
}


def steps(task: dict) -> list[tuple[str, str, bool]]:
    """(kind, tool, discoverable) for each gold action."""
    out = []
    for action in task["evaluation_criteria"]["actions"] or []:
        arguments = action.get("arguments") or {}
        if action["name"] in WRAPPERS:
            tool = arguments.get("discoverable_tool_name") or arguments.get("agent_tool_name")
            out.append((action["name"].split("_")[0], tool, True))
        else:
            out.append(("base", action["name"], False))
    return out


def collapsed(seq: list[tuple[str, str, bool]]) -> tuple:
    out: list[tuple[str, str]] = []
    for kind, tool, _ in seq:
        if not out or out[-1] != (kind, tool):
            out.append((kind, tool))
    return tuple(out)


def raw(seq: list[tuple[str, str, bool]]) -> tuple:
    return tuple((kind, tool) for kind, tool, _ in seq)


def compute(gold: dict[str, list], split: dict) -> dict[str, dict]:
    """Stratum, repeats_differ and contrast for every test task (gold: task id -> steps)."""
    train = {t: gold[t] for t in split["train"]}
    train_tools = {tool for seq in train.values() for _, tool, discoverable in seq if discoverable}
    train_sequences = {collapsed(seq) for seq in train.values()}
    train_raw = {raw(seq) for seq in train.values()}
    same_tools = defaultdict(list)
    for task_id in [*split["train"], *split["test"]]:
        same_tools[frozenset(tool for _, tool, _ in gold[task_id])].append(task_id)
    out = {}
    for task_id in split["test"]:
        seq = gold[task_id]
        tools = {tool for _, tool, discoverable in seq if discoverable}
        if collapsed(seq) in train_sequences:
            stratum = "A"
        elif not tools:
            stratum = "D"
        elif tools <= train_tools:
            stratum = "B"
        elif tools & train_tools:
            stratum = "C"
        else:
            stratum = "E"
        group = same_tools[frozenset(tool for _, tool, _ in seq)]
        out[task_id] = {
            "stratum": stratum,
            "repeats_differ": stratum == "A" and raw(seq) not in train_raw,
            "contrast": sorted(t for t in group if t in train and raw(train[t]) != raw(seq)),
        }
    return out


def load_gold() -> dict[str, list]:
    return {p.stem: steps(json.loads(p.read_text())) for p in sorted(Path(KNOWLEDGE_TASK_SET_PATH).glob("task_*.json"))}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--write", action="store_true", help="rewrite strata.json")
    args = ap.parse_args()
    tasks = compute(load_gold(), json.loads(SPLIT_PATH.read_text()))
    counts = Counter(t["stratum"] for t in tasks.values())
    for stratum, label in LABELS.items():
        print(f"{stratum}  {counts[stratum]:3d}  {label}")
    print(f"A with different repeat counts: {sum(t['repeats_differ'] for t in tasks.values())}, "
          f"contrast tasks: {sum(bool(t['contrast']) for t in tasks.values())}")
    if args.write:
        payload = {
            "description": "Reporting strata of the test tasks, computed from gold actions by strata.py. "
            "For splitting reported results only: nothing that is built or tuned may read this file.",
            "labels": LABELS,
            "tasks": tasks,
        }
        STRATA_PATH.write_text(json.dumps(payload, indent=2) + "\n")
        print("->", STRATA_PATH)


if __name__ == "__main__":
    main()
