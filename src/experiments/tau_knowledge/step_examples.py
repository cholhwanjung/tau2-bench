"""What the train tasks of a step used and needed: its look-ups, its documents and its checked links.

doc_delivery.py gives the agent the procedure documents of the steps a conversation takes. The document records
(doc_records.py) say, from the documents alone, which of them go with a step. This module adds per tool what the
train tasks whose gold actions use the tool show:

  lookups    the look-ups every one of them also makes
  documents  every procedure-side document one of them needs
  always     the tool's links checked against them: an "always" link none of them needs is dropped, a link under
             a condition that all of them need is followed without its condition

A tool that no train task uses has no entry: its links stay as the records give them.

usage: uv run python -m experiments.tau_knowledge.step_examples [--out FILE] [--records FILE] [--items]

With --items it writes item_examples.json instead: per train task its request steps and the (class, aspect) of
the product documents it needs (the material of the product side's aspect template, delivery_agent.py). Otherwise it writes {"meta": ..., "examples": {tool: {"always": [document], "lookups": [tool], "documents": [document]}}}.
Only the task files of the train split (split.json) are opened: their gold actions and their required documents.
`examples` takes the tasks to use, so that a train task can be scored with itself left out. No model call.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from experiments.tau_knowledge import doc_records, strata
from experiments.tau_knowledge.doc_delivery import cache, is_lookup
from experiments.tau_knowledge.ontology import ONTOLOGY_DIR
from tau2.domains.banking_knowledge.utils import KNOWLEDGE_TASK_SET_PATH

EXAMPLES_FILE, ITEMS_FILE = "step_examples.json", "item_examples.json"


def labels(tasks: list[str], records: dict[str, dict]) -> tuple[dict[str, set[str]], dict[str, set[str]]]:
    """task -> its gold tools (the identity check is not a step), task -> the procedure-side documents it needs."""
    tools_of, need = {}, {}
    for task in tasks:
        data = json.loads((Path(KNOWLEDGE_TASK_SET_PATH) / f"{task}.json").read_text())
        tools_of[task] = {tool for _, tool, _ in strata.steps(data)} - {"log_verification"}
        need[task] = set(data.get("required_documents") or []) & set(records)
    return tools_of, need


def examples(entries: dict[str, dict], tools_of: dict[str, set[str]], need: dict[str, set[str]], tasks: list[str]) -> dict[str, dict]:
    """tool -> what the given tasks that use it show (see the module text). entries: doc_delivery.cache(records)."""
    found = {}
    for tool, entry in entries.items():
        users = [task for task in tasks if tool in tools_of[task]]
        if users:
            needs = [need[task] for task in users]
            found[tool] = {
                "always": [doc for doc in entry["always"] if any(doc in n for n in needs)] + [doc for doc in entry["when"] if all(doc in n for n in needs)],
                "lookups": sorted(other for other in entries if is_lookup(other) and other != tool and all(other in tools_of[task] for task in users)),
                "documents": sorted(set().union(*needs)),
            }
    return found


def item_examples(tasks: list[str], documents: dict[str, dict]) -> dict[str, dict]:
    """task -> its request steps (gold tools other than look-ups and the identity check) and the (class, aspect) of
    the product documents it needs. documents: the "documents" of item_records.json."""
    found = {}
    for task in tasks:
        data = json.loads((Path(KNOWLEDGE_TASK_SET_PATH) / f"{task}.json").read_text())
        steps = {tool for _, tool, _ in strata.steps(data) if tool and not tool.startswith("get_") and tool != "log_verification"}
        need = set(data.get("required_documents") or []) & set(documents)
        found[task] = {"steps": sorted(steps), "keys": sorted({(documents[doc]["class"], documents[doc]["aspect"]) for doc in need})}
    return found


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=ONTOLOGY_DIR / EXAMPLES_FILE)
    ap.add_argument("--records", type=Path, default=ONTOLOGY_DIR / doc_records.RECORDS_FILE)
    ap.add_argument("--items", action="store_true", help=f"write {ITEMS_FILE} instead: per train task its request steps and the aspects of its product documents")
    args = ap.parse_args()
    train = json.loads(strata.SPLIT_PATH.read_text())["train"]
    if args.items:
        from experiments.tau_knowledge.item_records import RECORDS_FILE as ITEM_RECORDS

        found = item_examples(train, json.loads((ONTOLOGY_DIR / ITEM_RECORDS).read_text())["documents"])
        (ONTOLOGY_DIR / ITEMS_FILE).write_text(json.dumps({"meta": {"tasks": len(train)}, "tasks": found}, indent=1) + "\n")
        print(f"{len(found)} train tasks -> {ONTOLOGY_DIR / ITEMS_FILE}")
        return
    records = json.loads(args.records.read_text())["records"]
    found = examples(cache(records), *labels(train, records), train)
    args.out.write_text(json.dumps({"meta": {"tasks": len(train)}, "examples": found}, indent=1) + "\n")
    print(f"{len(found)} tools used by the {len(train)} train tasks -> {args.out}")


if __name__ == "__main__":
    main()
