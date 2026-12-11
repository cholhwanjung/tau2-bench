"""When-to-open lines for the knowledge documents: one line per document that says in which situation to read it.

The line is to a document what the description of a skill is to the skill: the trigger, not a summary. The lines
were written for a search-result format that listed documents by title, ontology line and this line in place of
their text (not kept: the agent read less). The step classifier of doc_delivery.py shows them for its question
entries.

usage:
  uv run python -m experiments.tau_knowledge.when_lines write [--model sonnet55] [--workers 8] [--families ID ...] [--out FILE]

`write` is billed: one call per family of the ontology (answers are cached on disk, so a second run costs
nothing). The writer is given the documents of one family and the family's scope from the ontology (label,
category, products), so that it can tell sibling documents apart. Only the knowledge documents and the ontology
are read. An answer is checked by rule (problems); a family whose answer fails is asked again with the
failures named, twice at most, and the exit status is 1 if a family still fails. The lines go to when.json in the ontology
directory: {"meta": ..., "lines": {document id: line}}.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

from experiments.tau_knowledge.make_facts import DEFAULT_MODEL, NUM_RE, call_llm, load_docs
from experiments.tau_knowledge.ontology import ONTOLOGY_DIR, find_tools
from experiments.tau_knowledge.ontology_retrieval import label, load
from tau2.domains.banking_knowledge.utils import KNOWLEDGE_DOCUMENTS_DIR

WHEN_FILE = "when.json"  # in the ontology directory: {"lines": {document id: when to open it}}
MAX_CHARS = 200
ATTEMPTS = 3  # the first answer and up to two corrections
SYSTEM = """You write the "when to open" lines for the documents of a bank's knowledge base.

A customer-service agent searches the knowledge base while it talks to a customer. A search result lists documents: for each one the title, the product or topic it belongs to, and your line. The agent cannot see a document until it opens it, and it opens a document only if the line tells it that this is the document for the situation at hand.

For each document write one line that completes the sentence "Open when ...".
- Say the situation: what the customer asks, reports or wants, or what the agent is about to do or decide, that makes this the document to read. Use the words a customer or an agent would use in that situation, not only the headings of the document.
- You are given every document of one family. Make the line tell the document apart from the others: which question does only this one answer?
- Do not put the content of the document in the line: no amounts, rates, limits, dates, conditions, steps or outcomes. The line says when to read the document, never what it says.
- Do not name a tool or a function.
- The family and its product are shown to the agent next to your line, so do not spend words on them.
- At most 30 words, one line. Do not begin with "Open when".

Answer with one JSON object and nothing else: {"<document id>": "<line>", ...}, one entry for every document you were given."""


def user_message(onto: dict, family_id: str, docs: list[dict]) -> str:
    family = onto["families"][family_id]
    scope = [f"category: {family['category'].replace('_', ' ')}"]
    if family["products"]:
        scope.append("product: " + "; ".join(onto["products"][p]["name"] for p in family["products"]))
    blocks = [f'<document id="{d["id"]}" title="{d["title"]}">\n{d["content"]}\n</document>' for d in docs]
    return f"Family: {label(family_id, onto)} ({'; '.join(scope)})\n\n" + "\n\n".join(blocks)


def parse(text: str) -> dict[str, str]:
    """The JSON object in a model answer; empty when there is none."""
    try:
        found = json.loads(text[text.index("{"): text.rindex("}") + 1])
    except ValueError:
        return {}
    return {str(k): str(v) for k, v in found.items()} if isinstance(found, dict) else {}


def problems(onto: dict, titles: dict[str, str], ids: list[str], lines: dict[str, str]) -> list[str]:
    """What keeps the lines of one family from being used: the first failure of each document."""
    found = [f"{doc_id}: not a document of this family" for doc_id in lines if doc_id not in ids]
    for doc_id in ids:
        line = lines.get(doc_id, "").strip()
        if not line:
            found.append(f"{doc_id}: no line")
        elif "\n" in line:
            found.append(f"{doc_id}: more than one line")
        elif len(line) > MAX_CHARS:
            found.append(f"{doc_id}: longer than {MAX_CHARS} characters")
        elif line.lower().startswith("open when"):
            found.append(f"{doc_id}: starts with 'Open when'")
        elif find_tools(line) or any(tool in line for tool in onto["tools"]):
            found.append(f"{doc_id}: names a tool")
        elif set(NUM_RE.findall(line)) - set(NUM_RE.findall(titles[doc_id])):
            found.append(f"{doc_id}: has a number that is not in the title")
    return found


def ask(onto: dict, titles: dict[str, str], family_id: str, docs: list[dict], model: str) -> tuple[dict[str, str], list[str], float]:
    """The lines of one family, what is still wrong with them after the last attempt, and the cost of the calls."""
    ids = [d["id"] for d in docs]
    user, cost = user_message(onto, family_id, docs), 0.0
    for _ in range(ATTEMPTS):
        key = hashlib.sha256("\x00".join(("when", model, SYSTEM, user)).encode()).hexdigest()
        answer = call_llm(model, SYSTEM, user, key)
        cost += answer.get("cost") or 0.0
        lines = {doc_id: line.strip() for doc_id, line in parse(answer["content"]).items()}
        wrong = problems(onto, titles, ids, lines)
        if not wrong:
            break
        user += "\n\nYour previous answer broke the rules. Answer again for every document and fix these:\n" + "\n".join(wrong)
    return lines, wrong, cost


def write(onto: dict, docs: list[dict], model: str, workers: int, out: Path, families: list[str] | None = None) -> int:
    by_id = {d["id"]: d for d in docs}
    titles = {d["id"]: d["title"] for d in docs}
    wanted = families or list(onto["families"])
    with ThreadPoolExecutor(max_workers=workers) as pool:
        answers = list(pool.map(lambda f: ask(onto, titles, f, [by_id[i] for i in onto["families"][f]["documents"]], model), wanted))
    lines, failed, cost = {}, {}, 0.0
    for family_id, (family_lines, wrong, family_cost) in zip(wanted, answers):
        cost += family_cost
        if wrong:
            failed[family_id] = wrong
        else:
            lines.update(family_lines)
    meta = {
        "built_from": "the knowledge documents and the ontology only; no task file is read",
        "model": model, "families": len(wanted), "documents": len(lines), "failed_families": failed, "cost_usd": round(cost, 4),
        "prompt_sha256": hashlib.sha256(SYSTEM.encode()).hexdigest(), "created_at": datetime.now().isoformat(),
    }
    out.write_text(json.dumps({"meta": meta, "lines": lines}, indent=1, ensure_ascii=False) + "\n")
    print(f"{len(lines)} lines of {len(wanted)} families -> {out}; cost ${cost:.4f}; failed families {len(failed)}")
    for family_id, wrong in failed.items():
        print(f"  {family_id}: {wrong[:5]}")
    return 1 if failed else 0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    wr = sub.add_parser("write")
    wr.add_argument("--model", default=DEFAULT_MODEL, help="a preset name or model id from models.py")
    wr.add_argument("--workers", type=int, default=8)
    wr.add_argument("--families", nargs="*", help="only these families of the ontology")
    wr.add_argument("--out", type=Path, default=ONTOLOGY_DIR / WHEN_FILE)
    args = ap.parse_args()
    raise SystemExit(write(load(ONTOLOGY_DIR), load_docs(KNOWLEDGE_DOCUMENTS_DIR), args.model, args.workers, args.out, args.families))


if __name__ == "__main__":
    main()
