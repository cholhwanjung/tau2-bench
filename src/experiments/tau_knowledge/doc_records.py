"""Records for the procedure-side documents of the knowledge base: for which tools a document has to be read.

Retrieval caching gives a conversation the procedure documents of the steps it takes from a cache keyed by step,
in place of a search. A step is a tool of the environment. For every procedure-side document this module writes
a record: the tools the document is the instruction for (`home_of`), the tools whose use it governs without
being their instruction (`applies_to`: criteria, limits, fees, codes), the case of a request it covers when
sibling documents cover the others (`variant`), and the condition under which it is needed (`when`). The tools a
document names and that are in neither list are the ones it only uses. `entries` turns the records into the
cache: tool -> documents.

The procedure side is found without a label: the families of the ontology that have no product and hold at least
one document with a procedure or a tool.

usage:
  uv run python -m experiments.tau_knowledge.doc_records write [--model sonnet55] [--workers 8] [--ids ID ...] [--out FILE]

`write` is billed: one call per document (answers are cached on disk, so a second run costs nothing). Only the
knowledge documents, the ontology and the tool list of the environment are read; no task file. An answer is
checked by rule (problems); a document whose answer fails is asked once more with the failures named, and the
exit status is 1 if a document still fails. The records go to doc_records.json in the ontology directory:
{"meta": ..., "records": {document id: record}, "failed": {document id: problems}}.
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

from experiments.tau_knowledge.make_facts import DEFAULT_MODEL, call_llm, load_docs
from experiments.tau_knowledge.ontology import ONTOLOGY_DIR, names
from experiments.tau_knowledge.ontology_retrieval import load
from tau2.domains.banking_knowledge.utils import KNOWLEDGE_DOCUMENTS_DIR

RECORDS_FILE = "doc_records.json"
ROLES = ("step", "lookup", "criteria", "notice")
FIELDS = ("role", "home_of", "applies_to", "variant", "when", "evidence")
QUOTED = ("applies_to", "variant", "when")  # the values that need a sentence of the document behind them
ATTEMPTS = 2  # the first answer and one correction
SYSTEM = """You annotate one internal document of a bank's knowledge base.

A customer-service agent works with tools (functions). Your annotations build a cache that hands the agent, for each tool it is about to use, the documents it has to read first and no others. A document handed out when it is not needed is a cost; a needed document that is missing is an error.

<tools> lists every tool: name | who calls it | what it does.

Answer with one JSON object and nothing else:
{"role": ..., "home_of": [...], "applies_to": [...], "variant": ..., "when": ..., "evidence": {"applies_to": ..., "variant": ..., "when": ...}}

role, one of:
- "step": the document is the instruction for an action that changes the customer's records: it tells when and how to call the tool that does it.
- "lookup": the document is the instruction for reading the customer's records with a tool that only returns information.
- "criteria": the document holds rules an agent must apply while it uses a tool whose instruction is elsewhere: eligibility, limits, fees, codes, values to pass, checks that must come first.
- "notice": anything else, such as an announcement or general questions and answers.

home_of: the tools this document is the instruction for. Only tools the document names. A document that calls a tool as one step of its own procedure, or mentions it as a related action, is not that tool's home. Empty for criteria and notice documents.

applies_to: tools this document is not the instruction for but whose use it governs: an agent about to call the tool has to read this document to do it correctly. The tool may or may not be named in the document. List a tool only if the document says or plainly implies it; a shared topic is not enough. Empty for most step and lookup documents.

variant: when other documents are the instruction for the same tool in other cases (they are listed under <siblings>), the case this document covers, in at most 12 words, for example "personal checking account". Otherwise null.

when: "always" if an agent using the tools in home_of or applies_to always needs this document. Otherwise the condition under which it does, in at most 25 words, in terms of what the customer asks for or what the customer's records show.

evidence: for applies_to, variant and when, one sentence or phrase copied exactly from the document that supports the value. Use "" where the value is empty, null or "always".

<tools>
{tools}
</tools>"""


def procedure_side(onto: dict) -> list[str]:
    """The documents of the families that have no product and hold a document with a procedure or a tool."""
    found = []
    for family in onto["families"].values():
        records = [onto["documents"][d] for d in family["documents"]]
        if not family["products"] and any(r["procedures"] or r["tools"] for r in records):
            found += family["documents"]
    return sorted(found)


def catalog() -> dict[str, str]:
    """Every tool of the environment an agent or a customer can end up calling: name -> who calls it and what it does."""
    from tau2.domains.banking_knowledge.tools import KnowledgeTools, KnowledgeUserTools
    from tau2.environment.toolkit import TOOL_TYPE_ATTR

    found = {}
    for kit, caller in ((KnowledgeTools, "agent"), (KnowledgeUserTools, "customer")):
        for name, function in inspect.getmembers(kit, predicate=inspect.isfunction):
            if hasattr(function, TOOL_TYPE_ATTR) and "discoverable" not in name and not name.startswith("example_"):
                found[name] = f"{caller} | {(inspect.getdoc(function) or '').strip().splitlines()[0]}"
    return found


def named_in(text: str, tools: dict[str, str]) -> set[str]:
    return {tool for tool in tools if names(tool, text)}


def user_message(doc: dict, siblings: dict[str, list[str]]) -> str:
    """The document, and for each tool it names the titles of the other documents that name the tool."""
    lines = [f"{tool}: " + "; ".join(titles) for tool, titles in sorted(siblings.items()) if titles]
    block = "\n".join(lines) or "(no other document names a tool of this document)"
    return f'<document id="{doc["id"]}" title="{doc["title"]}">\n{doc["content"]}\n</document>\n\n<siblings>\n{block}\n</siblings>'


def parse(text: str) -> dict:
    """The last JSON object in a model answer (a model that corrects itself answers twice); empty when there is none."""
    decoder, found, at = json.JSONDecoder(), {}, text.find("{")
    while at != -1:
        try:
            value, end = decoder.raw_decode(text, at)
        except ValueError:
            at = text.find("{", at + 1)
            continue
        found = value if isinstance(value, dict) else found
        at = text.find("{", end)
    return found


squeeze = lambda text: " ".join(str(text).split())


def problems(record: dict, doc: dict, tools: dict[str, str]) -> list[str]:
    """What keeps the record of one document from being used."""
    missing = [f for f in FIELDS if f not in record]
    if missing:
        return [f"missing: {', '.join(missing)}"]
    found, named = [], named_in(doc["content"], tools)
    home, applies, evidence = record["home_of"], record["applies_to"], record["evidence"]
    if record["role"] not in ROLES:
        found.append(f"role is not one of {', '.join(ROLES)}")
    if not isinstance(home, list) or not isinstance(applies, list) or not isinstance(evidence, dict):
        return found + ["home_of and applies_to must be lists and evidence an object"]
    found += [f"{tool}: not a tool of <tools>" for tool in [*home, *applies] if tool not in tools]
    found += [f"{tool}: in home_of but the document does not name it" for tool in home if tool in tools and tool not in named]
    found += [f"{tool}: in both home_of and applies_to" for tool in home if tool in applies]
    if record["role"] in ("step", "lookup") and not home:
        found.append("a step or lookup document needs a tool in home_of")
    if record["role"] in ("criteria", "notice") and home:
        found.append("a criteria or notice document has no home_of: the tools it governs go to applies_to")
    if record["variant"] is not None and not (isinstance(record["variant"], str) and record["variant"].strip()):
        found.append("variant is null or a short phrase")
    if not (isinstance(record["when"], str) and record["when"].strip()):
        found.append('when is "always" or a condition')
    text = squeeze(f'{doc["title"]}\n{doc["content"]}')  # the writer is shown the title with the document
    for field in QUOTED:
        value, quote = record[field], squeeze(evidence.get(field) or "")
        if not value or value == "always":
            continue
        if not quote:
            found.append(f"evidence.{field} is empty")
        elif quote not in text:
            found.append(f"evidence.{field} is not copied exactly from the document")
    return found


def ask(doc: dict, siblings: dict[str, list[str]], tools: dict[str, str], system: str, model: str) -> tuple[dict, list[str], float]:
    """The record of one document, what is still wrong with it after the last attempt, and the cost of the calls."""
    user, cost = user_message(doc, siblings), 0.0
    for _ in range(ATTEMPTS):
        key = hashlib.sha256("\x00".join(("doc_records", model, system, user)).encode()).hexdigest()
        answer = call_llm(model, system, user, key)
        cost += answer.get("cost") or 0.0
        record = parse(answer["content"])
        wrong = problems(record, doc, tools)
        if not wrong:
            break
        user += "\n\nYour previous answer broke the rules. Answer again and fix these:\n" + "\n".join(wrong)
    return {f: record[f] for f in FIELDS if f in record}, wrong, cost


def write(onto: dict, docs: list[dict], tools: dict[str, str], model: str, workers: int, out: Path, ids: list[str] | None = None) -> int:
    by_id = {d["id"]: d for d in docs}
    side = procedure_side(onto)
    wanted = [i for i in side if not ids or i in ids]
    naming = defaultdict(list)  # tool -> the procedure-side documents that name it
    for doc_id in side:
        for tool in named_in(by_id[doc_id]["content"], tools):
            naming[tool].append(doc_id)
    siblings = {i: {tool: [by_id[o]["title"] for o in naming[tool] if o != i] for tool in named_in(by_id[i]["content"], tools)} for i in wanted}
    system = SYSTEM.replace("{tools}", "\n".join(f"{name} | {line}" for name, line in sorted(tools.items())))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        answers = list(pool.map(lambda i: ask(by_id[i], siblings[i], tools, system, model), wanted))
    records, failed, cost = {}, {}, 0.0
    for doc_id, (record, wrong, doc_cost) in zip(wanted, answers):
        cost += doc_cost
        if wrong:
            failed[doc_id] = wrong
        else:
            records[doc_id] = record
    meta = {
        "built_from": "the knowledge documents, the ontology and the tool list of the environment; no task file is read",
        "model": model, "documents": len(wanted), "records": len(records), "cost_usd": round(cost, 4),
        "prompt_sha256": hashlib.sha256(system.encode()).hexdigest(), "created_at": datetime.now().isoformat(),
    }
    out.write_text(json.dumps({"meta": meta, "records": records, "failed": failed}, indent=1, ensure_ascii=False) + "\n")
    print(f"{len(records)} records of {len(wanted)} documents -> {out}; cost ${cost:.4f}; failed {len(failed)}")
    for doc_id, wrong in failed.items():
        print(f"  {doc_id}: {wrong[:4]}")
    return 1 if failed else 0


def entries(records: dict[str, dict]) -> dict[str, list[dict]]:
    """The cache: tool -> its documents, each with the relation ("home" or "applies"), the variant and the condition."""
    found = defaultdict(list)
    for doc_id, record in sorted(records.items()):
        for relation, tools in (("home", record["home_of"]), ("applies", record["applies_to"])):
            for tool in tools:
                found[tool].append({"document": doc_id, "relation": relation, "variant": record["variant"], "when": record["when"]})
    return dict(found)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    wr = sub.add_parser("write")
    wr.add_argument("--model", default=DEFAULT_MODEL, help="a preset name or model id from models.py")
    wr.add_argument("--workers", type=int, default=8)
    wr.add_argument("--ids", nargs="*", help="only these documents")
    wr.add_argument("--out", type=Path, default=ONTOLOGY_DIR / RECORDS_FILE)
    args = ap.parse_args()
    raise SystemExit(write(load(ONTOLOGY_DIR), load_docs(KNOWLEDGE_DOCUMENTS_DIR), catalog(), args.model, args.workers, args.out, args.ids))


if __name__ == "__main__":
    main()
