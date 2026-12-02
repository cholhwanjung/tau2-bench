"""Ontology of the banking_knowledge knowledge base, built from its documents only.

usage:
  uv run python -m experiments.tau_knowledge.ontology backbone   # counts from the rules, no LLM
  uv run python -m experiments.tau_knowledge.ontology extract    # billed: records of the candidate procedure documents
  uv run python -m experiments.tau_knowledge.ontology build      # ontology.json + checks.json, no LLM

No task file is read here. Rules over document ids, titles and tool names give
the backbone: families, products, tools and the candidate procedure documents.
A language model fills the slots of Procedure and Tool records for the candidate
documents (make_facts.py with schema.md) and nothing else. The checks named in
competency_questions.json, which was frozen before the build, run over the
result; `build` exits 1 when an exhaustive check fails.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

from experiments.tau_knowledge import make_facts
from experiments.tau_knowledge.make_facts import TOOL_RE, load_docs
from tau2.domains.banking_knowledge.utils import KNOWLEDGE_DATA_DIR, KNOWLEDGE_DOCUMENTS_DIR

ONTOLOGY_DIR = KNOWLEDGE_DATA_DIR / "ontology"
RECORDS_DIR = ONTOLOGY_DIR / "procedure_facts"  # the extracted records, one file per candidate document
ONTOLOGY_PATH = ONTOLOGY_DIR / "ontology.json"
CHECKS_PATH = ONTOLOGY_DIR / "checks.json"
CQ_PATH = Path(__file__).with_name("competency_questions.json")

# The knowledge base's own top-level grouping, read off the document ids (doc_<category>_<topic>_<nnn>).
CATEGORIES = (
    "bank_accounts",
    "business_checking_accounts",
    "business_credit_cards",
    "business_savings_accounts",
    "buy_now_pay_later",
    "checking_accounts",
    "credit_cards",
    "customer_support",
    "everyone_pay",
    "personal_subscriptions",
    "savings_accounts",
)
INTERNAL_RE = re.compile(r"^Internal:|\(Internal\)")  # the two ways a title is marked as staff-only
# A tool name without the 4-digit suffix is recognised by the typed argument list that follows it: name(arg: type, ...).
TYPED_CALL_RE = re.compile(r"\b([a-z][a-z0-9]*(?:_[a-z0-9]+)+)\(\s*[a-z_][a-z0-9_]*\s*:")
GLANCE_RE = re.compile(r"^(.+?) at a glance$")
GENERIC_PREFIX_FAMILIES = 3  # a title prefix used in this many families is a document kind (FAQ, Internal), not a product


def family_of(doc_id: str) -> str:
    return re.sub(r"_\d+$", "", doc_id)


def category_of(family: str) -> str:
    (category,) = [c for c in CATEGORIES if family.startswith(f"doc_{c}_")]
    return category


def find_tools(text: str) -> set[str]:
    return set(TOOL_RE.findall(text)) | set(TYPED_CALL_RE.findall(text))


def mention(name: str, text: str) -> re.Match | None:
    """Where the text first contains the name as a whole token."""
    return re.search(rf"(?<![A-Za-z0-9_]){re.escape(name)}(?![A-Za-z0-9_])", text)


def names(name: str, text: str) -> bool:
    return mention(name, text) is not None


def find_products(docs: list[dict]) -> dict[str, set[str]]:
    """Product names per family: a title prefix ("X: ...") shared by two documents of the family, or "X at a glance"."""
    uses: Counter = Counter()
    families_of_prefix: dict[str, set[str]] = defaultdict(set)
    products: dict[str, set[str]] = defaultdict(set)
    for doc in docs:
        family = family_of(doc["id"])
        if ": " in doc["title"]:
            prefix = doc["title"].split(": ", 1)[0]
            uses[family, prefix] += 1
            families_of_prefix[prefix].add(family)
        glance = GLANCE_RE.match(doc["title"])
        if glance:
            products[family].add(glance.group(1))
    for (family, prefix), n in uses.items():
        if n >= 2 and len(families_of_prefix[prefix]) < GENERIC_PREFIX_FAMILIES:
            products[family].add(prefix)
    return products


def backbone(docs: list[dict]) -> dict:
    """Families, products, tools and documents with their links; `candidate` marks a candidate procedure document."""
    tool_names = sorted(set().union(*(find_tools(d["content"]) for d in docs)))
    onto: dict = {"families": {}, "products": {}, "procedures": {}, "tools": {}, "documents": {}}
    for doc in docs:
        family = family_of(doc["id"])
        onto["families"].setdefault(
            family, {"category": category_of(family), "documents": [], "products": [], "procedures": []}
        )["documents"].append(doc["id"])
        tools = [t for t in tool_names if names(t, doc["content"])]
        for tool in tools:
            onto["tools"].setdefault(tool, {"documents": [], "definitions": [], "procedures": []})["documents"].append(doc["id"])
        onto["documents"][doc["id"]] = {
            "title": doc["title"],
            "family": family,
            "candidate": bool(tools or INTERNAL_RE.search(doc["title"])),
            "products": [],
            "procedures": [],
            "tools": tools,
        }
    for family, product_names in sorted(find_products(docs).items()):
        for name in sorted(product_names):
            product_id = f"{family}/{name}"
            members = [i for i in onto["families"][family]["documents"] if name in onto["documents"][i]["title"]]
            onto["products"][product_id] = {"name": name, "family": family, "documents": members}
            onto["families"][family]["products"].append(product_id)
            for doc_id in members:
                onto["documents"][doc_id]["products"].append(product_id)
    return onto


def candidates(onto: dict) -> list[str]:
    return sorted(i for i, d in onto["documents"].items() if d["candidate"])

RECORD_SPLIT_RE = re.compile(r"(?m)^(?=### )")
HEADER_RE = re.compile(r"^### (\w+)(?::\s*(.*))?$")
SLOT_RE = re.compile(r"^- ([a-z_]+):\s*(.*)$")


def parse_records(facts: str) -> list[dict]:
    """The records of one facts document: type, name, the text of each `- slot:` and the whole record text."""
    records = []
    for block in RECORD_SPLIT_RE.split(facts.strip()):
        lines = block.strip().splitlines()
        header = HEADER_RE.match(lines[0]) if lines else None
        if not header:
            continue
        record = {"type": header.group(1), "name": (header.group(2) or "").strip().strip("`"), "slots": {}, "text": block.strip()}
        slot = None
        for line in lines[1:]:
            match = SLOT_RE.match(line)
            if match:
                slot = match.group(1)
                record["slots"][slot] = "\n".join(filter(None, [record["slots"].get(slot), match.group(2)]))
            elif slot:  # a nested bullet, a table row or a wrapped line belongs to the slot above it
                record["slots"][slot] += "\n" + line
        record["slots"] = {k: v.strip("\n") for k, v in record["slots"].items()}
        records.append(record)
    return records


def tools_in(onto: dict, text: str) -> list[str]:
    """The ontology's tools that the text names, in order of first mention."""
    found = [(match.start(), tool) for tool in onto["tools"] if (match := mention(tool, text))]
    return [tool for _, tool in sorted(found)]


def build(docs: list[dict], facts: dict[str, str]) -> dict:
    """Backbone plus the Procedure and Tool records of the candidate documents (facts: document id -> records text)."""
    onto = backbone(docs)
    onto["tool_records_outside_rules"] = []  # Tool records for names the rules do not find (tools every agent already has)
    for doc_id in candidates(onto):
        document = onto["documents"][doc_id]
        number = 0
        for record in parse_records(facts[doc_id]):
            slots = {k: v for k, v in record["slots"].items() if k != "name"}
            if record["type"] == "Procedure":
                number += 1
                procedure_id = f"{doc_id}#{number}"
                # order of use: where the steps name the tool first, then where the rest of the record does
                tools = tools_in(onto, slots.get("steps", "") + "\n" + record["text"])
                onto["procedures"][procedure_id] = {
                    "name": record["name"], "document": doc_id, "family": document["family"], "tools": tools, "slots": slots,
                }
                document["procedures"].append(procedure_id)
                onto["families"][document["family"]]["procedures"].append(procedure_id)
                for tool in tools:
                    onto["tools"][tool]["procedures"].append(procedure_id)
            elif record["type"] == "Tool" and record["name"] in onto["tools"]:
                onto["tools"][record["name"]]["definitions"].append({"document": doc_id, "slots": slots})
            elif record["type"] == "Tool":
                onto["tool_records_outside_rules"].append({"document": doc_id, "name": record["name"]})
    return onto


# ---- checks: one function per check id of competency_questions.json; each returns the ids that fail ----


def q2_tools(onto: dict, docs: dict[str, dict], facts: dict[str, str]) -> list[str]:
    failed = []
    for doc_id in candidates(onto):
        records = [r for r in parse_records(facts[doc_id]) if r["type"] in ("Procedure", "Tool")]
        named = set(tools_in(onto, "\n".join(r["text"] for r in records))) | {r["name"] for r in records if r["type"] == "Tool"}
        document_names_all = all(names(t, docs[doc_id]["content"]) for t in named)
        if not (set(onto["documents"][doc_id]["tools"]) <= named and document_names_all):
            failed.append(doc_id)
    return failed


def q6_family(onto: dict, docs: dict[str, dict], facts: dict[str, str]) -> list[str]:
    return [
        i for i, p in onto["procedures"].items()
        if p["family"] != family_of(p["document"]) or [f for f, node in onto["families"].items() if i in node["procedures"]] != [p["family"]]
    ]


def q7_documents(onto: dict, docs: dict[str, dict], facts: dict[str, str]) -> list[str]:
    return [
        name for name, tool in onto["tools"].items()
        if not tool["documents"] or sorted(tool["documents"]) != sorted(i for i, d in docs.items() if name in d["content"])
    ]


def q8_product(onto: dict, docs: dict[str, dict], facts: dict[str, str]) -> list[str]:
    return [
        i for i, p in onto["products"].items()
        if p["family"] not in onto["families"] or not p["documents"]
        or any(family_of(d) != p["family"] or p["name"] not in docs[d]["title"] for d in p["documents"])
    ]


def q9_members(onto: dict, docs: dict[str, dict], facts: dict[str, str]) -> list[str]:
    return [
        f for f, node in onto["families"].items()
        if sorted(node["products"]) != sorted(i for i, p in onto["products"].items() if p["family"] == f)
        or sorted(node["procedures"]) != sorted(i for i, p in onto["procedures"].items() if p["family"] == f)
    ]


def q10_links(onto: dict, docs: dict[str, dict], facts: dict[str, str]) -> list[str]:
    def listing(kind: str, doc_id: str) -> list[str]:
        nodes = onto[kind].items()
        return sorted(i for i, n in nodes if doc_id in (n["documents"] if "documents" in n else [n["document"]]))

    return [
        i for i, d in onto["documents"].items()
        if d["family"] not in onto["families"] or i not in onto["families"][d["family"]]["documents"]
        or any(sorted(d[kind]) != listing(kind, i) for kind in ("products", "procedures", "tools"))
    ]


def tokens(onto: dict, docs: dict[str, dict], facts: dict[str, str]) -> list[str]:
    return [i for i in candidates(onto) if not make_facts.validate_facts(docs[i]["content"], facts[i])["ok"]]


EXHAUSTIVE = {
    "Q2.tools": q2_tools, "Q6.family": q6_family, "Q7.documents": q7_documents,
    "Q8.product": q8_product, "Q9.members": q9_members, "Q10.links": q10_links,
}
UNITS = {"Q2.tools": candidates, "Q6.family": lambda o: o["procedures"], "Q7.documents": lambda o: o["tools"],
         "Q8.product": lambda o: o["products"], "Q9.members": lambda o: o["families"], "Q10.links": lambda o: o["documents"]}


def condition_words(docs: dict[str, dict], facts: dict[str, str], words: list[str]) -> dict[str, dict[str, list[int]]]:
    """Per candidate document, the negation and condition words that occur less often in its records: word -> [document, records].

    "not stated" is the schema's value for an empty slot, not a word of the document, so it is not counted.
    """
    report = {}
    for doc_id, records in sorted(facts.items()):
        records = records.replace("not stated", "")
        counts = {
            w: [len(re.findall(rf"(?i)\b{w}\b", docs[doc_id]["content"])), len(re.findall(rf"(?i)\b{w}\b", records))] for w in words
        }
        fewer = {w: c for w, c in counts.items() if c[1] < c[0]}
        if fewer:
            report[doc_id] = fewer
    return report


def run_checks(onto: dict, docs: dict[str, dict], facts: dict[str, str], questions: dict) -> dict:
    results = {}
    for check_id, check in EXHAUSTIVE.items():
        results[check_id] = {"units": len(UNITS[check_id](onto)), "failed": check(onto, docs, facts)}
    results["Q10.links"]["unlinked_share"] = sum(
        1 for d in onto["documents"].values() if not (d["products"] or d["procedures"] or d["tools"])
    ) / len(onto["documents"])
    results["tokens"] = {"units": len(facts), "failed": tokens(onto, docs, facts)}
    words = next(c["words"] for c in questions["record_checks"] if c["id"] == "condition_words")
    results["condition_words"] = {"units": len(facts), "reported": condition_words(docs, facts, words)}
    return results


def load_facts() -> dict[str, str]:
    return {d["id"]: d["content"] for d in load_docs(RECORDS_DIR)}


def extract(model: str, ids: list[str] | None, workers: int) -> int:
    """Billed: Procedure and Tool records for the candidate procedure documents (cached per document)."""
    docs = load_docs(KNOWLEDGE_DOCUMENTS_DIR)
    wanted = candidates(backbone(docs))
    if ids:
        unknown = sorted(set(ids) - set(wanted))
        if unknown:
            raise SystemExit(f"not candidate procedure documents: {unknown}")
        wanted = ids
    return make_facts.build(
        argparse.Namespace(
            src=KNOWLEDGE_DOCUMENTS_DIR, out=RECORDS_DIR, model=model, workers=workers,
            max_retries=2, limit=0, ids=wanted, required_only=False,
        )
    )


def build_files() -> int:
    """ontology.json and checks.json from the documents and the extracted records. Exit status 1 if a check fails."""
    docs = load_docs(KNOWLEDGE_DOCUMENTS_DIR)
    facts = load_facts()
    onto = build(docs, facts)
    manifest = json.loads(make_facts.manifest_path(RECORDS_DIR).read_text())
    onto["meta"] = {
        "built_from": "the knowledge documents only; no task file is read",
        "competency_questions_sha256": hashlib.sha256(CQ_PATH.read_bytes()).hexdigest(),
        "documents": len(docs),
        "extraction": {k: manifest[k] for k in ("model", "schema_sha256", "n_docs", "total_cost_usd", "created_at")},
    }
    results = run_checks(onto, {d["id"]: d for d in docs}, facts, json.loads(CQ_PATH.read_text()))
    ONTOLOGY_PATH.write_text(json.dumps(onto, indent=1, ensure_ascii=False) + "\n")
    CHECKS_PATH.write_text(json.dumps(results, indent=1, ensure_ascii=False) + "\n")
    for check_id, result in results.items():
        failed = result.get("failed")
        note = f"{len(failed)} failed {failed[:5]}" if failed else ("ok" if failed is not None else f"{len(result['reported'])} documents reported")
        print(f"{check_id:16s} {result['units']:4d} units  {note}")
    print({kind: len(nodes) for kind, nodes in onto.items() if kind != "meta"}, "->", ONTOLOGY_PATH)
    return 1 if any(r.get("failed") for r in results.values()) else 0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    sub.add_parser("backbone")
    sub.add_parser("build")
    ex = sub.add_parser("extract")
    ex.add_argument("--model", default=make_facts.DEFAULT_MODEL, help="a preset name or model id from models.py")
    ex.add_argument("--ids", nargs="*", help="only these candidate documents")
    ex.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    if args.command == "extract":
        sys.exit(extract(args.model, args.ids, args.workers))
    if args.command == "build":
        sys.exit(build_files())
    onto = backbone(load_docs(KNOWLEDGE_DOCUMENTS_DIR))
    print({kind: len(nodes) for kind, nodes in onto.items()}, "candidate procedure documents:", len(candidates(onto)))


if __name__ == "__main__":
    main()
