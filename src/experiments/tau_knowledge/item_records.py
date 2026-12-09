"""Records of the product-side documents: the aspect each document covers and the attributes of each product.

The procedure side of the knowledge base is cached by step (doc_records.py, doc_delivery.py). The product side is
chosen per customer: which product, and which of the product's documents. For the second question every product
document gets an aspect (what kind of information it gives: overview, fees, how rewards are earned, ...), and for
the first every product gets its attributes (what a customer's wishes can be matched against). Both use names that
are fixed per class of products, so that the same kind of document has the same name for every product of a class.

usage:
  uv run python -m experiments.tau_knowledge.item_records classes [--out FILE] [--model sonnet55]
  uv run python -m experiments.tau_knowledge.item_records products [--classes FILE] [--out FILE] [--model sonnet55] [--workers 8]

`classes` is billed: one call per class of products. The model sees the title and the when-to-open line of every
document of the class and names the aspects and the attributes. It writes {"meta", "classes": {class: {"aspects":
[{"name", "covers"}], "attributes": [{"name", "meaning"}]}}, "failed"}.
`products` is billed: one call per product family. The model reads the family's documents with the two lists of its
class and gives every document one aspect and the product its attribute values. It writes {"meta", "documents":
{document: {"family", "class", "aspect"}}, "products": {family: {"class", "names", "attributes"}}, "failed"}.
Answers are kept on disk. Only the ontology, the when lines and the documents are read; no task file.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from experiments.tau_knowledge import doc_records
from experiments.tau_knowledge.make_facts import call_llm, load_docs
from experiments.tau_knowledge.ontology import ONTOLOGY_DIR, ONTOLOGY_PATH
from tau2.domains.banking_knowledge.utils import KNOWLEDGE_DOCUMENTS_DIR

CLASSES_FILE, RECORDS_FILE, WHEN_FILE, MODEL = "item_classes.json", "item_records.json", "when.json", "sonnet55"
OVERVIEW, OTHER = "overview", "other"
NAME = re.compile(r"[a-z0-9]+(_[a-z0-9]+){0,3}")

CLASS_SYSTEM = """You organise the product documents of a bank's knowledge base. <products> lists every product of one class and its documents: id | title | when an agent opens it. A customer-service agent who knows the product needs the one document that gives a certain kind of information about it. Name those kinds (aspects) for this class, and the attributes by which a customer chooses among its products.

Answer with one JSON object and nothing else:
{"aspects": [{"name": "overview", "covers": "..."}], "attributes": [{"name": "annual_fee", "meaning": "..."}]}

- aspects: 6 to 14 of them. An aspect is a kind of information that documents of several products of the class give, for example fees, how rewards are earned, who is eligible, a referral program. name: one to four lowercase words joined by "_", the same for every product. covers: at most 20 words. The first aspect is "overview", the document that introduces the product. The last is "other", for a document that fits none. Every document of <products> must fit one aspect.
- attributes: 5 to 12 properties of a product that a customer's wishes or situation can be matched against, for example a fee, a minimum balance, a rate, who the product is for. name as above. meaning: at most 15 words."""

PRODUCT_SYSTEM = """You label the documents of one product of a bank's knowledge base. <aspects> and <attributes> are fixed for the class the product belongs to. <documents> holds the product's documents.

Answer with one JSON object and nothing else:
{"documents": {"D1": "overview"}, "attributes": {"annual_fee": "..."}}

- documents: for every document of <documents>, the one aspect of <aspects> it mainly covers. Use the names of <aspects> exactly. One document is the "overview", unless none introduces the product.
- attributes: for every attribute of <attributes>, the product's value in at most 12 words, taken from the documents; "unknown" when they do not say."""


def groups(onto: dict) -> dict[str, dict[str, dict]]:
    """class -> product family -> {"names": the products of the family, "documents": its documents}."""
    found = defaultdict(dict)
    for record in onto["products"].values():
        family = onto["families"][record["family"]]
        found[family["category"]].setdefault(record["family"], {"names": [], "documents": sorted(family["documents"])})["names"].append(record["name"])
    return dict(found)


def class_problems(said: dict) -> list[str]:
    """What keeps the lists of one class from being used."""
    found = []
    for key, low, high, text in (("aspects", 6, 14, "covers"), ("attributes", 5, 12, "meaning")):
        items = said.get(key)
        if not isinstance(items, list) or not low <= len(items) <= high or not all(isinstance(item, dict) and isinstance(item.get("name"), str) and isinstance(item.get(text), str) for item in items):
            found.append(f'"{key}" must be {low} to {high} objects with "name" and "{text}"')
            continue
        names = [item["name"] for item in items]
        found += [f"{key}: {name!r} is not one to four lowercase words joined by _" for name in names if not NAME.fullmatch(name)]
        found += [f"{key}: two share a name"] if len(set(names)) < len(names) else []
        if key == "aspects" and (names[0] != OVERVIEW or names[-1] != OTHER):
            found.append('the first aspect must be "overview" and the last "other"')
    return found


def product_problems(said: dict, ids: list[str], aspects: list[str], attributes: list[str]) -> list[str]:
    """What keeps the record of one product family from being used."""
    docs, values = said.get("documents"), said.get("attributes")
    if not isinstance(docs, dict) or not isinstance(values, dict):
        return ['"documents" and "attributes" must be objects']
    found = [f"{name} has no aspect" for name in ids if name not in docs] + [f"{name}: {aspect!r} is not an aspect of <aspects>" for name, aspect in docs.items() if name in ids and aspect not in aspects]
    return found + [f"the attribute {name} is missing or not a string" for name in attributes if not isinstance(values.get(name), str)]


def ask(model: str, system: str, user: str, problems) -> tuple[dict, list[str], float]:
    """An answer that `problems` accepts, asked again with its problems when it does not: (answer, what is still wrong, cost)."""
    cost, said, wrong = 0.0, {}, []
    for _ in range(doc_records.ATTEMPTS):
        answer = call_llm(model, system, user, hashlib.sha256("\x00".join(("item_records", model, system, user)).encode()).hexdigest())
        cost += answer.get("cost") or 0.0
        said = doc_records.parse(answer["content"])
        wrong = problems(said)
        if not wrong:
            break
        user += "\n\nYour previous answer broke the rules. Answer again and fix these:\n" + "\n".join(wrong)
    return said, wrong, cost


def write_classes(found: dict[str, dict[str, dict]], titles: dict[str, str], lines: dict[str, str], model: str, out: Path) -> int:
    classes, failed, cost = {}, {}, 0.0
    for name, families in sorted(found.items()):
        shown = [f"<product name=\"{', '.join(family['names'])}\">\n" + "\n".join(f"{doc} | {titles[doc]} | {lines.get(doc, '')}" for doc in family["documents"]) + "\n</product>" for family in families.values()]
        said, wrong, spent = ask(model, CLASS_SYSTEM, f"<class>{name}</class>\n\n<products>\n" + "\n".join(shown) + "\n</products>", class_problems)
        cost += spent
        if wrong:
            failed[name] = wrong
        else:
            classes[name] = {"aspects": [{"name": a["name"], "covers": a["covers"]} for a in said["aspects"]], "attributes": [{"name": a["name"], "meaning": a["meaning"]} for a in said["attributes"]]}
    out.write_text(json.dumps({"meta": {"model": model, "prompt_sha256": hashlib.sha256(CLASS_SYSTEM.encode()).hexdigest(), "cost_usd": round(cost, 4)}, "classes": classes, "failed": failed}, indent=1) + "\n")
    print(f"{len(classes)} of {len(found)} classes -> {out}; answers used ${cost:.4f}; aspects {dict((name, len(c['aspects'])) for name, c in classes.items())}; failed {failed or 'none'}")
    return 1 if failed else 0


def write_products(found: dict[str, dict[str, dict]], classes: dict[str, dict], docs: dict[str, dict], model: str, workers: int, out: Path) -> int:
    todo = [(name, family, record) for name, families in sorted(found.items()) for family, record in sorted(families.items())]

    def one(item: tuple[str, str, dict]) -> tuple[dict, list[str], float]:
        name, _, record = item
        aspects, attributes = [a["name"] for a in classes[name]["aspects"]], [a["name"] for a in classes[name]["attributes"]]
        ids = {f"D{n}": doc for n, doc in enumerate(record["documents"], 1)}
        user = (f"<product>{', '.join(record['names'])} ({name})</product>\n\n<aspects>\n" + "\n".join(f"{a['name']} | {a['covers']}" for a in classes[name]["aspects"]) + "\n</aspects>\n\n<attributes>\n"
                + "\n".join(f"{a['name']} | {a['meaning']}" for a in classes[name]["attributes"]) + "\n</attributes>\n\n<documents>\n"
                + "\n\n".join(f'<document id="{did}" title="{docs[doc]["title"]}">\n{docs[doc]["content"].strip()}\n</document>' for did, doc in ids.items()) + "\n</documents>")
        said, wrong, cost = ask(model, PRODUCT_SYSTEM, user, lambda s: product_problems(s, list(ids), aspects, attributes))
        return ({} if wrong else {"documents": {ids[did]: said["documents"][did] for did in ids}, "attributes": {a: said["attributes"][a] for a in attributes}}), wrong, cost

    with ThreadPoolExecutor(workers) as pool:
        answers = list(pool.map(one, todo))
    documents, products, failed = {}, {}, {}
    for (name, family, record), (said, wrong, _) in zip(todo, answers):
        if wrong:
            failed[family] = wrong
            continue
        products[family] = {"class": name, "names": record["names"], "attributes": said["attributes"]}
        documents.update({doc: {"family": family, "class": name, "aspect": aspect} for doc, aspect in said["documents"].items()})
    cost = sum(c for _, _, c in answers)
    out.write_text(json.dumps({"meta": {"model": model, "prompt_sha256": hashlib.sha256(PRODUCT_SYSTEM.encode()).hexdigest(), "cost_usd": round(cost, 4)}, "documents": documents, "products": products, "failed": failed}, indent=1) + "\n")
    print(f"{len(products)} of {len(todo)} product families, {len(documents)} documents -> {out}; answers used ${cost:.4f}; failed {failed or 'none'}")
    return 1 if failed else 0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    cl = sub.add_parser("classes", help="billed: the aspects and attributes of each class of products")
    cl.add_argument("--out", type=Path, default=ONTOLOGY_DIR / CLASSES_FILE)
    pr = sub.add_parser("products", help="billed: the aspect of each product document and the attributes of each product")
    pr.add_argument("--classes", type=Path, default=ONTOLOGY_DIR / CLASSES_FILE)
    pr.add_argument("--out", type=Path, default=ONTOLOGY_DIR / RECORDS_FILE)
    pr.add_argument("--workers", type=int, default=8)
    for parser in (cl, pr):
        parser.add_argument("--model", default=MODEL, help="a preset name or model id from models.py")
    args = ap.parse_args()
    found = groups(json.loads(Path(ONTOLOGY_PATH).read_text()))
    docs = {doc["id"]: doc for doc in load_docs(KNOWLEDGE_DOCUMENTS_DIR)}
    if args.command == "classes":
        raise SystemExit(write_classes(found, {doc: record["title"] for doc, record in docs.items()}, json.loads((ONTOLOGY_DIR / WHEN_FILE).read_text())["lines"], args.model, args.out))
    raise SystemExit(write_products(found, json.loads(args.classes.read_text())["classes"], docs, args.model, args.workers, args.out))


if __name__ == "__main__":
    main()
