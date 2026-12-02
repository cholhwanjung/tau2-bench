"""Deliver the ontology to the agent: a card in the system prompt and ontology-scoped KB_search.

Switched on with the retrieval kwarg ``ontology_dir`` (see tau2.domains.banking_knowledge.retrieval):

  --retrieval-config openai_embeddings \
  --retrieval-config-kwargs '{"ontology_dir": "data/tau2/domains/banking_knowledge/ontology"}'

  uv run python -m experiments.tau_knowledge.ontology_retrieval      # print the card

The card lists the product families, the products and the procedures; it names
no tool. Scoped search changes which documents a query returns only when the
query names a product: documents of other products in the top results give way
to documents of the named product. Documents that belong to no product (general
topics, procedures) keep their place, the number of results stays the same and
every result starts with a line saying what the document describes. The rule and
its limit were chosen on the train tasks of split.json only.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from experiments.tau_knowledge.ontology import ONTOLOGY_PATH

MAX_SWAPS = 5  # scoping replaces at most this many of the baseline results
TRIGGER_CHARS = 160  # a procedure's trigger is cut to one line of this length on the card


def label(node_id: str, onto: dict) -> str:
    """A family id or category as words: doc_credit_cards_gold_rewards_card -> gold rewards card."""
    category = onto["families"][node_id]["category"] if node_id in onto["families"] else None
    text = node_id[len(f"doc_{category}_"):] if category else node_id
    return text.replace("_", " ")


def named_families(onto: dict, query: str) -> set[str]:
    """Families of the products the query names; a name inside a longer matched name does not count."""
    hits = []
    for product in onto["products"].values():
        for name in {product["name"], re.sub(r"\s*\([^)]*\)$", "", product["name"])}:
            for match in re.finditer(rf"(?<![A-Za-z0-9]){re.escape(name)}(?![A-Za-z0-9])", query, re.IGNORECASE):
                hits.append((match.start(), match.end(), product["family"]))
    return {
        family for start, end, family in hits
        if not any(s <= start and end <= e and e - s > end - start for s, e, _ in hits)
    }


def scope(onto: dict, query: str, ranked: list[str], k: int, max_swaps: int = MAX_SWAPS) -> list[str]:
    """The k documents to return for a query, given every document ranked by the baseline search."""
    top = ranked[:k]
    families = named_families(onto, query)
    if not families:
        return top
    family = {doc_id: onto["documents"][doc_id]["family"] for doc_id in ranked}
    of_other_products = [d for d in top if family[d] not in families and onto["families"][family[d]]["products"]]
    incoming = [d for d in ranked[k:] if family[d] in families]
    swaps = min(max_swaps, len(of_other_products), len(incoming))
    dropped = set(of_other_products[len(of_other_products) - swaps:]) if swaps else set()
    kept = [d for d in top if d not in dropped] + incoming[:swaps]
    return [d for d in kept if family[d] in families] + [d for d in kept if family[d] not in families]


def header(onto: dict, doc_id: str) -> str:
    """One line saying what the document describes."""
    document = onto["documents"][doc_id]
    parts = [f"family: {label(document['family'], onto)}", f"category: {onto['families'][document['family']]['category'].replace('_', ' ')}"]
    if document["products"]:
        parts.append("product: " + "; ".join(onto["products"][p]["name"] for p in document["products"]))
    if document["procedures"]:
        parts.append("procedures: " + "; ".join(onto["procedures"][p]["name"] for p in document["procedures"]))
    return "[" + " | ".join(parts) + "]"


def one_line(text: str, limit: int = TRIGGER_CHARS) -> str:
    text = re.sub(r"\s+", " ", re.sub(r"(?m)^\s*(?:[-*]|\d+\.)\s+", "", text)).strip()
    return text if len(text) <= limit else text[:limit].rsplit(" ", 1)[0] + "…"


def card(onto: dict) -> str:
    """The ontology card: types, families and products by category, and the procedures. It names no tool."""
    lines = [
        "## Knowledge base map",
        "",
        f"The knowledge base has {len(onto['documents'])} documents. This map lists what they describe. "
        "It is an index for searching, not the policy: read the documents before you act, and follow them.",
        "",
        "- A family is a group of documents about one product or one topic. Every document belongs to one family.",
        "- A product is an account, card or service of the bank. When a search names a product exactly as written below, "
        "documents of that product are returned ahead of documents of other products.",
        "- A procedure is something the agent or the customer does step by step. An internal document gives its trigger, "
        "what must be true first, the steps and the exceptions. Search for a procedure by its name.",
        "",
        "### Products and topics by category",
    ]
    by_category: dict[str, dict[str, list[str]]] = {}
    for family_id, family in sorted(onto["families"].items()):
        group = by_category.setdefault(family["category"], {"products": [], "topics": []})
        if family["products"]:
            group["products"].append(" / ".join(onto["products"][p]["name"] for p in family["products"]))
        else:
            group["topics"].append(label(family_id, onto))
    for category, group in by_category.items():
        parts = (["products: " + "; ".join(group["products"])] if group["products"] else []) + (
            ["topics: " + "; ".join(group["topics"])] if group["topics"] else []
        )
        lines.append(f"- {category.replace('_', ' ')}. " + ". ".join(parts))
    lines += ["", "### Procedures (name: when it applies)"]
    for procedure in onto["procedures"].values():
        trigger = one_line(procedure["slots"].get("trigger", ""))
        if any(tool in trigger for tool in onto["tools"]):
            trigger = ""  # the card names no tool
        lines.append(f"- {procedure['name']}" + (f": {trigger}" if trigger else ""))
    text = "\n".join(lines)
    named = [tool for tool in onto["tools"] if tool in text]
    if named:
        raise ValueError(f"the ontology card would name tools: {named}")
    return text


def load(ontology_dir: str | Path) -> dict:
    return json.loads((Path(ontology_dir) / ONTOLOGY_PATH.name).read_text())


class ScopedPipeline:
    """A KB_search pipeline whose results are scoped by the ontology; everything else is the wrapped pipeline."""

    def __init__(self, pipeline, ontology_dir: str | Path):
        if pipeline.postprocessors:
            raise ValueError("ontology-scoped search ranks every document first; it does not support a reranker")
        self._pipeline = pipeline
        self._onto = load(ontology_dir)
        self._top_k = pipeline.retrievers[0].top_k
        pipeline.set_overrides(retriever_top_k=len(self._onto["documents"]))

    def retrieve(self, query: str, top_k: int | None = None, return_timing: bool = False):
        result = self._pipeline.retrieve(query, return_timing=True)
        score = dict(result.results)
        result.results = [(d, score[d]) for d in scope(self._onto, query, [d for d, _ in result.results], top_k or self._top_k)]
        return result if return_timing else result.results

    def get_document_title(self, doc_id: str):
        return self._pipeline.get_document_title(doc_id)

    def get_document_content(self, doc_id: str):
        return f"{header(self._onto, doc_id)}\n{self._pipeline.get_document_content(doc_id) or ''}"


if __name__ == "__main__":
    print(card(load(ONTOLOGY_PATH.parent)))
