"""The product side of document delivery: which products' documents a conversation needs, turn by turn.

doc_delivery.py gives the procedure documents of the steps a customer requests. Product documents depend on the
customer: on the product they have (own) or on the products they could choose (option). Two things find them here:
- Finder: the products whose names occur in a text, by code (longest name first, so a name inside a longer name
  does not count)
- the selector: one model call per customer utterance that names the products the agent has to read about and, per
  product, the aspects (item_records.py). Every selection carries words copied from the customer or the records.

usage:
  uv run python -m experiments.tau_knowledge.item_delivery prompt
  uv run python -m experiments.tau_knowledge.item_delivery replay RESULTS.json --out FILE --budget USD [--workers 8] [--limit N]

`prompt` is free: the size and hash of the selector's system prompt. `replay` is billed: the selector on the saved
conversations of a run. It stops when the answers billed in this run reach --budget; the answers are kept on disk
(doc_delivery.ask), so a second run continues from them. It writes {"meta", "conversations": [{"task", "trial",
"turns": [{"added": {product family: aspects it gained}, "kinds", "discarded", "answer", cost fields}]}]}.
Only the item records, the item classes and the saved conversations are read; no task file.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import threading
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from experiments.tau_knowledge import doc_delivery as dd
from experiments.tau_knowledge import doc_records
from experiments.tau_knowledge.item_records import CLASSES_FILE, RECORDS_FILE
from experiments.tau_knowledge.ontology import ONTOLOGY_DIR

KINDS, ASPECTS, RECORDS_SHOWN, EFFORT = ("own", "option"), 3, 2000, "low"  # aspects kept per selection; characters shown of a new tool result

SYSTEM = """You watch a bank's customer-service conversation on behalf of a retrieval system. The system hands the agent the bank's internal documents about its products (accounts, cards, plans). You name the products whose documents the agent has to read to handle what the customer asks, and for each product the aspects to read about.

<catalog> lists every product by class, with an id. Each class has aspects (the kinds of document its products have) and each product has attributes (what tells it apart from the others of its class). <found> lists the products whose names occur so far in the customer's words or in the records the agent looked up. <selected> lists what you selected at earlier utterances. <newest> is the newest part of the conversation and ends with the customer's newest utterance.

A product needs documents in one of two ways:
- own: the customer's request is about a product they already have: a fee or a charge on it, a dispute, its rewards or interest, its limit, closing or changing it. Select the product the request is about: the one the customer names, or the one the record of the account or card in question shows. Do not select a product only because it appears among the customer's accounts or cards.
- option: the customer wants to get, open, apply for, upgrade to, compare or be recommended a product, or to refer someone to one. Select every product of that class that the customer could end up with: leave out only those that what the customer has said about themself or their wishes rules out (use the attributes). When nothing said so far tells the products of the class apart, select the whole class. A product the customer names as one they consider is always selected.

Answer with one JSON object and nothing else:
{"select": [{"ids": ["P07"], "kind": "own", "aspects": ["fees_and_foreign_use"], "quote": "..."}]}

- select: only additions to <selected>: products not selected yet, or new aspects for a selected product. Most utterances add nothing (identity checks, confirmations, thanks): then answer {"select": []}.
- ids: one or more ids of <catalog> that share the kind, the aspects and the quote.
- kind: "own" or "option".
- aspects: what the agent has to read about beyond the product's introduction, as aspect names of the products' class; at most three, [] when the introduction is enough. For "own" the aspects the request turns on (the fee, the reward rule, the limit); for "option" the aspects the customer's wishes turn on.
- quote: words copied exactly from the customer or from a records line in <conversation> or <newest> that show the request or the product. An item whose quote is not found there is discarded."""

norm = lambda text: " " + " ".join(re.sub(r"[^a-z0-9]+", " ", str(text).lower()).split()) + " "


class Finder:
    """The product families whose names occur in a text."""

    def __init__(self, products: dict[str, dict]):
        self.names = defaultdict(set)  # a name as it may be written -> the families it names
        for family, record in products.items():
            for name in record["names"]:
                self.names[norm(name)].add(family)
                self.names[norm(re.sub(r"\(.*?\)", " ", name))].add(family)  # "Green Account (checking)" is said and recorded as "Green Account"
            if family[4:].startswith(record["class"] + "_"):
                self.names[norm(family[5 + len(record["class"]):])].add(family)  # the family's own name, e.g. "navy blue" for the Navy Blue Account
        self.names.pop("  ", None)
        self.order = sorted(self.names, key=len, reverse=True)

    def __call__(self, text: str) -> set[str]:
        text, found = norm(text), set()
        for name in self.order:
            if name in text:
                found |= self.names[name]
                text = text.replace(name, " # ")
        return found


class Catalog:
    """The products and aspects the selector chooses from, and its system prompt."""

    def __init__(self, classes: dict[str, dict], products: dict[str, dict]):
        self.family = {f"P{n:02d}": family for n, family in enumerate(sorted(products, key=lambda f: (products[f]["class"], f)), 1)}
        self.id = {family: pid for pid, family in self.family.items()}
        self.klass = {family: record["class"] for family, record in products.items()}
        self.aspects = {name: {aspect["name"] for aspect in entry["aspects"]} for name, entry in classes.items()}
        self.label = {family: " / ".join(record["names"]) for family, record in products.items()}
        blocks = []
        for name in sorted(classes):
            lines = [f"{self.id[f]} | {self.label[f]} | " + "; ".join(f"{k}: {v}" for k, v in products[f]["attributes"].items() if v.lower() != "unknown")
                     for f in sorted(products) if products[f]["class"] == name]
            blocks.append(f'<class name="{name}">\naspects: ' + "; ".join(f"{a['name']} ({a['covers']})" for a in classes[name]["aspects"]) + "\n" + "\n".join(lines) + "\n</class>")
        self.system = SYSTEM + "\n\n<catalog>\n" + "\n".join(blocks) + "\n</catalog>"


def selected(catalog: Catalog, state: dict[str, dict]) -> str:
    return "\n".join(f"{catalog.id[f]} ({s['kind']})" + (f": {', '.join(s['aspects'])}" if s["aspects"] else "") for f, s in state.items()) or "none"


def take(answer: dict, catalog: Catalog, state: dict[str, dict], quotable: str, turn: int) -> tuple[dict[str, list[str]], list[str]]:
    """Add to the state (family -> kind, aspects, turn) what an answer newly selects: (family -> the aspects it gained, why other items were discarded)."""
    added, discarded = {}, []
    items = answer.get("select")
    for item in items if isinstance(items, list) else []:
        if not isinstance(item, dict) or item.get("kind") not in KINDS or not isinstance(item.get("ids"), list):
            discarded.append("malformed item")
            continue
        quote = dd.squeeze(item.get("quote") or "").lower()
        if len(quote) < 3 or quote not in quotable:
            discarded.append("quote not found")
            continue
        named = [a for a in item["aspects"] if isinstance(a, str)] if isinstance(item.get("aspects"), list) else []
        for pid in item["ids"]:
            family = catalog.family.get(pid) if isinstance(pid, str) else None
            if family is None:
                discarded.append("unknown id")
                continue
            fresh = family not in state
            entry = state.setdefault(family, {"kind": item["kind"], "aspects": [], "turn": turn})
            new = [a for a in dict.fromkeys(named) if a in catalog.aspects[catalog.klass[family]] and a not in entry["aspects"]][:ASPECTS]
            entry["aspects"] += new
            if fresh or new:
                added.setdefault(family, []).extend(new)
    return added, discarded


def replay(sim: dict, catalog: Catalog, find: Finder, ask) -> dict:
    """The selector on a saved conversation: what each customer utterance newly selected."""
    state, earlier, quotable, named, rows = {}, [], "", set(), []
    for n, turn in enumerate(dd.turns(sim), 1):
        shown = lambda limits: [f"{who}: {dd.cut(dd.squeeze(text), limits[who])}" for who, text in turn["since"]] + [f"customer: {dd.squeeze(turn['customer'])}"]
        newest = shown({"agent": dd.AGENT, "records": RECORDS_SHOWN})
        for who, text in turn["since"] + [("customer", turn["customer"])]:
            named |= find(text) if who != "agent" else set()
        user = (f"<conversation>\n{chr(10).join(earlier) or '(nothing before the newest part)'}\n</conversation>\n\n"
                f"<found>\n{', '.join(f'{catalog.id[f]} {catalog.label[f]}' for f in sorted(named, key=catalog.id.get)) or 'none'}\n</found>\n\n"
                f"<selected>\n{selected(catalog, state)}\n</selected>\n\n<newest>\n{chr(10).join(newest)}\n</newest>")
        quotable += " " + " ".join(line.split(": ", 1)[1] for line in newest if not line.startswith("agent: ")).lower()
        answer = ask(catalog.system, user)
        said = doc_records.parse(answer["content"])
        added, discarded = take(said, catalog, state, quotable, n)
        rows.append({"added": added, "kinds": {family: state[family]["kind"] for family in added}, "discarded": discarded, "answer": said,
                     **{name: answer.get(name, 0) for name in ("cost", "billed", "prompt_tokens", "completion_tokens", "cached_tokens")}})
        earlier += shown({"agent": dd.EARLIER, "records": dd.EARLIER})
    return {"task": sim["task_id"], "trial": sim.get("trial", 0), "turns": rows}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    sub.add_parser("prompt", help="free: the size and hash of the selector's system prompt")
    rp = sub.add_parser("replay", help="billed: the selector on the saved conversations of a run")
    rp.add_argument("results")
    rp.add_argument("--out", type=Path, required=True)
    rp.add_argument("--budget", type=float, required=True, help="stop when the answers billed in this run reach this many dollars")
    rp.add_argument("--workers", type=int, default=8)
    rp.add_argument("--limit", type=int)
    args = ap.parse_args()
    products = json.loads((ONTOLOGY_DIR / RECORDS_FILE).read_text())["products"]
    catalog = Catalog(json.loads((ONTOLOGY_DIR / CLASSES_FILE).read_text())["classes"], products)
    sha = hashlib.sha256(catalog.system.encode()).hexdigest()
    if args.command == "prompt":
        print(f"{len(catalog.family)} products in {len(catalog.aspects)} classes; system prompt {len(catalog.system):,} characters; sha256 {sha[:16]}")
        return
    spent, lock = [0.0], threading.Lock()

    def asked(system: str, user: str) -> dict:
        with lock:
            if spent[0] >= args.budget:
                raise RuntimeError(f"the budget of ${args.budget} is used up; the answers so far are kept on disk")
        answer = dd.ask(system, user, EFFORT)
        with lock:
            spent[0] += answer["billed"]
        return answer

    find = Finder(products)
    sims = [sim for sim in json.loads(Path(args.results).read_text())["simulations"] if sim.get("messages")][: args.limit]
    with ThreadPoolExecutor(args.workers) as pool:
        rows = list(pool.map(lambda sim: replay(sim, catalog, find, asked), sims))
    calls = [turn for row in rows for turn in row["turns"]]
    total = lambda name: sum(turn[name] for turn in calls)
    meta = {"results": args.results, "model": dd.MODEL, "effort": EFFORT, "prompt_sha256": sha, "conversations": len(rows), "calls": len(calls),
            "cost_usd": round(total("cost"), 4), "billed_now_usd": round(total("billed"), 4)}
    args.out.write_text(json.dumps({"meta": meta, "conversations": rows}, indent=1) + "\n")
    kinds = Counter(kind for turn in calls for kind in turn["kinds"].values())
    print(f"{len(rows)} conversations, {len(calls)} calls -> {args.out}; billed now ${total('billed'):.4f}, answers used ${total('cost'):.4f} "
          f"(${total('cost') / max(1, len(calls)):.5f} per call); prompt tokens {total('prompt_tokens') / max(1, len(calls)):.0f} per call, "
          f"{total('cached_tokens') / max(1, total('prompt_tokens')):.1%} read from the cache, completion tokens {total('completion_tokens') / max(1, len(calls)):.0f} per call")
    print(f"per conversation: own products {kinds['own'] / max(1, len(rows)):.2f}, option products {kinds['option'] / max(1, len(rows)):.2f}, "
          f"aspects {sum(len(a) for turn in calls for a in turn['added'].values()) / max(1, len(rows)):.2f}; "
          f"discarded {dict(Counter(reason for turn in calls for reason in turn['discarded'])) or 'nothing'}")


if __name__ == "__main__":
    main()
