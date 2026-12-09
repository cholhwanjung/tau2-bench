"""Stage 4 of the retrieval caching design (plan 23.13, 23.30): the two delivery pipelines in a live conversation.

  delivery_agent       arm A2D: arm A2 (plan_cache_agent) plus delivered documents; KB_search is kept
  delivery_only_agent  arm A2DX: the same without KB_search: the delivered documents stand in for search
  delivery_procedure_agent  arm A2DP: A2 plus the procedure side's documents only; KB_search is kept (added after
                       the test values of A2D and A2DX were seen, to tell the two sides apart)

At every customer utterance, before the agent answers, the conversation so far goes through
- the procedure side (doc_delivery.py): the step classifier (request catalog with the step lines, cases and question
  entries, thinking low; prompt sha256 4703bb4ced8da875) and composition M: request_documents with the train
  examples (step_examples.json) and the "must" dependencies; question entries are not delivered (23.22)
- the product side (item_delivery.py): the product selector (prompt sha256 6136eefbba984dd3) and composition R3:
  own products get their first document and the aspects at least half of the train tasks sharing a selected request
  step needed; every selected product gets its first document; a class in which an option product is selected gets
  the first document of every one of its products (23.28)
The two calls run in parallel and see exactly what the offline replays saw (the replays are rerun on the
conversation so far; earlier turns come from the answer cache on disk). Documents not given before are appended to
the utterance in the agent's own history as one block, after the plan fragments of A2; the customer never sees them.
Each delivery is recorded in the raw_data of the reply that follows, under "delivery".

The task tau2 passes along is read for one thing only: when it is a train task, its own examples are left out of the
train material, as in the offline scoring.

usage (billed): uv run python -m experiments.tau_knowledge.delivery_agent run ARGS... (tau2's `run` with the two
agents registered; see experiment-notes for the arm commands)
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

from experiments.tau_knowledge import doc_delivery as dd
from experiments.tau_knowledge import doc_records, item_delivery, plan_agents, plan_cache, step_examples, strata
from experiments.tau_knowledge.item_records import CLASSES_FILE, RECORDS_FILE
from experiments.tau_knowledge.ontology import ONTOLOGY_DIR
from tau2.data_model.message import AssistantMessage, UserMessage

STEP_PROMPT, ITEM_PROMPT = "4703bb4ced8da875", "6136eefbba984dd3"  # sha256 prefixes of the prompts the offline runs used
SEARCH = "KB_search"
HEADER = ("<knowledge_documents>\nThe bank's retrieval system gives you these internal documents for this conversation. It adds more as the "
          "conversation goes on and does not repeat a document it gave before. Read the ones that bear on the request before you act.")
HEADER_ONLY = ("<knowledge_documents>\nThe knowledge base cannot be searched in this conversation: the bank's retrieval system gives you its "
               "internal documents instead, and adds more as the conversation goes on (a document given before is not repeated). Read the ones "
               "that bear on the request before you act.")


class Pipelines:
    """What both sides read, loaded once."""

    def __init__(self):
        records = json.loads((ONTOLOGY_DIR / doc_records.RECORDS_FILE).read_text())["records"]
        self.docs = {doc["id"]: doc for doc in dd.load_docs(dd.KNOWLEDGE_DOCUMENTS_DIR)}
        titles = {doc_id: doc["title"] for doc_id, doc in self.docs.items()}
        when = json.loads((ONTOLOGY_DIR / dd.LINES_FILE).read_text())["lines"]
        self.cases = json.loads((ONTOLOGY_DIR / dd.CASES_FILE).read_text())["cases"]
        lines_of = json.loads((ONTOLOGY_DIR / dd.WHEN_FILE).read_text())["lines"]
        self.entries = dd.cache(records)
        questions = {doc: lines_of[doc] for doc in dd.question_documents(records, self.entries)}
        self.steps = dd.Catalog(self.entries, doc_records.catalog(), titles, request=True, every_tool=True, when=when, cases=self.cases, questions=questions)
        self.examples = json.loads((ONTOLOGY_DIR / step_examples.EXAMPLES_FILE).read_text())["examples"]
        self.depends = dd.must(json.loads((ONTOLOGY_DIR / dd.DEPENDENCIES_FILE).read_text())["edges"])
        self.takes = dd.arguments()
        self.records = records
        products = json.loads((ONTOLOGY_DIR / RECORDS_FILE).read_text())
        self.products, self.documents = products["products"], products["documents"]
        self.items = item_delivery.Catalog(json.loads((ONTOLOGY_DIR / CLASSES_FILE).read_text())["classes"], self.products)
        self.find = item_delivery.Finder(self.products)
        self.item_tasks = json.loads((ONTOLOGY_DIR / step_examples.ITEMS_FILE).read_text())["tasks"]
        self.of_family: dict[str, list[str]] = {}
        for doc, record in sorted(self.documents.items()):
            self.of_family.setdefault(record["family"], []).append(doc)
        for catalog, want in ((self.steps, STEP_PROMPT), (self.items, ITEM_PROMPT)):
            got = hashlib.sha256(catalog.system.encode()).hexdigest()
            if not got.startswith(want):
                raise ValueError(f"a prompt changed since the offline runs: {got[:16]} against {want}")

    @lru_cache(maxsize=None)
    def train_examples(self, left_out: str) -> dict:
        """The procedure side's train examples with one train task left out (as the offline scoring did)."""
        train = [t for t in json.loads(strata.SPLIT_PATH.read_text())["train"] if t != left_out]
        return step_examples.examples(self.entries, *step_examples.labels(train, self.records), train)

    def aspects(self, steps: frozenset, left_out: str) -> set[tuple[str, str]]:
        """(class, aspect) that at least half of the train tasks sharing a request step needed (23.25, "half")."""
        users = [t for t, e in self.item_tasks.items() if t != left_out and steps & set(e["steps"]) and e["keys"]]
        seen = Counter(tuple(k) for t in users for k in self.item_tasks[t]["keys"])
        return {k for k, n in seen.items() if 2 * n >= len(users)}

    def product_documents(self, selection: dict[str, dict], steps: set[str], left_out: str) -> set[str]:
        """Composition R3 of plan 23.28."""
        first = lambda families: {d for f in families for d in self.of_family.get(f, []) if d.endswith("_001")}
        keys = self.aspects(frozenset(steps), left_out)
        own = [f for f, s in selection.items() if s["kind"] == "own"]
        found = first(selection) | {d for f in own for d in self.of_family.get(f, []) if (self.documents[d]["class"], self.documents[d]["aspect"]) in keys}
        classes = {self.products[f]["class"] for f, s in selection.items() if s["kind"] == "option"}
        return found | first(f for f, r in self.products.items() if r["class"] in classes)


@lru_cache(maxsize=None)
def pipelines() -> Pipelines:
    return Pipelines()


def as_saved(messages: list, utterances: list[str]) -> dict:
    """The agent's history in the form of a saved simulation, with the customer's utterances as they were said (the
    history holds them with the appended blocks)."""
    out, said = [], iter(utterances)
    for m in messages:
        role = m.role
        entry = {"role": role, "content": m.content, "id": getattr(m, "id", None), "requestor": getattr(m, "requestor", None),
                 "tool_calls": [{"id": call.id, "name": call.name} for call in (getattr(m, "tool_calls", None) or [])]}
        if role == "user" and m.content:
            entry["content"] = next(said)
        out.append(entry)
    return {"task_id": "live", "messages": out}


def deliver(sim: dict, pipes: Pipelines, left_out: str, ask_step=None, ask_item=None, products: bool = True) -> dict:
    """Both sides on a conversation so far: the documents of what is selected, and the cost of the newest calls.
    ask_step, ask_item: the two calls (default: doc_delivery.ask with the efforts of the offline runs)."""
    ask_step = ask_step or (lambda system, user: dd.ask(system, user, "low"))
    ask_item = ask_item or (lambda system, user: dd.ask(system, user, item_delivery.EFFORT))
    examples = pipes.examples if left_out == "" else pipes.train_examples(left_out)
    give = lambda state: dd.request_documents(pipes.entries, state, examples, pipes.cases, pipes.depends, pipes.takes)
    with ThreadPoolExecutor(2) as pool:
        steps_run = pool.submit(dd.replay, sim, pipes.steps, ask_step, None, give)
        items_run = pool.submit(item_delivery.replay, sim, pipes.items, pipes.find, ask_item) if products else None
        steps_rows, items_rows = steps_run.result()["turns"], items_run.result()["turns"] if products else []
    procedure = set().union(*[set(row["given"]) for row in steps_rows]) if steps_rows else set()
    request = {tool for row in steps_rows for tool in row["steps"] + row["other"] if not tool.startswith("get_") and tool != "log_verification"}
    selection: dict[str, dict] = {}
    for row in items_rows:
        for family in row["added"]:
            selection.setdefault(family, {"kind": row["kinds"][family]})
    product = pipes.product_documents(selection, request, left_out)
    newest = [rows[-1] for rows in (steps_rows, items_rows) if rows]
    return {"procedure": procedure, "product": product, "steps": sorted(request), "selection": selection,
            "billed": sum(row["billed"] for row in newest), "cost": sum(row["cost"] for row in newest)}


def render(doc_ids: list[str], docs: dict[str, dict], only: bool) -> str:
    body = "\n".join(f'<document id="{d}" title="{docs[d]["title"]}">\n{docs[d]["content"]}\n</document>' for d in doc_ids)
    return f"{HEADER_ONLY if only else HEADER}\n{body}\n</knowledge_documents>"


class DeliveryState(plan_agents.PlanState):
    delivered: list[str] = []
    record: dict | None = None


class DeliveryAgent(plan_agents.PlanCacheAgent):
    def __init__(self, *args, left_out: str = "", only: bool = False, products: bool = True, **kwargs):
        super().__init__(*args, **kwargs)
        self.left_out, self.only, self.products = left_out, only, products

    def get_init_state(self, message_history=None) -> DeliveryState:
        state = super().get_init_state(message_history)
        return DeliveryState(system_messages=state.system_messages, messages=state.messages, transcript=state.transcript, shown=state.shown)

    def consult(self, state: DeliveryState):
        block, event = super().consult(state)
        start = time.perf_counter()
        utterances = [line.removeprefix("customer: ") for line in state.transcript if line.startswith("customer: ")]
        sim = as_saved(state.messages + [UserMessage(role="user", content=utterances[-1])], utterances)
        found = deliver(sim, pipelines(), self.left_out, products=self.products)
        new = [d for d in sorted(found["procedure"]) + sorted(found["product"] - found["procedure"]) if d not in state.delivered and d in pipelines().docs]
        state.delivered.extend(new)
        state.record = {"new": new, "procedure": sorted(found["procedure"]), "product": sorted(found["product"]), "steps": found["steps"],
                        "selection": found["selection"], "cost": found["cost"], "billed": found["billed"], "seconds": time.perf_counter() - start}
        if new:
            block = "\n\n".join(part for part in (block, render(new, pipelines().docs, self.only)) if part)
        return block, event

    def generate_next_message(self, message, state: DeliveryState):
        reply, state = super().generate_next_message(message, state)
        if state.record is not None:
            reply.raw_data = {**(reply.raw_data or {}), "delivery": state.record}
            state.record = None
        return reply, state


def create(tools, domain_policy, only: bool, products: bool = True, **kwargs):
    plans = plan_agents.store(os.environ.get(plan_agents.ENV) or str(plan_cache.PLAN_CACHE_DIR), "plans.json")
    task = kwargs.get("task")
    train = set(json.loads(strata.SPLIT_PATH.read_text())["train"])
    left_out = task.id if task is not None and task.id in train else ""
    if only:
        tools = [tool for tool in tools if not tool.name.startswith(SEARCH)]
    return DeliveryAgent(tools=tools, domain_policy=domain_policy, llm=kwargs.get("llm"), llm_args=kwargs.get("llm_args"), plans=plans,
                         left_out=left_out, only=only, products=products)


def main() -> None:
    from tau2 import cli
    from tau2.registry import registry

    registry.register_agent_factory(lambda tools, domain_policy, **kw: create(tools, domain_policy, False, **kw), "delivery_agent")
    registry.register_agent_factory(lambda tools, domain_policy, **kw: create(tools, domain_policy, True, **kw), "delivery_only_agent")
    registry.register_agent_factory(lambda tools, domain_policy, **kw: create(tools, domain_policy, False, False, **kw), "delivery_procedure_agent")
    pipelines()  # fail before any conversation if an artifact is missing or a prompt changed
    sys.argv = ["tau2"] + sys.argv[1:]
    cli.main()


if __name__ == "__main__":
    main()
