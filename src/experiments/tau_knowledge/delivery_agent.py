"""Stage 4 of the retrieval caching design (plan 23.13, 23.30): the procedure documents delivered in a live conversation.

  delivery_procedure_agent  arm A2DP: arm A2 (plan_cache_agent) plus the procedure side's documents. KB_search is
                            kept, and the product documents are left to it (the arms that also delivered product
                            documents, with and without KB_search, lost passes on the test tasks and are not kept)

At every customer utterance, before the agent answers, the conversation so far goes through the procedure side
(doc_delivery.py): the step classifier (request catalog with the step lines, cases and question entries, thinking
low; prompt sha256 4703bb4ced8da875) and composition M: request_documents with the train examples
(step_examples.json) and the "must" dependencies; question entries are not delivered (23.22).
The call sees exactly what the offline replays saw (the replay is rerun on the conversation so far; earlier turns
come from the answer cache on disk). Documents not given before are appended to the utterance in the agent's own
history as one block, after the plan fragments of A2; the customer never sees them. Each delivery is recorded in
the raw_data of the reply that follows, under "delivery".

The task tau2 passes along is read for one thing only: when it is a train task, its own examples are left out of the
train material, as in the offline scoring.

usage (billed): uv run python -m experiments.tau_knowledge.delivery_agent run ARGS... (tau2's `run` with the agent
registered; see experiment-notes for the arm command)
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from functools import lru_cache

from experiments.tau_knowledge import doc_delivery as dd
from experiments.tau_knowledge import doc_records, plan_agents, plan_cache, step_examples, strata
from experiments.tau_knowledge.ontology import ONTOLOGY_DIR
from tau2.data_model.message import AssistantMessage, UserMessage

STEP_PROMPT = "4703bb4ced8da875"  # sha256 prefix of the prompt the offline runs used
HEADER = ("<knowledge_documents>\nThe bank's retrieval system gives you these internal documents for this conversation. It adds more as the "
          "conversation goes on and does not repeat a document it gave before. Read the ones that bear on the request before you act.")


class Pipelines:
    """What the procedure side reads, loaded once."""

    def __init__(self):
        records = json.loads((ONTOLOGY_DIR / doc_records.RECORDS_FILE).read_text())["records"]
        self.docs = {doc["id"]: doc for doc in dd.load_docs(dd.KNOWLEDGE_DOCUMENTS_DIR)}
        titles = {doc_id: doc["title"] for doc_id, doc in self.docs.items()}
        when = json.loads((ONTOLOGY_DIR / dd.LINES_FILE).read_text())["lines"]
        self.cases = json.loads((ONTOLOGY_DIR / dd.CASES_FILE).read_text())["cases"]
        lines_of = json.loads((ONTOLOGY_DIR / dd.WHEN_FILE).read_text())["lines"]
        self.entries = dd.cache(records)
        questions = {doc: lines_of[doc] for doc in dd.question_documents(records, self.entries)}
        self.steps = dd.Catalog(self.entries, doc_records.catalog(), titles, when, self.cases, questions)
        self.examples = json.loads((ONTOLOGY_DIR / step_examples.EXAMPLES_FILE).read_text())["examples"]
        self.depends = dd.must(json.loads((ONTOLOGY_DIR / dd.DEPENDENCIES_FILE).read_text())["edges"])
        self.takes = dd.arguments()
        self.records = records
        got = hashlib.sha256(self.steps.system.encode()).hexdigest()
        if not got.startswith(STEP_PROMPT):
            raise ValueError(f"a prompt changed since the offline runs: {got[:16]} against {STEP_PROMPT}")

    @lru_cache(maxsize=None)
    def train_examples(self, left_out: str) -> dict:
        """The procedure side's train examples with one train task left out (as the offline scoring did)."""
        train = [t for t in json.loads(strata.SPLIT_PATH.read_text())["train"] if t != left_out]
        return step_examples.examples(self.entries, *step_examples.labels(train, self.records), train)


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


def deliver(sim: dict, pipes: Pipelines, left_out: str, ask_step=None) -> dict:
    """The procedure side on a conversation so far: the documents of what is selected, and the cost of the newest call.
    ask_step: the classifier call (default: doc_delivery.ask with the effort of the offline runs)."""
    ask_step = ask_step or (lambda system, user: dd.ask(system, user, "low"))
    examples = pipes.examples if left_out == "" else pipes.train_examples(left_out)
    give = lambda state: dd.request_documents(pipes.entries, state, examples, pipes.cases, pipes.depends, pipes.takes)
    rows = dd.replay(sim, pipes.steps, ask_step, give)["turns"]
    procedure = set().union(*[set(row["given"]) for row in rows]) if rows else set()
    request = {tool for row in rows for tool in row["steps"] + row["other"] if not tool.startswith("get_") and tool != "log_verification"}
    newest = rows[-1:]
    return {"procedure": procedure, "steps": sorted(request), "billed": sum(row["billed"] for row in newest), "cost": sum(row["cost"] for row in newest)}


def render(doc_ids: list[str], docs: dict[str, dict]) -> str:
    body = "\n".join(f'<document id="{d}" title="{docs[d]["title"]}">\n{docs[d]["content"]}\n</document>' for d in doc_ids)
    return f"{HEADER}\n{body}\n</knowledge_documents>"


class DeliveryState(plan_agents.PlanState):
    delivered: list[str] = []
    record: dict | None = None


class DeliveryAgent(plan_agents.PlanCacheAgent):
    def __init__(self, *args, left_out: str = "", **kwargs):
        super().__init__(*args, **kwargs)
        self.left_out = left_out

    def get_init_state(self, message_history=None) -> DeliveryState:
        state = super().get_init_state(message_history)
        return DeliveryState(system_messages=state.system_messages, messages=state.messages, transcript=state.transcript, shown=state.shown)

    def consult(self, state: DeliveryState):
        block, event = super().consult(state)
        start = time.perf_counter()
        utterances = [line.removeprefix("customer: ") for line in state.transcript if line.startswith("customer: ")]
        sim = as_saved(state.messages + [UserMessage(role="user", content=utterances[-1])], utterances)
        found = deliver(sim, pipelines(), self.left_out)
        new = [d for d in sorted(found["procedure"]) if d not in state.delivered and d in pipelines().docs]
        state.delivered.extend(new)
        state.record = {"new": new, "procedure": sorted(found["procedure"]), "steps": found["steps"],
                        "cost": found["cost"], "billed": found["billed"], "seconds": time.perf_counter() - start}
        if new:
            block = "\n\n".join(part for part in (block, render(new, pipelines().docs)) if part)
        return block, event

    def generate_next_message(self, message, state: DeliveryState):
        reply, state = super().generate_next_message(message, state)
        if state.record is not None:
            reply.raw_data = {**(reply.raw_data or {}), "delivery": state.record}
            state.record = None
        return reply, state


def create(tools, domain_policy, **kwargs):
    plans = plan_agents.store(os.environ.get(plan_agents.ENV) or str(plan_cache.PLAN_CACHE_DIR), "plans.json")
    task = kwargs.get("task")
    train = set(json.loads(strata.SPLIT_PATH.read_text())["train"])
    left_out = task.id if task is not None and task.id in train else ""
    return DeliveryAgent(tools=tools, domain_policy=domain_policy, llm=kwargs.get("llm"), llm_args=kwargs.get("llm_args"), plans=plans, left_out=left_out)


def main() -> None:
    from tau2 import cli
    from tau2.registry import registry

    registry.register_agent_factory(create, "delivery_procedure_agent")
    pipelines()  # fail before any conversation if an artifact is missing or a prompt changed
    sys.argv = ["tau2"] + sys.argv[1:]
    cli.main()


if __name__ == "__main__":
    main()
