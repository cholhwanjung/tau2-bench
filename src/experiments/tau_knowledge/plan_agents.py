"""Agents of the plan-cache arms on banking_knowledge (PLAN-banking-ontology-plan-cache.md §5.4, §5.5).

  plan_cache_agent   arm A2. At each of the first four customer utterances a resolver (one call of the small
                     model, thinking off) names the procedures the conversation involves so far. Fragments
                     the cache holds for them, and that were not shown yet, are appended to that utterance in
                     the agent's own history. The customer never sees them. A miss adds nothing, and the agent
                     then acts as in arm A1. History only grows, so the cached prompt prefix stays valid.
                     The common steps come with the first fragment shown; with a cache built with the switch
                     common_steps_always (plan_cache.SWITCHES) they come at the first utterance, hit or miss.
  raw_replay_agent   control R1. At the first customer utterance the passing train conversation whose first
                     utterance is the most similar (embedding) is appended the same way, values included.

Both load their store from the directory in TAU2_PLAN_CACHE (default: plan_cache.PLAN_CACHE_DIR), which
`plan_cache build` writes. Neither reads the task. Each look-up is recorded in the raw_data of the assistant
message that follows it, under "plan_cache": what was resolved, the hit kind, what was shown, and the cost and
time of the extra call. plan_cache_analysis.py adds them to the agent's cost and latency.

usage (billed: up to four resolver calls per conversation of the given runs):
  uv run python -m experiments.tau_knowledge.plan_agents resolve RESULTS.json [--dir DIR] [--out FILE]
replays the saved conversations of train runs through the resolver and reports its precision and recall
against the procedures the task's gold tools belong to. The resolver's prompt is tuned on train runs only.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

from experiments.tau_knowledge import plan_cache
from experiments.tau_knowledge.models import CACHE_POINTS, resolve
from experiments.tau_knowledge.ontology_retrieval import one_line
from tau2.agent.llm_agent import LLMAgent, LLMAgentState
from tau2.data_model.message import AssistantMessage, SystemMessage, UserMessage
from tau2.user.user_simulator_base import OUT_OF_SCOPE, STOP, TRANSFER
from tau2.utils.llm_utils import generate

ENV = "TAU2_PLAN_CACHE"
RESOLVER_MODEL, _RESOLVER_ARGS = resolve("haiku55", "none")
# The answer is a short list. Only the system prompt, which is the same for every call, is marked for caching.
RESOLVER_ARGS = {**_RESOLVER_ARGS, "max_tokens": 300, "cache_control_injection_points": CACHE_POINTS[:1]}
# The resolver is called at the first RESOLVER_TURNS customer utterances only. On the train conversations of
# 2026-12-02 the later calls took about half of the resolver's time and three quarters of its cost, and raised
# the share of an unseen task's procedures that get a fragment from 0.455 to 0.475.
RESOLVER_TURNS = 4
RESOLVER_SYSTEM = """You map a bank's customer-service conversation to the bank's procedures.

Each line of <procedures> is one procedure: an id, its name, and when it applies.
Read the conversation and decide which procedures the agent has to carry out for what this customer has asked for so far.
- Include every procedure the request needs: the main one and any that the conversation shows must come with it.
- Leave out procedures the conversation gives no evidence for. If the customer has not said yet what they need, the answer is empty.
- Answer with a JSON array of ids and nothing else, for example ["P007", "P031"] or [].

<procedures>
{procedures}
</procedures>"""


class Resolver:
    """Conversation so far -> procedure ids, with one model call."""

    def __init__(self, plans: dict):
        self.ids = {f"P{n:03d}": pid for n, pid in enumerate(sorted(plans["procedures"]), 1)}
        lines = [f"{short} | {plans['procedures'][pid]['name']} | {one_line(plans['procedures'][pid]['trigger'])}" for short, pid in self.ids.items()]
        self.system = RESOLVER_SYSTEM.format(procedures="\n".join(lines))

    def __call__(self, transcript: list[str]) -> tuple[list[str], AssistantMessage]:
        messages = [
            SystemMessage(role="system", content=self.system),
            UserMessage(role="user", content="<conversation>\n" + "\n".join(transcript) + "\n</conversation>"),
        ]
        reply = generate(model=RESOLVER_MODEL, messages=messages, call_name="plan_resolver", **copy.deepcopy(RESOLVER_ARGS))
        return self.parse(reply.content), reply

    def parse(self, text: str | None) -> list[str]:
        """The ids in the last JSON array of the reply. A reply without an array resolves nothing.

        About one reply in eleven explains itself before the array (train conversations, 2026-12-02), and the
        explanation also names the procedures it rules out.
        """
        arrays = re.findall(r"\[[^\[\]]*\]", text or "")
        found = [self.ids[short] for short in re.findall(r"P\d{3}", arrays[-1] if arrays else "") if short in self.ids]
        return list(dict.fromkeys(found))


def call_record(reply: AssistantMessage) -> dict:
    usage = (reply.raw_data or {}).get("usage") or {}
    return {
        "cost": reply.cost or 0.0,
        "seconds": reply.generation_time_seconds or 0.0,
        "prompt_tokens": usage.get("prompt_tokens", 0),
        "completion_tokens": usage.get("completion_tokens", 0),
        "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0) or 0,
    }


class PlanState(LLMAgentState):
    transcript: list[str] = []  # what the customer and the agent said, without tool calls and appended blocks
    shown: list[str] = []  # what was appended so far


class AppendingAgent(LLMAgent):
    """An LLMAgent that may append a block to a customer utterance in its own history before it answers."""

    def consult(self, state: PlanState) -> tuple[str | None, dict | None]:
        """The block to append to the utterance that was just added to state.transcript, and the record of the look-up.

        (None, None) when no look-up is made at this utterance.
        """
        raise NotImplementedError

    def get_init_state(self, message_history=None) -> PlanState:
        state = super().get_init_state(message_history)
        said = [f"agent: {m.content}" for m in state.messages if isinstance(m, AssistantMessage) and m.has_text_content()]
        return PlanState(system_messages=state.system_messages, messages=state.messages, transcript=said)

    def generate_next_message(self, message, state: PlanState):
        event = None
        if isinstance(message, UserMessage) and message.has_text_content():
            state.transcript.append(f"customer: {message.content}")
            block, event = self.consult(state)
            if block:
                message = message.model_copy(update={"content": f"{message.content}\n\n{block}"})
        reply, state = super().generate_next_message(message, state)
        if reply.has_text_content():
            state.transcript.append(f"agent: {reply.content}")
        if event:
            reply.raw_data = {**(reply.raw_data or {}), "plan_cache": event}
        return reply, state


class PlanCacheAgent(AppendingAgent):
    def __init__(self, tools, domain_policy, llm, llm_args=None, *, plans: dict, resolver=None):
        super().__init__(tools=tools, domain_policy=domain_policy, llm=llm, llm_args=llm_args)
        self.plans = plans
        self.resolver = resolver or Resolver(plans)

    def consult(self, state: PlanState) -> tuple[str | None, dict | None]:
        if sum(line.startswith("customer: ") for line in state.transcript) > RESOLVER_TURNS:
            return None, None
        resolved, reply = self.resolver(state.transcript)
        hits, kind = plan_cache.lookup(self.plans, resolved)
        new = [pid for pid in hits if pid not in state.shown]
        if "common_steps_always" in self.plans["meta"].get("switches", ()):  # cache v2: the common steps at the first utterance
            first = sum(line.startswith("customer: ") for line in state.transcript) == 1
            common = first and bool(self.plans["common"]["steps"])
            block = plan_cache.render(self.plans, new, common=common) if new or common else None
            state.shown.extend(new)
            return block, {"resolved": resolved, "hit": kind, "shown": new, "common": common, **call_record(reply)}
        block = plan_cache.render(self.plans, new, common=not state.shown) if new else None
        state.shown.extend(new)
        return block, {"resolved": resolved, "hit": kind, "shown": new, **call_record(reply)}


class RawReplayAgent(AppendingAgent):
    def __init__(self, tools, domain_policy, llm, llm_args=None, *, replay: dict, embed=plan_cache.embed):
        super().__init__(tools=tools, domain_policy=domain_policy, llm=llm, llm_args=llm_args)
        self.replay = replay
        self.embed = embed

    def consult(self, state: PlanState) -> tuple[str | None, dict | None]:
        if state.shown:
            return None, None
        start = time.perf_counter()
        utterance = state.transcript[-1].removeprefix("customer: ")
        record = plan_cache.nearest(self.replay, self.embed([utterance])[0])
        source = f"{record['task']}/{record['trial']}"
        state.shown.append(source)
        # The embedding call's cost is not recorded: one short utterance, well under $0.00001.
        return plan_cache.render_record(record), {"replayed": source, "cost": 0.0, "seconds": time.perf_counter() - start}


@lru_cache(maxsize=None)
def store(directory: str, name: str) -> dict:
    return plan_cache.load(directory, name)


def create_plan_cache_agent(tools, domain_policy, **kwargs):
    """Factory for arm A2. The task that tau2 passes along is not read."""
    plans = store(os.environ.get(ENV) or str(plan_cache.PLAN_CACHE_DIR), "plans.json")
    return PlanCacheAgent(tools=tools, domain_policy=domain_policy, llm=kwargs.get("llm"), llm_args=kwargs.get("llm_args"), plans=plans)


def create_raw_replay_agent(tools, domain_policy, **kwargs):
    """Factory for control arm R1. The task that tau2 passes along is not read."""
    replay = store(os.environ.get(ENV) or str(plan_cache.PLAN_CACHE_DIR), "replay.json")
    if not all("embedding" in record for record in replay["runs"]):
        raise ValueError("replay.json has no embeddings: run 'python -m experiments.tau_knowledge.plan_cache embed' first")
    return RawReplayAgent(tools=tools, domain_policy=domain_policy, llm=kwargs.get("llm"), llm_args=kwargs.get("llm_args"), replay=replay)


# --- the resolver on saved train conversations --------------------------------------------------------

def replay_resolver(sim: dict, resolver) -> dict:
    """Run the resolver on a saved conversation at the customer utterances where arm A2 calls it: the first four.

    The customer's closing message ends the conversation before the agent receives it, so it gets no call.
    """
    transcript, resolved, calls = [], [], []
    for m in sim["messages"]:
        if not m.get("content") or m["role"] not in ("user", "assistant"):
            continue
        if m["role"] == "user" and any(token in m["content"] for token in (STOP, TRANSFER, OUT_OF_SCOPE)):
            break
        transcript.append(f"{'customer' if m['role'] == 'user' else 'agent'}: {m['content']}")
        if m["role"] == "user":
            ids, reply = resolver(transcript)
            resolved.append(ids)
            calls.append({**call_record(reply), "text": reply.content})
            if len(calls) == RESOLVER_TURNS:
                break
    return {"task": sim["task_id"], "trial": sim.get("trial", 0), "resolved": resolved, "calls": calls}


def main() -> None:
    from experiments.tau_knowledge.plan_cache_analysis import gold_keys, mean, resolver_scores

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    r = sub.add_parser("resolve", help="billed: the resolver on the saved conversations of train runs")
    r.add_argument("results", help="results.json of train runs")
    r.add_argument("--dir", default=str(plan_cache.PLAN_CACHE_DIR))
    r.add_argument("--out", help="write the per-conversation answers to this file")
    r.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    results = json.loads(Path(args.results).read_text())
    train = set(json.loads(plan_cache.SPLIT_PATH.read_text())["train"])
    outside = sorted({s["task_id"] for s in results["simulations"]} - train)
    if outside:
        raise SystemExit(f"the resolver is tuned on train runs only; this file has {', '.join(outside)}")
    plans = plan_cache.load(args.dir, "plans.json")
    tasks = {t["id"]: t for t in results["tasks"]}
    resolver = Resolver(plans)
    with ThreadPoolExecutor(args.workers) as pool:
        rows = list(pool.map(lambda sim: replay_resolver(sim, resolver), results["simulations"]))
    for row in rows:
        final = set(row["resolved"][-1]) if row["resolved"] else set()
        union = {pid for ids in row["resolved"] for pid in ids}
        keys = gold_keys(tasks[row["task"]], plans["procedures"])
        row["precision"], row["recall"] = resolver_scores(union, keys, plans["procedures"])
        row["final_precision"], row["final_recall"] = resolver_scores(final, keys, plans["procedures"])
        row["hit"] = plan_cache.lookup(plans, sorted(union))[1]
    score = lambda name: mean(row[name] for row in rows if row[name] is not None)
    calls = [call for row in rows for call in row["calls"]]
    total = lambda name: sum(call[name] for call in calls)
    print(f"conversations {len(rows)}, resolver calls {len(calls)}, cost ${total('cost'):.3f} (${total('cost') / len(rows):.4f} per conversation), "
          f"{total('seconds') / len(calls):.2f} s per call, {total('cached_tokens') / total('prompt_tokens'):.1%} of prompt tokens read from the cache")
    print(f"over the calls of a conversation: precision {score('precision'):.3f}, recall {score('recall'):.3f}")
    print(f"at the last call: precision {score('final_precision'):.3f}, recall {score('final_recall'):.3f}")
    print("hit kind:", {kind: sum(r["hit"] == kind for r in rows) for kind in ("all", "some", "none")})
    if args.out:
        Path(args.out).write_text(json.dumps(rows, indent=1) + "\n")


if __name__ == "__main__":
    main()
