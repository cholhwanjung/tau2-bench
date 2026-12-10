"""The agent that repeats graded-correct records (PLAN 24.15, the wider graph): arm BR.

  record_agent  Arm A2's agent (plan_agents.PlanCacheAgent) with the record graph in front of it. Code decides
                what happens at each step; the agent's model is called only where no record applies.
    - The model verifies the customer itself, but the time in a verification it logs is set by code to the time
      tool's answer (the agent asks the tool itself if nobody has yet): the model often makes a time up, and a
      conversation with a made-up time fails whatever else it does. Right after its first successful verification the agent takes the
      snapshot: the look-ups of record_graph.SNAPSHOT for that customer. They go to the environment as agent
      calls; the model does not see them. (customer, snapshot) is the key.
    - At a customer message, and right after the snapshot, the records under the key are compared with the
      conversation so far, the most alike first (record_graph.ALIGN: SAME, NOT_YET or DIFFERENT; one small model
      call per record tried). Before any verification the records of conversations that verified nobody are
      tried, at the first OPEN_TRIES customer messages.
    - SAME: the record's next turn is repeated: its calls that the conversation has not made yet, one at a time,
      then its reply, word for word. The model is not called. The calls and the reply go into the model's
      history as if it had made them.
    - NOT_YET: the model answers as in A2 and the record waits. DIFFERENT, a repeated call that fails, or a
      customer who goes on after the record's end: the record is left and the model goes on alone.

The agent does not read the task. It reads the graph from the file in TAU2_RECORD_GRAPH (none: an empty graph, so
the arm is A2 plus the snapshot) and the plan cache from TAU2_PLAN_CACHE as A2 does. Every message it sends carries
raw_data["record_graph"]: the key, the record being repeated, how far, whether it was repeated to its end, and the
verdicts so far. record_graph.feedback reads the last one. Registered by record_run.py, not by tau2's registry.
"""
from __future__ import annotations

import copy
import json
import os
from collections import Counter
from functools import lru_cache
from pathlib import Path

from experiments.tau_knowledge import procedure_graph as pg
from experiments.tau_knowledge import record_graph as rg
from experiments.tau_knowledge.models import CACHE_POINTS, resolve
from experiments.tau_knowledge.plan_agents import ENV as PLAN_ENV
from experiments.tau_knowledge.plan_agents import PlanCacheAgent, store
from experiments.tau_knowledge.plan_cache import PLAN_CACHE_DIR
from tau2.data_model.message import AssistantMessage, MultiToolMessage, SystemMessage, ToolCall, ToolMessage, UserMessage
from tau2.utils.llm_utils import generate
from tau2.utils.utils import get_now

ENV = "TAU2_RECORD_GRAPH"
CANDIDATES = 3  # records tried at one point of a conversation, the most alike first
OPEN_TRIES = 2  # customer messages at which records without a verification are tried
NOW = "The current time is "  # how the time tool's answer begins
ALIGN_MODEL, _ALIGN_ARGS = resolve("haiku55", "low")
ALIGN_ARGS = {**_ALIGN_ARGS, "max_tokens": 4000, "cache_control_injection_points": CACHE_POINTS[:1]}


class Aligner:
    """(record, point, conversation so far) -> SAME, NOT_YET or DIFFERENT, with one model call."""

    def __call__(self, one: dict, point: int, lines: list[str]) -> tuple[str, AssistantMessage]:
        messages = [SystemMessage(role="system", content=rg.ALIGN), UserMessage(role="user", content=rg.align_request(one, point, lines))]
        reply = generate(model=ALIGN_MODEL, messages=messages, call_name="record_align", **copy.deepcopy(ALIGN_ARGS))
        return rg.verdict(reply.content), reply


def answers(message) -> list[ToolMessage]:
    return list(message.tool_messages) if isinstance(message, MultiToolMessage) else [message]


def made(messages: list) -> Counter:
    """The agent's calls that did something, as record_graph counts calls."""
    answered = {m.id: m.content or "" for m in messages if isinstance(m, ToolMessage)}
    return Counter(rg.call_key(call.name, call.arguments) for m in messages if isinstance(m, AssistantMessage) for call in m.tool_calls or []
                   if call.id in answered and not answered[call.id].startswith(pg.FAILED))


def verified(messages: list) -> str | None:
    """The customer of the agent's first successful verification."""
    answered = {m.id: m.content or "" for m in messages if isinstance(m, ToolMessage)}
    return next((call.arguments.get("user_id") for m in messages if isinstance(m, AssistantMessage) for call in m.tool_calls or []
                 if call.name == "log_verification" and call.id in answered and not answered[call.id].startswith(pg.FAILED)), None)


class RecordAgent(PlanCacheAgent):
    def __init__(self, tools, domain_policy, llm, llm_args=None, *, plans: dict, graph: dict, resolver=None, align=None):
        super().__init__(tools=tools, domain_policy=domain_policy, llm=llm, llm_args=llm_args, plans=plans, resolver=resolver)
        self.graph, self.align = graph, align or Aligner()
        self.customer: str | None = None
        self.snapshot: str | None = None
        self.bound: dict | None = None  # the record being repeated
        self.point = -1  # its last turn that was repeated
        self.left = not graph["records"]  # no record is tried (any more)
        self.open_tries = OPEN_TRIES
        self.ruled_out: set[str] = set()  # records the conversation was found to differ from
        self.waits: str | None = None  # what the engine's call in the environment is: "snapshot", "repeat" or "time"
        self.now: str | None = None  # the time tool's answer, once anybody asked
        self.held: AssistantMessage | None = None  # the model's message that waits for the time
        self.stamped = 0  # verification times that code changed
        self.todo: list[dict] = []  # the calls of the turn being repeated that are still to make
        self.verdicts: list[list] = []
        self.calls = 0
        self.unbilled = 0.0  # the cost of the align calls: carried by the next message (tau2 counts a conversation only if every message has a cost)

    # --- what goes out ---------------------------------------------------------------------------
    def out(self, reply: AssistantMessage, state):
        reply.cost, self.unbilled = (reply.cost or 0.0) + self.unbilled, 0.0
        done = self.bound is not None and not self.todo and all(not turn["calls"] and not turn["reply"] for turn in self.bound["turns"][self.point + 1:])
        reply.raw_data = {**(reply.raw_data or {}), "record_graph": {
            "customer": self.customer, "snapshot": self.snapshot, "record": self.bound and self.bound["source"], "point": self.point,
            "completed": done, "left": self.left, "verdicts": list(self.verdicts), "stamped": self.stamped}}
        return reply, state

    def clock(self, reply: AssistantMessage, state):
        """The model's message goes out with the tool's time in the verifications it logs; the tool is asked first if need be."""
        logs = [call for call in reply.tool_calls or [] if call.name == "log_verification"]
        if logs and self.now is None:
            state.messages.remove(reply)
            self.held, self.waits = reply, "time"
            ask = AssistantMessage(role="assistant", content=None, tool_calls=[self.call("get_current_time", {})])
            state.messages.append(ask)
            return self.out(ask, state)
        for call in logs:
            self.stamped += call.arguments.get("time_verified") != self.now
            call.arguments["time_verified"] = self.now
        return self.out(reply, state)

    def call(self, name: str, arguments: dict) -> ToolCall:
        self.calls += 1
        return ToolCall(id=f"record_{self.calls}", name=name, arguments=arguments)

    def think(self, state):
        """The model's next message on the history as it is: nothing new came in for it."""
        reply = generate(model=self.llm, tools=self.tools, messages=state.system_messages + state.messages, call_name="agent_response", **self.llm_args)
        state.messages.append(reply)
        if reply.has_text_content():
            state.transcript.append(f"agent: {reply.content}")
        return self.clock(reply, state)

    # --- one step --------------------------------------------------------------------------------
    def generate_next_message(self, message, state):
        if not isinstance(message, UserMessage):
            told = [answer.content for answer in answers(message) if (answer.content or "").startswith(NOW)]
            self.now = told[-1][len(NOW):].rstrip(".") if told else self.now
        if self.waits == "time":
            state.messages.extend(answers(message))
            reply, self.held, self.waits = self.held, None, None
            reply.timestamp = get_now()  # tau2 orders a conversation by its messages' times: the held one goes out now, after the time call
            state.messages.append(reply)
            return self.clock(reply, state)
        if self.waits == "snapshot":
            self.waits, self.snapshot = None, rg.digest([answer.content or "" for answer in answers(message)])
            return self.repeat(state) if self.decide(state.transcript) else self.think(state)
        if self.waits == "repeat":
            state.messages.extend(answers(message))
            if (answers(message)[0].content or "").startswith(pg.FAILED):  # the record does not hold here
                self.waits, self.todo, self.left = None, [], True
                return self.think(state)
            return self.proceed(state)
        if isinstance(message, UserMessage) and message.has_text_content():
            line = f"customer: {message.content}"
            if self.decide([*state.transcript, line]):
                state.messages.append(message)
                state.transcript.append(line)
                return self.repeat(state)
        elif self.customer is None and not isinstance(message, UserMessage):
            self.customer = verified([*state.messages, *answers(message)])
            if self.customer is not None:  # the model's own verification was just answered: take the snapshot before it goes on
                state.messages.extend(answers(message))
                self.waits = "snapshot"
                return self.out(AssistantMessage(role="assistant", content=None, tool_calls=[self.call(name, {"user_id": self.customer}) for name in rg.SNAPSHOT]), state)
        reply, state = super().generate_next_message(message, state)
        return self.clock(reply, state)

    # --- the graph -------------------------------------------------------------------------------
    def ask(self, one: dict, point: int, lines: list[str]) -> str:
        found, reply = self.align(one, point, lines)
        self.unbilled += reply.cost or 0.0
        self.verdicts.append([one["source"], point, found])
        return found

    def decide(self, lines: list[str]) -> bool:
        """Whether a record's next turn is repeated now. Binds a record, or leaves it, on the way."""
        if self.left:
            return False
        if self.bound is not None:
            turns = self.bound["turns"][self.point + 1:]
            if not turns or (not turns[0]["calls"] and not turns[0]["reply"]):  # the customer goes on where the recorded one had ended
                self.left = True
                return False
            found = self.ask(self.bound, self.point + 1, lines)
            self.left = found == "DIFFERENT"
            return found == "SAME"
        if self.customer is None:
            if not self.open_tries:
                return False
            self.open_tries -= 1
        said = " ".join(line.removeprefix("customer: ") for line in lines if line.startswith("customer: "))
        open_ones = [one for one in rg.candidates(self.graph, self.customer, self.snapshot, said) if one["source"] not in self.ruled_out]
        for one in open_ones[:CANDIDATES]:
            start = one["verified_at"] or 0
            found = self.ask(one, start, lines)
            if found == "SAME":
                self.bound, self.point = one, start - 1
                return True
            if found == "DIFFERENT":
                self.ruled_out.add(one["source"])
        if all(one["source"] in self.ruled_out for one in open_ones):  # no record under the key is left to try
            if self.customer is None:
                self.open_tries = 0
            else:
                self.left = True
        return False

    def repeat(self, state):
        self.todo = rg.waiting(self.bound, self.point + 1, made(state.messages))
        return self.proceed(state)

    def proceed(self, state):
        """The next call of the turn being repeated, or, after the last, its reply."""
        if self.todo:
            call = self.todo.pop(0)
            self.waits = "repeat"
            reply = AssistantMessage(role="assistant", content=None, tool_calls=[self.call(call["name"], call["arguments"])])
            state.messages.append(reply)
            return self.out(reply, state)
        self.waits, self.point = None, self.point + 1
        said = self.bound["turns"][self.point]["reply"]
        if said is None:  # the recorded conversation ended on these calls
            return self.think(state)
        reply = AssistantMessage(role="assistant", content=said)
        state.messages.append(reply)
        state.transcript.append(f"agent: {said}")
        return self.out(reply, state)


@lru_cache(maxsize=None)
def graph_at(path: str) -> dict:
    return json.loads(Path(path).read_text()) if path else {"records": []}


def create_record_agent(tools, domain_policy, **kwargs):
    """Factory for arm BR. The task that tau2 passes along is not read."""
    plans = store(os.environ.get(PLAN_ENV) or str(PLAN_CACHE_DIR), "plans.json")
    return RecordAgent(tools=tools, domain_policy=domain_policy, llm=kwargs.get("llm"), llm_args=kwargs.get("llm_args"), plans=plans,
                       graph=graph_at(os.environ.get(ENV) or ""))
