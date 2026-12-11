"""What an agent that repeats stored turns is made of (PLAN 24.15): the base of the tree agent (tree_agents.py, arm BRT).

  RecordAgent  Arm A2's agent (plan_agents.PlanCacheAgent) with the parts of repeating a stored conversation that do
               not depend on how the conversation is chosen. tree_agents.TreeAgent decides which stored turn is
               repeated and when; the agent's model is called only where none is.
    - The model verifies the customer itself, but the time in a verification it logs is set by code to the time
      tool's answer (the agent asks the tool itself if nobody has yet): the model often makes a time up, and a
      conversation with a made-up time fails whatever else it does (clock).
    - A stored turn is repeated by code: its calls that the conversation has not made yet, one at a time, then its
      reply, word for word. The model is not called. The calls and the reply go into the model's history as if it
      had made them (proceed).
    - Whether a stored turn fits the live conversation is asked of a small model, one call per question (ask); the
      cost of those calls is carried by the agent's next message (out).

Every message the agent sends carries raw_data["record_graph"]: the key (the customer and the snapshot of the
customer's records), the stored conversation being repeated, how far, whether it was repeated to its end, and the
verdicts so far. record_graph.trace_of reads the last one.
"""
from __future__ import annotations

from collections import Counter

from experiments.tau_knowledge import record_graph as rg
from experiments.tau_knowledge.models import CACHE_POINTS, resolve
from experiments.tau_knowledge.plan_agents import PlanCacheAgent
from tau2.data_model.message import AssistantMessage, MultiToolMessage, ToolCall, ToolMessage
from tau2.utils.llm_utils import generate

OPEN_TRIES = 2  # customer messages at which stored conversations without a verification are tried
NOW = "The current time is "  # how the time tool's answer begins
ALIGN_MODEL, _ALIGN_ARGS = resolve("haiku55", "low")
ALIGN_ARGS = {**_ALIGN_ARGS, "max_tokens": 4000, "cache_control_injection_points": CACHE_POINTS[:1]}


def answers(message) -> list[ToolMessage]:
    return list(message.tool_messages) if isinstance(message, MultiToolMessage) else [message]


def made(messages: list) -> Counter:
    """The agent's calls that did something, as record_graph counts calls."""
    answered = {m.id: m.content or "" for m in messages if isinstance(m, ToolMessage)}
    return Counter(rg.call_key(call.name, call.arguments) for m in messages if isinstance(m, AssistantMessage) for call in m.tool_calls or []
                   if call.id in answered and not answered[call.id].startswith(rg.FAILED))


def verified(messages: list) -> str | None:
    """The customer of the agent's first successful verification."""
    answered = {m.id: m.content or "" for m in messages if isinstance(m, ToolMessage)}
    return next((call.arguments.get("user_id") for m in messages if isinstance(m, AssistantMessage) for call in m.tool_calls or []
                 if call.name == "log_verification" and call.id in answered and not answered[call.id].startswith(rg.FAILED)), None)


class RecordAgent(PlanCacheAgent):
    def __init__(self, tools, domain_policy, llm, llm_args=None, *, plans: dict, align, resolver=None):
        super().__init__(tools=tools, domain_policy=domain_policy, llm=llm, llm_args=llm_args, plans=plans, resolver=resolver)
        self.align = align  # (stored conversation, turn, conversation so far) -> (verdict, the model's reply)
        self.customer: str | None = None
        self.snapshot: str | None = None
        self.bound: dict | None = None  # the stored conversation being repeated
        self.point = -1  # its last turn that was repeated
        self.left = False  # nothing is tried (any more)
        self.open_tries = OPEN_TRIES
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

    # --- repeating a stored turn -------------------------------------------------------------------
    def ask(self, one: dict, point: int, lines: list[str]) -> str:
        found, reply = self.align(one, point, lines)
        self.unbilled += reply.cost or 0.0
        self.verdicts.append([one["source"], point, found])
        return found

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
