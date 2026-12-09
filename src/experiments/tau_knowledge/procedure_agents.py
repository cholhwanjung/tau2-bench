"""Agents of the live procedure-engine arms on banking_knowledge (PLAN 24.15, stage 2).

  procedure_engine_agent  arm BX. Arm A2's agent (plan_agents.PlanCacheAgent: the resolver and the fragments it
                          shows) with one more tool per promoted entry. When the model calls one, the engine runs
                          the entry: verify first, with the values of the agent's own verification, then the
                          entry with the slots the model passed. Each call the engine makes goes to the
                          environment as an agent tool call, as if the agent had made it; the model does not see
                          them one by one. When the entry ends, stops or reaches a step the customer must take,
                          the model gets one tool answer that lists what the engine did and what is left, and
                          the conversation goes on as in A2.
  procedure_text_agent    arm BT. The same tools, answered with the entry written out (its slots filled in) for
                          the model to carry out itself. BT against BX is the same content as advice or as
                          execution; A2 (B0) against BT is the content itself.

Neither reads the task. Both read the entries from the file in TAU2_PROCEDURE_GRAPHS, which
`python -m experiments.tau_knowledge.procedure_agents graphs COMPILE_DIR OUT_FILE [--earlier DIR]` writes
(verify, the promoted entries and, for the tools, each entry's procedure name and trigger), and the plan cache
from TAU2_PLAN_CACHE as A2 does. Each engine call carries raw_data["procedure_engine"] (the entry and the call's
place); each procedure tool answer is kept in the agent's history only, and its record (entry, slots, how it
ended, the calls) goes into the raw_data of the agent message that follows it.

These agents are registered by procedure_run.py, not by tau2's registry (PLAN 24.15: this thread leaves the
shared files alone).
"""
from __future__ import annotations

import argparse
import json
import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

from experiments.tau_knowledge import procedure_graph as pg
from experiments.tau_knowledge.plan_agents import ENV as PLAN_ENV
from experiments.tau_knowledge.plan_agents import PlanCacheAgent, store
from experiments.tau_knowledge.plan_cache import PLAN_CACHE_DIR
from tau2.agent.llm_agent import LLMAgent
from tau2.data_model.message import AssistantMessage, MultiToolMessage, ToolCall, ToolMessage
from tau2.environment.tool import BaseTool

ENV = "TAU2_PROCEDURE_GRAPHS"
REUSED = ("get_user_information_by_name", "get_current_time")  # look-ups of verify that the agent has made before
SHOWN = 1500  # characters of a tool's answer the model is shown in the engine's report
NOTE = ("A deterministic procedure engine carries this procedure out with the bank's rules: it looks the records up, opens the tools it needs and makes "
        "the changes, then tells you what it did. Use it instead of making this procedure's calls yourself: it applies the bank's rules (which records, "
        "which amounts, what is allowed) that are easy to get wrong by hand. Call it once the customer has asked "
        "for this and told you the values below, and after the customer's identity is verified (log_verification).")
TEXT_NOTE = ("This returns the bank's procedure written as a program over the bank's tools, with the values you pass filled in, for you to carry "
             "out yourself. Call it once the customer has asked for this and told you the values below, and after the customer's identity is "
             "verified (log_verification).")


class ProcedureTool(BaseTool):
    """A tool the model sees for one entry. The agent answers it; the environment never receives it."""

    entry: str
    description: str
    slots: dict

    @property
    def openai_schema(self) -> dict[str, Any]:
        return {"type": "function", "function": {"name": self.name, "description": self.description, "parameters": {
            "type": "object", "properties": {slot: {"description": about} for slot, about in self.slots.items()}, "required": list(self.slots)}}}

    def _call(self, *args, **kwargs):
        raise RuntimeError("a procedure tool is answered by the agent")


def tool_name(entry_name: str, taken: set[str]) -> str:
    base = "procedure_" + re.sub(r"[^a-z0-9]+", "_", entry_name.lower()).strip("_")
    name, n = base[:60], 2
    while name in taken:
        name, n = f"{base[:57]}_{n}", n + 1
    taken.add(name)
    return name


def procedure_tools(graphs: dict, note: str) -> list[ProcedureTool]:
    taken: set[str] = set()
    return [ProcedureTool(name=tool_name(about["name"], taken), entry=pid, slots=graphs["entries"][pid].get("slots") or {},
                          description=f"{about['name']}. When it applies: {' '.join(about['trigger'].split())}\n\n{note}")
            for pid, about in graphs["catalogue"].items()]


def answered(message) -> str:
    if isinstance(message, MultiToolMessage):
        return message.tool_messages[0].content or ""
    return message.content or ""


def own_verification(messages: list) -> tuple[dict, str] | None:
    """The arguments and the answer of the agent's last successful log_verification call, if any."""
    found, calls = None, {}
    for m in messages:
        if isinstance(m, AssistantMessage):
            calls.update({call.id: call for call in m.tool_calls or [] if call.name == "log_verification"})
        for answer in (m.tool_messages if isinstance(m, MultiToolMessage) else [m] if isinstance(m, ToolMessage) else []):
            if answer.id in calls and not (answer.content or "").startswith(pg.FAILED):
                found = (calls[answer.id].arguments, answer.content or "")
    return found


def earlier_answers(messages: list) -> dict[tuple[str, str], str]:
    """The answers the agent already got, by tool and arguments: the engine's verify takes them instead of asking again."""
    calls, found = {}, {}
    for m in messages:
        if isinstance(m, AssistantMessage):
            calls.update({call.id: call for call in m.tool_calls or [] if call.name in REUSED})
        for answer in (m.tool_messages if isinstance(m, MultiToolMessage) else [m] if isinstance(m, ToolMessage) else []):
            if answer.id in calls and not (answer.content or "").startswith(pg.FAILED):
                found[(calls[answer.id].name, json.dumps(calls[answer.id].arguments, sort_keys=True))] = answer.content or ""
    return found


def opened(messages: list) -> set[tuple[str, str]]:
    """The tools the agent opened itself, as the engine keeps them."""
    keys = {opener: (actor, key) for actor, (opener, key) in pg.OPENERS.items()}
    return {(keys[call.name][0], call.arguments.get(keys[call.name][1])) for m in messages if isinstance(m, AssistantMessage)
            for call in m.tool_calls or [] if call.name in keys}


def shown(text: str) -> str:
    return text if len(text) <= SHOWN else text[:SHOWN] + f"\n[... {len(text) - SHOWN} more characters]"


class ProcedureAgent(PlanCacheAgent):
    """A2 with the procedure tools. execute: run the entry (BX); otherwise answer with the entry as text (BT)."""

    def __init__(self, tools, domain_policy, llm, llm_args=None, *, plans: dict, graphs: dict, execute: bool, resolver=None):
        self.procedures = procedure_tools(graphs, NOTE if execute else TEXT_NOTE)
        super().__init__(tools=[*tools, *self.procedures], domain_policy=domain_policy, llm=llm, llm_args=llm_args, plans=plans, resolver=resolver)
        self.graphs, self.execute = graphs, execute
        self.by_name = {tool.name: tool for tool in self.procedures}
        self.conversation = pg.Conversation(graphs, DISCOVERABLE)
        self.running: dict | None = None  # the entry the engine is running: its generator, the model's call and what was done
        self.engine_calls = 0
        self.records: list[dict] = []  # the procedure answers not yet put in a message's raw_data
        self.finished: set[tuple[str, str]] = set()  # (entry, slots) the engine carried out to the end
        self.unbilled = 0.0  # the cost of model replies that never go out (a procedure call is answered here): carried by the next message

    # --- the model's turn ------------------------------------------------------------------------
    def generate_next_message(self, message, state):
        if self.running is not None:
            return self.step(answered(message), state)
        reply, state = super().generate_next_message(message, state)
        return self.intercept(reply, state)

    def intercept(self, reply: AssistantMessage, state, depth: int = 0):
        """Answer a call of a procedure tool in the model's reply; any other reply goes out as it is."""
        mine = [call for call in reply.tool_calls or [] if call.name in self.by_name]
        if not mine or depth > 6:
            if self.records:
                reply.raw_data = {**(reply.raw_data or {}), "procedure_engine": self.records}
                self.records = []
            reply.cost = (reply.cost or 0.0) + self.unbilled
            self.unbilled = 0.0
            return reply, state
        self.unbilled += reply.cost or 0.0
        reply.tool_calls = mine[:1]  # one procedure at a time; the other calls of the reply are dropped from it
        call, tool = mine[0], self.by_name[mine[0].name]
        slots = {slot: call.arguments.get(slot) for slot in tool.slots}
        if not self.execute:
            return self.answer(call, state, self.as_text(tool, slots), {"entry": tool.entry, "slots": slots, "ended": "shown"}, depth)
        if (tool.entry, json.dumps(slots, sort_keys=True)) in self.finished:
            return self.answer(call, state, "Nothing was done: the engine already carried this procedure out with these values in this conversation (see its earlier answer).",
                               {"entry": tool.entry, "slots": slots, "ended": "repeat"}, depth)
        verification = own_verification(state.messages)
        if verification is None:
            return self.answer(call, state, "Nothing was done: verify the customer's identity first (log_verification), then call this again.",
                               {"entry": tool.entry, "slots": slots, "ended": "not verified"}, depth)
        self.conversation.opened |= opened(state.messages)
        arguments, verified_answer = verification
        verify = {"customer_name": arguments.get("name"), **{field: arguments.get(field) for field in ("date_of_birth", "email", "phone_number", "address")}}

        def program():
            if "verify" not in self.conversation.ran:
                yield from self.conversation.run("verify", verify)
            yield from self.conversation.run(tool.entry, slots)

        self.running = {"program": program(), "call": call, "tool": tool, "slots": slots, "done": [], "verified_answer": verified_answer, "depth": depth,
                        "earlier": earlier_answers(state.messages)}
        return self.advance(None, state)

    def answer(self, call: ToolCall, state, content: str, record: dict, depth: int):
        """Put the procedure tool's answer into the model's history and let the model go on."""
        self.records.append(record)
        reply, state = LLMAgent.generate_next_message(self, ToolMessage(id=call.id, role="tool", content=content, requestor="assistant"), state)
        return self.intercept(reply, state, depth + 1)

    # --- the engine's turn -----------------------------------------------------------------------
    def step(self, output: str, state):
        self.running["done"][-1]["answer"] = output
        return self.advance(output, state)

    def advance(self, output: str | None, state):
        """Take the engine to its next call that the environment must answer, or to its end."""
        running = self.running
        try:
            call = next(running["program"]) if output is None else running["program"].send(output)
            while True:
                if call.name == "log_verification":  # the agent logged it already: the engine takes that answer
                    call = running["program"].send(running["verified_answer"])
                    continue
                known = running["earlier"].get((call.name, json.dumps(call.arguments, sort_keys=True)))
                if known is not None:  # verify's look-up, answered before in this conversation
                    call = running["program"].send(known)
                    continue
                if call.actor == "customer" and call.name == pg.WRAPPERS["customer"][0]:
                    return self.finish(state, "customer", self.customer_calls(call))
                break
        except StopIteration:
            return self.finish(state, "done")
        except pg.Stopped as stop:
            return self.finish(state, "stopped", reason=str(stop))
        running["done"].append({"name": call.name, "arguments": call.arguments})
        self.engine_calls += 1
        cost, self.unbilled = self.unbilled, 0.0  # tau2 counts a conversation's cost only if every message has one
        return AssistantMessage(role="assistant", content=None, tool_calls=[ToolCall(id=f"engine_{self.engine_calls}", name=call.name, arguments=call.arguments)],
                                cost=cost, raw_data={"procedure_engine": {"entry": running["tool"].entry, "call": len(running["done"])}}), state

    def customer_calls(self, first: pg.Call) -> list[dict]:
        """The calls the customer has to make, as the engine would make them one after the other."""
        found, call = [], first
        try:
            while call is not None and call.actor == "customer" and call.name == pg.WRAPPERS["customer"][0]:
                found.append({"tool": call.arguments[pg.WRAPPERS["customer"][1]], "arguments": json.loads(call.arguments["arguments"])})
                call = self.running["program"].send("(the customer makes this call)")
        except (StopIteration, pg.Stopped):
            pass
        return found

    def finish(self, state, ended: str, customer: list[dict] | None = None, reason: str | None = None):
        running, self.running = self.running, None
        tool = running["tool"]
        lines = [f"- {done['name']}({json.dumps(done['arguments'])})\n  answer: {shown(done.get('answer', '(none)'))}" for done in running["done"]]
        report = "\n".join(lines) or "(no call)"
        if ended in ("done", "customer"):
            self.finished.add((tool.entry, json.dumps(running["slots"], sort_keys=True)))
        if ended == "done":
            content = f"The engine carried out '{tool.description.split('. When it applies')[0]}'. Its calls, in order:\n{report}\nTell the customer the outcome. Do not make these calls again."
        elif ended == "customer":
            steps = "\n".join(f"- {one['tool']}({json.dumps(one['arguments'])})" for one in customer)
            content = (f"The engine did its part of '{tool.description.split('. When it applies')[0]}'. Its calls, in order:\n{report}\n"
                       f"By the bank's rules, the rest is these {len(customer)} call(s), which the customer must make with the tool the engine gave them:\n{steps}\n"
                       "Ask the customer to make every one of them, with exactly these arguments: the engine worked them out from the bank's rules, so "
                       "do not add, drop or change any, even where your own reading differs.")
        else:
            content = (f"The engine stopped before it finished '{tool.description.split('. When it applies')[0]}': {reason}\nThe calls it made, in order:\n{report}\n"
                       "Nothing else was done. Go on with the procedure yourself by the policy, or ask the customer for what is missing.")
        record = {"entry": tool.entry, "slots": running["slots"], "ended": ended, "reason": reason, "calls": len(running["done"]), "customer": customer}
        return self.answer(running["call"], state, content, record, running["depth"])

    def as_text(self, tool: ProcedureTool, slots: dict) -> str:
        entries = self.graphs["entries"]
        return (f"The procedure '{tool.description.split('. When it applies')[0]}', written as a program over the bank's tools. Carry it out yourself, "
                f"in order, with these values:\n{json.dumps(slots)}\nIt needs the customer verified first, as in:\n{json.dumps(entries['verify']['nodes'])}\n"
                f"The procedure:\n{json.dumps(entries[tool.entry], indent=1)}\nA node with 'when' is done only if its condition holds; 'foreach' repeats it for "
                f"each item; 'set' works a value out; a node with actor 'customer' is a call the customer makes with a tool you give them.")


from experiments.tau_knowledge.procedure_replay import DISCOVERABLE  # noqa: E402  (after the classes: it imports the banking tools)


@lru_cache(maxsize=None)
def entries(path: str) -> dict:
    return json.loads(Path(path).read_text())


def create(tools, domain_policy, execute: bool, **kwargs):
    graphs = entries(os.environ[ENV])
    plans = store(os.environ.get(PLAN_ENV) or str(PLAN_CACHE_DIR), "plans.json")
    return ProcedureAgent(tools=tools, domain_policy=domain_policy, llm=kwargs.get("llm"), llm_args=kwargs.get("llm_args"), plans=plans, graphs=graphs, execute=execute)


def create_procedure_engine_agent(tools, domain_policy, **kwargs):
    return create(tools, domain_policy, True, **kwargs)


def create_procedure_text_agent(tools, domain_policy, **kwargs):
    return create(tools, domain_policy, False, **kwargs)


def main() -> None:
    from experiments.tau_knowledge import procedure_reach as reach

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    g = sub.add_parser("graphs", help="write verify, the promoted entries and their catalogue for the agents")
    g.add_argument("compile_dir")
    g.add_argument("out")
    g.add_argument("--earlier")
    g.add_argument("--changing-only", action="store_true", help="offer only the entries that change state (a look-up the agent makes itself)")
    args = ap.parse_args()
    cache = reach.load(args.compile_dir, args.earlier)
    procedures = cache.plans["procedures"]
    from experiments.tau_knowledge.plan_cache_analysis import mutates

    changing = lambda pid: any(mutates(node.get("tool", "")) and node.get("tool") != "log_verification" for node in cache.graphs["entries"][pid]["nodes"])
    catalogue = {pid: {"name": procedures[pid]["name"], "trigger": procedures[pid]["trigger"]} for pid in sorted(cache.graphs["entries"])
                 if pid != "verify" and (changing(pid) or not args.changing_only)}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"compile": args.compile_dir, "earlier": args.earlier, "changing_only": args.changing_only, "entries": cache.graphs["entries"], "catalogue": catalogue}, indent=1) + "\n")
    print(f"{len(catalogue)} entries -> {args.out}")


if __name__ == "__main__":
    main()
