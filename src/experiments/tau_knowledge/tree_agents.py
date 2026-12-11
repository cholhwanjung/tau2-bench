"""The agent that repeats a request's passed trajectory from the trajectory tree (PLAN 24.15, 2026-12-11): arm BRT.

  tree_agent  Arm A2's agent (plan_agents.PlanCacheAgent) with the trajectory tree in front of it. Code decides
              what happens at each step; the agent's model is called only where no stored path applies. The time
              of a verification and the way a turn is repeated are record_agents.RecordAgent's. Right after its
              first successful verification the agent takes the snapshot: the look-ups of record_graph.SNAPSHOT
              for that customer. They go to the environment as agent calls; the model does not see them.
              (customer, snapshot) is the key. How it is decided what to repeat:
    - The state is (key, the calls made so far that changed something for the customer). At every customer
      message, and right after the snapshot, the node of that state is read off the stored paths
      (trajectory_tree.children). The agent is never bound to one conversation for good: where it is on the
      tree follows from the calls alone, whoever made them, and a tool the model opened or a look-up it made on
      the way does not take the conversation off the tree.
    - Only passed paths are repeated (histories). The one being repeated is asked first and alone while it fits;
      when the customer is found to differ from it, it is ruled out at this node and the others are asked, the
      most alike first, then the child with the higher Q and N. (Arm BR, tried before the tree, repeated one
      record per conversation and left it for good at this point.)
    - A history is asked at its next action first (ALIGN below at that turn): SAME means the customer has
      given all the action needs, and its calls and reply are repeated at once. NOT_YET: it is asked at its next
      turn, and SAME there repeats that turn's reply. DIFFERENT rules it out at this node. The question at the
      action is not asked while a value its calls took from the recorded customer's words has not been said.
    - The question (ALIGN, TreeAligner) is not BR's "has the live customer said everything the recorded one
      had" but "is the recorded next step right for the live customer": the model is shown the step and judges
      only what the step depends on, so a customer who words the request differently, leaves out a remark or
      adds a side question still gets the same step. A step that changes something needs the customer's own
      request or agreement for that change. (The train pilot of 2026-12-11: BR's question answered NOT_YET and
      DIFFERENT to a customer who asked for the same review and the same dispute in other words.)
    - A fourth verdict, ACTION: the step's calls are right for the live customer and its reply, as worded, is
      not. The calls are repeated by code and the model writes the reply, told what the recorded agent answered
      (anew). What is held the same is what the agent does; the words follow the customer.
    - When no turn is repeated and a history is being followed, the model that answers is told once per node what
      that history did from here on, and which calls here were graded only wrong (trajectory_tree.advice).
    - A repeated call that fails rules the history out at this node; the model goes on from there.
    - A verification the model logged before anybody asked the time is held until code has asked; it goes out
      with the time of sending, because tau2 orders a conversation's messages by their times.

The agent does not read the task. It reads the tree from the file in TAU2_TRAJECTORY_TREE (none: an empty tree) and
the plan cache as A2 does; TAU2_TREE_ADVICE=0 turns the advice off. Its messages carry raw_data["record_graph"]
(the key, the path being repeated, the verdicts; RecordAgent.out), so trajectory_tree.add reads the snapshot from them.
Registered by tree_run.py, not by tau2's registry.
"""
from __future__ import annotations

import copy
import json
import os
import re
from functools import lru_cache
from pathlib import Path

from experiments.tau_knowledge import record_agents as ra
from experiments.tau_knowledge import record_graph as rg
from experiments.tau_knowledge import trajectory_tree as tt
from experiments.tau_knowledge.plan_agents import ENV as PLAN_ENV
from experiments.tau_knowledge.plan_agents import PlanCacheAgent, store
from experiments.tau_knowledge.plan_cache import NOTE, PLAN_CACHE_DIR, mentions
from tau2.data_model.message import AssistantMessage, SystemMessage, UserMessage
from tau2.utils.llm_utils import generate
from tau2.utils.utils import get_now

ENV = "TAU2_TRAJECTORY_TREE"
ADVICE_ENV = "TAU2_TREE_ADVICE"
ACTION = "ACTION"  # the verdict that a step's calls are right for the live customer and its reply is not
ALIGN = f"""You compare a live customer-support conversation of a bank with a recorded one. The recorded conversation handled its customer's request correctly. Where the live customer is in the same situation, the recorded agent's next step is repeated for them: the same tool calls with the same arguments, then the same reply, word for word.

<recorded> is the recorded conversation up to the place in question. <next_step> is what the recorded agent did right after it: the step that would be repeated now. <live> is the live conversation so far. <values>, when given, lists values that the step's calls took from what the recorded customer had said. The live conversation is at the same place in what has been done: every tool call the recorded agent had made before this step has been made for the live customer too, with the same result, even where the live agent's words do not say so. Judge by what the customers said.

Decide whether the step is the right thing to do for the live customer now. What counts is what the step depends on: the outcome the customer wants, and the choices, go-aheads and values the recorded customer had given that the step acts on or answers. Judge by the outcome the customer wants, not by how they ask for it: a customer who asks how to do something that the recorded agent simply did for its customer, or who asks where to find a value that the recorded agent looked up itself, wants the same outcome.
- SAME: the live customer has given all of that too, with the same choices and the same values, every value in <values> included, and the reply as worded answers what they said. Other wording, another order, more or less politeness or detail do not matter. Neither does something the recorded customer said that the step does not depend on, nor a remark of the live customer that the step neither depends on nor goes against.
- {ACTION}: only for a step with calls. The live customer has given all the calls depend on, so the calls are right for them with the same arguments, but the reply would not fit as worded: they asked for the same outcome in another way, asked something the reply leaves unanswered, or the reply brings up something they have already settled or turned down. The calls are then repeated and the reply is written anew for them.
- NOT_YET: the live customer has not yet given something the step depends on (a choice, a go-ahead, a value), and nothing they said goes against it.
- DIFFERENT: on something the step depends on, the live customer wants another outcome, gave another value, chose otherwise, declined or put off what the recorded customer accepted.
Where the recorded customer had asked for or agreed to a change the step makes (a call that opens, closes, pays, disputes, orders, hands over or changes something), the live customer must have asked for or agreed to that same change, for the same item and for the same reason. A step the recorded agent took without being asked needs no more from the live customer than it had from the recorded one. If you are unsure whether the calls are right for the live customer, do not answer SAME or {ACTION}.

First write, in one or two sentences, what the step depends on and whether the live customer has given each of those. Then answer on a last line with one word: SAME, {ACTION}, NOT_YET or DIFFERENT."""


def align_request(one: dict, point: int, transcript: list[str]) -> str:
    turns = one["turns"]
    before = [line for turn in turns[:point] for line in (f"customer: {turn['customer']}", f"agent: {turn['reply']}" if turn["reply"] else None) if line]
    step = [f"call: {call['name']} {json.dumps(call['arguments'])}" for call in turns[point]["calls"]]
    step += [f"reply: {turns[point]['reply']}"] if turns[point]["reply"] else []
    values = rg.said_values(one, point)
    listed = f"\n\n<values>\n{json.dumps(values)}\n</values>" if values else ""
    return ("<recorded>\n" + "\n".join([*before, f"customer: {turns[point]['customer']}"]) + "\n</recorded>\n\n<next_step>\n" + "\n".join(step)
            + "\n</next_step>\n\n<live>\n" + "\n".join(transcript) + f"\n</live>{listed}")


class TreeAligner:
    """(history, turn, conversation so far) -> SAME, NOT_YET or DIFFERENT: whether the turn's step is right for the live customer. One model call."""

    def __call__(self, one: dict, point: int, lines: list[str]) -> tuple[str, AssistantMessage]:
        messages = [SystemMessage(role="system", content=ALIGN), UserMessage(role="user", content=align_request(one, point, lines))]
        reply = generate(model=ra.ALIGN_MODEL, messages=messages, call_name="tree_align", **copy.deepcopy(ra.ALIGN_ARGS))
        return verdict(reply.content), reply


def verdict(text: str | None) -> str:
    """The last verdict word of an answer; an answer without one is DIFFERENT: nothing is repeated on it."""
    found = re.findall(rf"NOT[_ ]YET|SAME|{ACTION}|DIFFERENT", text or "")
    return found[-1].replace(" ", "_") if found else "DIFFERENT"


def anew(said: str | None) -> str:
    """What the model is told when a step's calls were repeated for a customer its reply does not fit."""
    lines = ["<handled_before>", NOTE, "This customer's same request was handled before in a conversation that was graded correct. The tool calls of its next step "
             "have just been made again for this customer: they are in your history, with their results. Now answer the customer's message above. "
             "Do not repeat those calls, and make no other call for this request unless the customer asked for something more."]
    if said:
        lines += ["After those calls the earlier agent answered as follows. Tell this customer the same in substance, in words that fit what they said, "
                  "and answer what they asked:", said]
    return "\n".join(lines + ["</handled_before>"])


class TreeAgent(ra.RecordAgent):
    def __init__(self, tools, domain_policy, llm, llm_args=None, *, plans: dict, tree: dict, resolver=None, align=None, advise: bool = True):
        super().__init__(tools=tools, domain_policy=domain_policy, llm=llm, llm_args=llm_args, plans=plans, resolver=resolver, align=align or TreeAligner())
        self.keyed = tt.by_key(tree)
        self.left = not tree["paths"]  # nothing (more) to read off the tree
        self.advise = advise
        self.number = 0  # the action of the bound history that is next
        self.reached: dict[str, int] = {}  # per history, its last turn that was repeated
        self.out_at: set[tuple[str, int]] = set()  # (history, action number) the conversation was found to differ from
        self.told: set[tuple[str, int]] = set()  # (history, action number) the model was told about
        self.note: tuple[tuple[str, int], str] | None = None  # what the model is told with the customer's message it answers next, and about what
        self.advised = 0
        self.anew = False  # the turn being repeated gets its calls from the history and its reply from the model

    def out(self, reply: AssistantMessage, state):
        reply, state = super().out(reply, state)
        reply.raw_data["record_graph"].update(tree=True, advised=self.advised)
        return reply, state

    def consult(self, state):
        block, event = super().consult(state)
        if self.note:
            (about, text), self.note = self.note, None
            block = f"{block}\n\n{text}" if block else text
            self.told.add(about)
            self.advised += 1
        return block, event

    # --- one step --------------------------------------------------------------------------------
    def generate_next_message(self, message, state):
        if not isinstance(message, UserMessage):
            told = [answer.content for answer in ra.answers(message) if (answer.content or "").startswith(ra.NOW)]
            self.now = told[-1][len(ra.NOW):].rstrip(".") if told else self.now
        if self.waits == "time":
            state.messages.extend(ra.answers(message))
            reply, self.held, self.waits = self.held, None, None
            reply.timestamp = get_now()
            state.messages.append(reply)
            return self.clock(reply, state)
        if self.waits == "snapshot":
            self.waits, self.snapshot = None, rg.digest([answer.content or "" for answer in ra.answers(message)])
            return self.repeat(state) if self.decide(state.transcript, state.messages) else self.think(state)
        if self.waits == "repeat":
            state.messages.extend(ra.answers(message))
            if (ra.answers(message)[0].content or "").startswith(rg.FAILED):  # the history does not hold here
                self.out_at.add((self.bound["source"], self.number))
                self.waits, self.todo, self.bound = None, [], None
                return self.think(state)
            return self.proceed(state)
        if isinstance(message, UserMessage) and message.has_text_content():
            line = f"customer: {message.content}"
            if self.decide([*state.transcript, line], state.messages):
                state.messages.append(message)
                state.transcript.append(line)
                return self.repeat(state)
        elif self.customer is None and not isinstance(message, UserMessage):
            self.customer = ra.verified([*state.messages, *ra.answers(message)])
            if self.customer is not None:
                state.messages.extend(ra.answers(message))
                self.waits = "snapshot"
                return self.out(AssistantMessage(role="assistant", content=None, tool_calls=[self.call(name, {"user_id": self.customer}) for name in rg.SNAPSHOT]), state)
        reply, state = PlanCacheAgent.generate_next_message(self, message, state)
        return self.clock(reply, state)

    # --- the tree --------------------------------------------------------------------------------
    def repeat(self, state):
        self.todo = tt.waiting(self.bound, self.point + 1, ra.made(state.messages))
        if self.anew:  # the model, which writes this turn's reply, is told so with the customer's message it answers
            at = max(place for place, m in enumerate(state.messages) if isinstance(m, UserMessage) and m.has_text_content())
            told = f"{state.messages[at].content}\n\n{anew(self.bound['turns'][self.point + 1]['reply'])}"
            state.messages[at] = state.messages[at].model_copy(update={"content": told})
        return self.proceed(state)

    def proceed(self, state):
        if self.todo or not self.anew:
            return super().proceed(state)
        self.waits, self.point, self.anew = None, self.point + 1, False  # the calls are made: the model writes the reply
        return self.think(state)

    def fit(self, one: dict, number: int, lines: list[str]) -> tuple[str, int | None]:
        """Whether a history's next action, or else its next turn, is to be repeated now: (verdict, the turn)."""
        turns, goal = one["turns"], tt.target(one, number)
        last = max(tt.begun(one, number), self.reached.get(one["source"], -1))
        found, said = "NOT_YET", " ".join(line for line in lines if line.startswith("customer: "))
        for turn in dict.fromkeys([goal, last + 1] if turns[goal]["calls"] else [last + 1]):
            if not last < turn < len(turns) or not (turns[turn]["calls"] or turns[turn]["reply"]):
                continue
            if turn > last + 1 and not all(mentions(value, said) for value in rg.said_values(one, turn)):
                continue  # a value the action took from the recorded customer's words has not been said: no need to ask
            found = self.ask(one, turn, lines)
            if found == ACTION and not turns[turn]["calls"]:
                found = "NOT_YET"  # nothing to repeat but a reply that does not fit: the model answers
            if found != "NOT_YET":
                return found, turn
        return found, None

    def decide(self, lines: list[str], messages: list) -> bool:
        """Whether a turn of a stored path is repeated now. Sets the history, its action and the turn on the way."""
        self.note = None
        if self.left:
            return False
        if self.customer is None and self.bound is None:
            if not self.open_tries:
                return False
            self.open_tries -= 1
        live = tt.live(ra.made(messages))
        kids = tt.children(self.keyed.get((self.customer, self.snapshot), []), live)
        mine = tt.position(self.bound, live) if self.bound is not None else None
        if mine is None or (self.bound["source"], mine) in self.out_at:
            self.bound = None
        if not kids and self.bound is None:
            self.left = self.customer is not None  # the calls made are on no stored path of this customer
            return False
        said = [line.removeprefix("customer: ") for line in lines if line.startswith("customer: ")]
        rows = [(self.bound, mine)] if self.bound is not None else [(one, number) for one, number, _ in tt.histories(kids, said, self.out_at)]
        while rows:
            one, number = rows.pop(0)
            found, turn = self.fit(one, number, lines)
            if found in ("SAME", ACTION):
                self.bound, self.number, self.point, self.anew = one, number, turn - 1, found == ACTION
                self.reached[one["source"]] = turn
                return True
            if found == "DIFFERENT":
                self.out_at.add((one["source"], number))
                if one is self.bound:  # the customer left the history that was being repeated: the others are asked
                    self.bound, rows = None, [(other, n) for other, n, _ in tt.histories(kids, said, self.out_at)]
            elif one is self.bound:  # it waits for the customer; nothing else is asked
                break
        if self.advise and self.bound is not None and (self.bound["source"], mine) not in self.told:
            after = max(tt.begun(self.bound, mine), self.reached.get(self.bound["source"], -1))
            if any(turn["calls"] or turn["reply"] for turn in self.bound["turns"][after + 1:]):
                self.note = ((self.bound["source"], mine), tt.advice(self.bound, after, kids))
        return False


@lru_cache(maxsize=None)
def tree_at(path: str) -> dict:
    return json.loads(Path(path).read_text()) if path else {"paths": []}


def create_tree_agent(tools, domain_policy, **kwargs):
    """Factory for arm BRT. The task that tau2 passes along is not read."""
    plans = store(os.environ.get(PLAN_ENV) or str(PLAN_CACHE_DIR), "plans.json")
    return TreeAgent(tools=tools, domain_policy=domain_policy, llm=kwargs.get("llm"), llm_args=kwargs.get("llm_args"), plans=plans,
                     tree=tree_at(os.environ.get(ENV) or ""), advise=os.environ.get(ADVICE_ENV, "1") != "0")
