"""The live engine arm's agent with a scripted model: what goes to the environment and what the model is told.

No model call: tau2's generate is replaced by a script. Skipped without the entries file or the plan cache.
"""
import json
from pathlib import Path

import pytest

from experiments.tau_knowledge import plan_agents
from experiments.tau_knowledge import procedure_agents as pa
from tau2.agent import llm_agent
from tau2.data_model.message import AssistantMessage, ToolCall, ToolMessage, UserMessage

GRAPHS = Path("experiment-notes/procedure-engine/live/graphs.json")
PLANS = Path("experiment-notes/plan-cache/corrected/plans.json")
HISTORY = "doc_credit_cards_credit_cards_(general)_016#1"  # check the dispute history: no slots, one discoverable look-up
USER = """Found 1 record(s) in 'users':

1. Record ID: 890389b165
   name: Fatima Al-Hassan
   user_id: 890389b165
   address: 1923 Oak Park Boulevard, Detroit, MI 48226
   email: fati@example.com
   phone_number: 313-555-0246
   date_of_birth: 01/02/1990
"""
VERIFIED = {"name": "Fatima Al-Hassan", "user_id": "890389b165", "address": "1923 Oak Park Boulevard, Detroit, MI 48226", "email": "fati@example.com", "phone_number": "313-555-0246", "date_of_birth": "01/02/1990"}


@pytest.fixture
def agent(monkeypatch):
    if not GRAPHS.exists() or not PLANS.exists():
        pytest.skip("the entries or the plan cache are not on disk")
    graphs, plans = json.loads(GRAPHS.read_text()), json.loads(PLANS.read_text())
    monkeypatch.setattr(plan_agents, "generate", lambda **_: AssistantMessage(role="assistant", content="[]"))  # the resolver names nothing

    def build(execute: bool, script: list):
        seen = []

        def generate(messages, **_):
            seen.append(messages)
            return script.pop(0)

        monkeypatch.setattr(llm_agent, "generate", generate)
        made = pa.ProcedureAgent(tools=[], domain_policy="policy", llm="scripted", llm_args={}, plans=plans, graphs=graphs, execute=execute)
        return made, seen

    return build


IDS = iter(range(10**6))


def calling(*calls: tuple[str, dict]) -> AssistantMessage:
    """A reply of the model with these tool calls; call ids are unique, as the API's are."""
    return AssistantMessage(role="assistant", content=None, tool_calls=[ToolCall(id=f"m{next(IDS)}", name=name, arguments=arguments) for name, arguments in calls])


def answer(reply: AssistantMessage, content: str) -> ToolMessage:
    return ToolMessage(id=reply.tool_calls[0].id, role="tool", content=content, requestor="assistant")


def test_the_engine_makes_the_entrys_calls_and_the_model_gets_one_answer(agent):
    made, seen = agent(True, [])
    tool = next(t for t in made.procedures if t.entry == HISTORY)
    made, seen = agent(True, [
        calling(("get_user_information_by_name", {"customer_name": "Fatima Al-Hassan"})),
        calling(("log_verification", VERIFIED)),
        calling((tool.name, {}), ("get_current_time", {})).model_copy(update={"cost": 0.25}),  # the other call of the reply is dropped
        AssistantMessage(role="assistant", content="You have no disputes on file."),
    ])
    state = made.get_init_state()
    reply, state = made.generate_next_message(UserMessage(role="user", content="I am Fatima Al-Hassan, 313-555-0246, fati@example.com."), state)
    reply, state = made.generate_next_message(answer(reply, USER), state)
    reply, state = made.generate_next_message(answer(reply, "Verification logged successfully."), state)
    # verify runs again inside the engine: the name look-up is answered from before, the time is asked, the log is not repeated
    assert [c.name for c in reply.tool_calls] == ["get_current_time"] and reply.raw_data["procedure_engine"]["entry"] == HISTORY
    assert reply.cost == 0.25  # the model's reply that called the procedure never goes out: its cost rides on the engine's first call
    reply, state = made.generate_next_message(answer(reply, "The current time is 2025-11-14 03:40:00 EST."), state)
    assert reply.tool_calls[0].name == "unlock_discoverable_agent_tool"
    reply, state = made.generate_next_message(answer(reply, "Tool unlocked: get_user_dispute_history_7291"), state)
    assert reply.tool_calls[0].name == "call_discoverable_agent_tool" and json.loads(reply.tool_calls[0].arguments["arguments"]) == {"user_id": "890389b165"}
    reply, state = made.generate_next_message(answer(reply, "No transaction disputes found."), state)
    assert reply.content == "You have no disputes on file." and reply.cost == 0.0
    assert reply.raw_data["procedure_engine"] == [{"entry": HISTORY, "slots": {}, "ended": "done", "reason": None, "calls": 3, "customer": None}]
    told = seen[-1][-1]  # the model's last input: the procedure's answer, after its own call of the tool alone
    assert told.role == "tool" and "No transaction disputes found." in told.content and [c.name for c in seen[-1][-2].tool_calls] == [tool.name]


def test_nothing_runs_before_the_agent_has_verified_the_customer(agent):
    made, _ = agent(True, [])
    tool = next(t for t in made.procedures if t.entry == HISTORY)
    made, seen = agent(True, [calling((tool.name, {})), AssistantMessage(role="assistant", content="Please give me your name.")])
    reply, state = made.generate_next_message(UserMessage(role="user", content="Any disputes?"), made.get_init_state())
    assert reply.content == "Please give me your name." and "verify the customer's identity first" in seen[-1][-1].content
    assert reply.raw_data["procedure_engine"][0]["ended"] == "not verified"


def test_the_text_arm_answers_with_the_entry_written_out(agent):
    made, _ = agent(False, [])
    tool = next(t for t in made.procedures if t.entry == HISTORY)
    made, seen = agent(False, [calling((tool.name, {})), AssistantMessage(role="assistant", content="Let me check.")])
    reply, state = made.generate_next_message(UserMessage(role="user", content="Any disputes?"), made.get_init_state())
    assert reply.content == "Let me check." and "get_user_dispute_history_7291" in seen[-1][-1].content and "Carry it out yourself" in seen[-1][-1].content
    assert {t.name for t in made.procedures} == {t.name for t in agent(True, [])[0].procedures} and len(made.procedures) == 25
