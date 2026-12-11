"""Records of saved conversations: their turns, the key they are found by, and the corrected grading (PLAN 24.15).

A record is a saved conversation kept as its turns: what the customer said, then the calls the agent made that
change something, then what the agent said. It is found by a key that code makes: the customer the agent verified
and a snapshot of that customer's records, read with the same look-ups in every conversation. trajectory_tree.py
stores records as paths with their grades, and tree_agents.py repeats the calls and replies of a passed one for a
live conversation under the same key.

No model call and no command line: the functions here are used by trajectory_tree.py, record_agents.py and
tree_agents.py. A conversation is graded with the corrected grading (procedure_replay.corrected).

A record's name ("source": the label of its run, the task and the trial) tells records apart and is read by the
analysis; the agent never reads a task from it.
"""
import hashlib
import json

from experiments.tau_knowledge import procedure_replay as pr
from experiments.tau_knowledge.plan_cache import mentions
from experiments.tau_knowledge.plan_cache_analysis import canonical, mutates
from tau2.data_model.message import ToolCall
from tau2.data_model.tasks import Task
from tau2.user.user_simulator_base import OUT_OF_SCOPE, STOP, TRANSFER

SNAPSHOT = ("get_user_information_by_id", "get_credit_card_accounts_by_user", "get_credit_card_transactions_by_user", "get_referrals_by_user")
FAILED = ("Error", "Failed")  # how a banking tool starts its answer when it did nothing


def call_key(name: str, arguments: dict) -> tuple[str, str]:
    """A call as it is counted: the name and the arguments, a wrapped tool's arguments read as values."""
    if isinstance(arguments.get("arguments"), str):
        try:
            arguments = {**arguments, "arguments": json.loads(arguments["arguments"])}
        except json.JSONDecodeError:
            pass
    return name, canonical(arguments)


def repeated(name: str) -> bool:
    """Whether a record's agent call is repeated: it changes something (opening a tool included) or hands the
    customer over, and is not the verification, which every conversation makes for itself."""
    return (mutates(name) or name == "transfer_to_human_agents") and name != "log_verification"


def turns(messages: list[dict]) -> list[dict]:
    """A saved conversation as turns: the customer's message (and the calls the customer made before it), the
    agent's successful repeated calls, the agent's reply. The last turn has no reply when the customer ended."""
    answers = {m["id"]: m.get("content") or "" for m in messages if m["role"] == "tool"}
    found, own = [], []
    for m in messages:
        if m["role"] == "user":
            own += [{"name": c["name"], "arguments": c["arguments"]} for c in m.get("tool_calls") or [] if not answers.get(c["id"], "").startswith(FAILED)]
            if m.get("content"):
                end = any(token in m["content"] for token in (STOP, TRANSFER, OUT_OF_SCOPE))
                if found and not found[-1]["calls"] and found[-1]["reply"] is None:  # the customer spoke, made a call and spoke again: one turn
                    found[-1].update(customer=f"{found[-1]['customer']}\n{m['content']}", customer_calls=found[-1]["customer_calls"] + own, end=end)
                else:
                    found.append({"customer": m["content"], "customer_calls": own, "calls": [], "reply": None, "end": end})
                own = []
        elif m["role"] == "assistant" and found:
            found[-1]["calls"] += [{"name": c["name"], "arguments": c["arguments"]} for c in m.get("tool_calls") or []
                                   if repeated(c["name"]) and c["id"] in answers and not answers[c["id"]].startswith(FAILED)]
            if m.get("content") and not m.get("tool_calls"):
                found[-1]["reply"] = m["content"]
    return found


def verification(messages: list[dict]) -> tuple[dict, int] | None:
    """The agent's first successful verification call and the turn it was made in."""
    answers = {m["id"]: m.get("content") or "" for m in messages if m["role"] == "tool"}
    turn = -1
    for m in messages:
        turn += m["role"] == "user" and bool(m.get("content"))
        for c in (m.get("tool_calls") or []) if m["role"] == "assistant" else []:
            if c["name"] == "log_verification" and c["id"] in answers and not answers[c["id"]].startswith(FAILED):
                return c["arguments"], turn
    return None


def digest(answers: list[str]) -> str:
    return hashlib.sha256(json.dumps(answers).encode()).hexdigest()[:16]


def snapshot_of(task: dict, customer: str) -> str:
    """The snapshot an agent takes of a customer at the task's initial state."""
    env = pr.environment(Task.model_validate(task))
    return digest([env.get_response(ToolCall(id="snapshot", name=name, arguments={"user_id": customer}, requestor="assistant")).content or "" for name in SNAPSHOT])


def trace_of(sim: dict) -> dict:
    """What the agent noted in a conversation (raw_data["record_graph"] of its messages): the last note."""
    notes = [(m.get("raw_data") or {}).get("record_graph") for m in sim["messages"] if m["role"] == "assistant"]
    return next((note for note in reversed(notes) if note), {})


def record(sim: dict, task: dict | None = None, label: str = "") -> dict:
    """A conversation as a record. task: read the snapshot from the task's initial state, not from the conversation.
    label: put before the record's name, which has to differ between the runs records are taken from."""
    verified = verification(sim["messages"])
    customer = verified[0].get("user_id") if verified else None
    snapshot = (snapshot_of(task, customer) if task else trace_of(sim).get("snapshot")) if customer else None
    return {"source": f"{label}{sim['task_id']}/{sim.get('trial', 0)}", "customer": customer, "snapshot": snapshot,
            "verified_at": verified[1] if verified else None, "turns": turns(sim["messages"])}


def said_values(one: dict, point: int) -> list:
    """The values in the calls of a turn that the recorded customer had said by then."""
    said = " ".join(turn["customer"] for turn in one["turns"][: point + 1])

    def leaves(value):
        if isinstance(value, dict):
            return [leaf for v in value.values() for leaf in leaves(v)]
        if isinstance(value, list):
            return [leaf for v in value for leaf in leaves(v)]
        return [value] if isinstance(value, (str, int, float)) and not isinstance(value, bool) else []

    values = [leaf for call in one["turns"][point]["calls"] for leaf in leaves(json.loads(call_key(call["name"], call["arguments"])[1]))]
    return [value for value in dict.fromkeys(values) if mentions(value, said)]


def passes(sim: dict, task: dict) -> bool:
    """The corrected grading of a saved conversation (the grading of the earlier runs)."""
    info = sim.get("reward_info") or {}
    if task["evaluation_criteria"].get("reward_basis") != ["DB"]:
        return (info.get("reward") or 0) >= 1
    if (info.get("db_check") or {}).get("db_match"):
        return True
    model = Task.model_validate(task)
    reference = pr.environment(model)
    for action in model.evaluation_criteria.actions or []:
        reference.get_response(ToolCall(id="gold", name=action.name, arguments=action.arguments, requestor=action.requestor))
    made = [ToolCall(id=c["id"], name=c["name"], arguments=c["arguments"], requestor=c.get("requestor") or "assistant")
            for m in sim["messages"] for c in m.get("tool_calls") or [] if not c["name"].startswith("KB_")]
    return pr.corrected(model, made) == (reference.get_db_hash(), reference.get_user_db_hash())
