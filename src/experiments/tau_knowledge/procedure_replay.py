"""A task's environment at its initial state, and the databases after a conversation's calls with three grader artifacts undone (PLAN 24.15).

No model call. record_graph.py grades a saved conversation with these and reads a customer's snapshot from the
environment. The corrected grading is that of the closed experiment
(experiment-notes/scripts/rescore_artifacts_2026-12-02.py): the calls that ran are made again on a fresh
environment without the look-ups of a tool gold never calls (every call through the wrapper leaves a row), without
the free-text `reason` of close_bank_account_7392, and with gold's spelling of a whole number.
"""
import json

from experiments.tau_knowledge.plan_cache_analysis import calls, canonical, mutates
from tau2.data_model.message import ToolCall
from tau2.data_model.tasks import Task
from tau2.domains.banking_knowledge.environment import get_environment


def environment(task: Task):
    """A fresh environment at the task's initial state. Without knowledge tools: nothing is embedded or searched."""
    env = get_environment(retrieval_variant="no_knowledge")
    state = task.initial_state
    env.set_state(state and state.initialization_data, state and state.initialization_actions, (state and state.message_history) or [])
    return env


def corrected(model: Task, made: list[ToolCall]) -> tuple[str, str]:
    """The database hashes after the calls that were made, with the three grader artifacts undone."""
    gold = {(a.name, tool, canonical(args)): a.arguments for a in model.evaluation_criteria.actions or [] for tool, args, _ in calls([(a.name, a.arguments)])}
    gold_tools = {tool for _, tool, _ in gold}
    env = environment(model)
    for call in made:
        arguments = call.arguments
        for tool, args, discoverable in calls([(call.name, arguments)]):
            if discoverable and not mutates(tool) and tool not in gold_tools:
                break
            if tool == "close_bank_account_7392" and "reason" in args:
                args = {name: value for name, value in args.items() if name != "reason"}
                arguments = {**arguments, "arguments": json.dumps(args)}
            arguments = gold.get((call.name, tool, canonical(args)), arguments)
        else:
            env.get_response(ToolCall(id=call.id, name=call.name, arguments=arguments, requestor=call.requestor))
    return env.get_db_hash(), env.get_user_db_hash()
