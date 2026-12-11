"""Per-simulation metrics of a saved banking_knowledge run, shared by the experiments' analyses.

sim_metrics reads one simulation of a results.json with its task: success, termination, duration,
agent and customer messages, tool calls, search calls, discoverable-tool calls, tool errors,
tokens, cached prompt tokens, cost, and document recall (the share of the task's required
documents that a search surfaced). plan_cache_analysis.py builds its report on it; plan_cache.py
and doc_delivery.py read SEARCH_TOOLS.
"""

import math
import re

from tau2.data_model.simulation import TerminationReason

SEARCH_TOOLS = {"KB_search", "KB_search_bm25", "KB_search_dense", "grep"}
DISCOVERABLE_TOOLS = {"unlock_discoverable_agent_tool", "call_discoverable_agent_tool", "give_discoverable_user_tool"}
DOC_ID_RE = re.compile(r"^\s*ID: (\S+)", re.MULTILINE)
INFRA = TerminationReason.INFRASTRUCTURE_ERROR.value


def sim_metrics(task: dict, sim: dict) -> dict:
    msgs = sim.get("messages") or []
    reward = (sim.get("reward_info") or {}).get("reward")
    out = {
        "task_id": sim["task_id"], "trial": sim.get("trial", 0), "success": reward is not None and reward >= 1.0,
        "reward": reward, "termination": sim.get("termination_reason"), "duration_s": sim.get("duration") or 0.0,
        "agent_cost": sim.get("agent_cost") or 0.0, "user_cost": sim.get("user_cost") or 0.0,
        "agent_msgs": 0, "user_msgs": 0, "tool_calls": 0, "search_calls": 0, "discoverable_calls": 0, "tool_errors": 0,
        "agent_prompt_tokens": 0, "agent_completion_tokens": 0, "agent_cached_tokens": 0,
        "user_prompt_tokens": 0, "user_completion_tokens": 0, "n_required": 0, "recall": None,
    }
    search_ids = set()
    for m in msgs:
        role, u = m.get("role"), m.get("usage") or {}
        if role == "assistant":
            out["agent_msgs"] += 1 if u else 0  # the scripted greeting has no usage
            out["agent_prompt_tokens"] += u.get("prompt_tokens", 0) or 0
            out["agent_completion_tokens"] += u.get("completion_tokens", 0) or 0
            raw_usage = (m.get("raw_data") or {}).get("usage") or {}
            out["agent_cached_tokens"] += (raw_usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0) or 0
            for tc in m.get("tool_calls") or []:
                out["tool_calls"] += 1
                if tc["name"] in SEARCH_TOOLS:
                    out["search_calls"] += 1
                    search_ids.add(tc.get("id"))
                if tc["name"] in DISCOVERABLE_TOOLS:
                    out["discoverable_calls"] += 1
        elif role == "user":
            out["user_msgs"] += 1
            out["user_prompt_tokens"] += u.get("prompt_tokens", 0) or 0
            out["user_completion_tokens"] += u.get("completion_tokens", 0) or 0
        elif role == "tool" and m.get("error"):
            out["tool_errors"] += 1
    required = task.get("required_documents") or []
    out["n_required"] = len(required)
    if required and search_ids:
        surfaced = set()
        for m in msgs:
            if m.get("role") == "tool" and m.get("id") in search_ids and not m.get("error"):
                surfaced.update(DOC_ID_RE.findall(m.get("content") or ""))
        out["recall"] = len(set(required) & surfaced) / len(required)
    return out


def fmt(x, nd=3):
    if x is None:
        return "n/a"
    if isinstance(x, float):
        return "nan" if math.isnan(x) else f"{x:.{nd}f}"
    return str(x)
