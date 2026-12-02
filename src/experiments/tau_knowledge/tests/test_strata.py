"""Reporting strata: the rules on a synthetic split, and the shipped file."""

import json
from collections import Counter

from experiments.tau_knowledge.strata import SPLIT_PATH, STRATA_PATH, collapsed, compute, load_gold, raw, steps


def action(name, **arguments):
    return {"name": name, "arguments": arguments}


def unlock(tool):
    return action("unlock_discoverable_agent_tool", agent_tool_name=tool)


def call(tool):
    return action("call_discoverable_agent_tool", agent_tool_name=tool, arguments="{}")


def give(tool):
    return action("give_discoverable_user_tool", discoverable_tool_name=tool)


def task(*actions):
    return {"evaluation_criteria": {"actions": list(actions)}}


VERIFY = action("log_verification", user_id="u1")
TASKS = {
    "train_1": task(VERIFY, unlock("x_1"), call("x_1"), call("x_1")),
    "train_2": task(VERIFY, give("y_2")),
    "same": task(VERIFY, unlock("x_1"), call("x_1"), call("x_1")),
    "repeats": task(VERIFY, unlock("x_1"), call("x_1"), call("x_1"), call("x_1")),
    "composed": task(VERIFY, unlock("x_1"), call("x_1"), give("y_2")),
    "partial": task(VERIFY, unlock("x_1"), call("x_1"), unlock("z_3")),
    "base": task(action("get_referrals_by_user", user_id="u1")),
    "unseen": task(VERIFY, unlock("z_3"), call("z_3")),
}
SPLIT = {"train": ["train_1", "train_2"], "test": ["same", "repeats", "composed", "partial", "base", "unseen"]}


def test_steps_name_the_discoverable_tool_behind_a_wrapper():
    seq = steps(TASKS["train_1"])
    assert seq == [("base", "log_verification", False), ("unlock", "x_1", True), ("call", "x_1", True), ("call", "x_1", True)]
    assert collapsed(seq) == (("base", "log_verification"), ("unlock", "x_1"), ("call", "x_1"))
    assert raw(seq)[-2:] == (("call", "x_1"), ("call", "x_1"))
    assert steps(TASKS["train_2"])[1] == ("give", "y_2", True)


def test_each_stratum_and_the_contrast_tasks():
    out = compute({task_id: steps(t) for task_id, t in TASKS.items()}, SPLIT)
    assert {task_id: row["stratum"] for task_id, row in out.items()} == {
        "same": "A", "repeats": "A", "composed": "B", "partial": "C", "base": "D", "unseen": "E",
    }
    assert [task_id for task_id, row in out.items() if row["repeats_differ"]] == ["repeats"]
    # only the task whose own steps differ from the train task with the same tools is a contrast task
    assert {task_id: row["contrast"] for task_id, row in out.items() if row["contrast"]} == {"repeats": ["train_1"]}


def test_shipped_strata_file_is_what_the_code_computes():
    split = json.loads(SPLIT_PATH.read_text())
    tasks = json.loads(STRATA_PATH.read_text())["tasks"]
    assert tasks == compute(load_gold(), split)
    assert list(tasks) == split["test"]
    assert Counter(row["stratum"] for row in tasks.values()) == {"A": 23, "B": 27, "C": 7, "D": 5, "E": 4}
    assert sum(row["repeats_differ"] for row in tasks.values()) == 9
    contrast = {task_id: row["contrast"] for task_id, row in tasks.items() if row["contrast"]}
    assert len(contrast) == 12
    assert all(member in split["train"] for members in contrast.values() for member in members)
