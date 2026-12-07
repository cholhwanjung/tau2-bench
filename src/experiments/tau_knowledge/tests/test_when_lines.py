"""The when-to-open lines (when_lines.py): what the writer is given, how its answer is read and checked."""

import json
from pathlib import Path

from experiments.tau_knowledge import when_lines
from experiments.tau_knowledge.tests.test_ontology import DISPUTE, DOCS, GENERAL, GOLD, onto  # noqa: F401  (onto is a fixture)

GOLD_DOCS = [d for d in DOCS if d["id"].startswith(GOLD)]


def test_the_writer_gets_every_document_of_one_family_and_its_scope(onto):
    user = when_lines.user_message(onto, GOLD, GOLD_DOCS)
    assert user.startswith("Family: gold rewards card (category: credit cards; product: Gold Rewards Card)\n\n")
    for d in GOLD_DOCS:
        assert f'<document id="{d["id"]}" title="{d["title"]}">\n{d["content"]}\n</document>' in user
    assert "Silver" not in user  # the documents of other families are not given


def test_an_answer_is_read_as_the_json_object_it_contains():
    assert when_lines.parse('Here you go:\n{"a_001": "the customer asks about fees"}\n') == {"a_001": "the customer asks about fees"}
    assert when_lines.parse("no object here") == {}


def test_lines_are_checked_against_the_rules(onto):
    ids = [d["id"] for d in GOLD_DOCS]
    good = {doc_id: f"the customer asks about {topic}" for doc_id, topic in zip(ids, ["fees", "rewards", "fee questions", "reward questions"])}
    titles = {d["id"]: d["title"] for d in DOCS}
    assert when_lines.problems(onto, titles, ids, good) == []
    bad = dict(good)
    del bad[ids[0]]  # a document without a line
    bad["doc_nowhere_001"] = "a line for a document that was not given"
    bad[ids[1]] = "the agent is about to use file_dispute_1234"  # names a tool
    bad[ids[2]] = "the customer asks about the $95 annual fee"  # a number that is not in the title: content
    bad[ids[3]] = "the customer asks\nabout rewards"
    found = when_lines.problems(onto, titles, ids, bad)
    assert len(found) == 5 and all(any(doc_id in problem for problem in found) for doc_id in [*ids, "doc_nowhere_001"])
    assert when_lines.problems(onto, titles, ids, {**good, ids[0]: "x" * 201}) == [f"{ids[0]}: longer than 200 characters"]
    assert when_lines.problems(onto, titles, ids, {**good, ids[0]: "Open when the customer asks"}) == [f"{ids[0]}: starts with 'Open when'"]


def test_no_task_file_is_read():
    source = Path(when_lines.__file__).read_text()
    assert "TASK_SET" not in source and "required_doc" not in source and "/tasks" not in source


def test_write_asks_once_per_family_and_keeps_the_lines(onto, tmp_path, monkeypatch):
    asked = []

    def answer(model, system, user, key):
        family = user.split("\n", 1)[0]
        asked.append(family)
        ids = [line.split('"')[1] for line in user.splitlines() if line.startswith("<document id=")]
        return {"content": json.dumps({doc_id: "the customer asks about " + doc_id.strip("_0123456789") for doc_id in ids}), "cost": 0.01, "usage": {}}

    monkeypatch.setattr(when_lines, "call_llm", answer)
    out = tmp_path / "when.json"
    assert when_lines.write(onto, DOCS, "sonnet55", workers=2, out=out) == 0
    saved = json.loads(out.read_text())
    assert set(saved["lines"]) == {d["id"] for d in DOCS} and len(asked) == len(onto["families"])
    assert saved["meta"]["model"] == "sonnet55" and saved["meta"]["cost_usd"] == round(0.01 * len(onto["families"]), 4)
    assert "task" not in json.dumps(saved["meta"]).replace("no task file", "")
