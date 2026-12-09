"""The document records (doc_records.py): which documents are asked about, how an answer is checked, and the cache built from the records."""

import json
from pathlib import Path

from experiments.tau_knowledge import doc_records
from experiments.tau_knowledge.tests.test_ontology import DISPUTE, DOCS, GENERAL, REFERRAL, onto  # noqa: F401  (onto is a fixture)

FAQ = f"{GENERAL}_003"
BY_ID = {d["id"]: d for d in DOCS}
TOOLS = {"file_dispute_1234": "agent | File a dispute.", "get_referral_link": "customer | Get a referral link.", "log_verification": "agent | Log a verification."}
NO_QUOTES = {"applies_to": "", "variant": "", "when": ""}
STEP = {"role": "step", "home_of": ["file_dispute_1234"], "applies_to": [], "variant": None, "when": "always", "evidence": NO_QUOTES}
NOTICE = {"role": "notice", "home_of": [], "applies_to": [], "variant": None, "when": "always", "evidence": NO_QUOTES}


def test_the_procedure_side_is_the_families_without_a_product_that_hold_a_procedure_or_a_tool(onto):
    assert doc_records.procedure_side(onto) == [DISPUTE, REFERRAL, FAQ]
    for family in onto["families"].values():  # a general family with neither a procedure nor a tool is left out
        if not family["products"]:
            for doc_id in family["documents"]:
                onto["documents"][doc_id].update(procedures=[], tools=[])
    assert doc_records.procedure_side(onto) == []


def test_the_writer_gets_the_document_and_the_other_documents_that_name_its_tools():
    user = doc_records.user_message(BY_ID[DISPUTE], {"file_dispute_1234": ["Internal: Debit Disputes", "FAQ: Disputes"], "log_verification": []})
    assert user.startswith(f'<document id="{DISPUTE}" title="Internal: Filing a Dispute">\n{BY_ID[DISPUTE]["content"]}\n</document>')
    assert "<siblings>\nfile_dispute_1234: Internal: Debit Disputes; FAQ: Disputes\n</siblings>" in user
    assert "(no other document names a tool of this document)" in doc_records.user_message(BY_ID[FAQ], {})


def test_an_answer_is_read_as_the_json_object_it_contains():
    assert doc_records.parse('Here it is:\n{"role": "notice"}\n') == {"role": "notice"}
    assert doc_records.parse("no object here") == {} and doc_records.parse("[1, 2]") == {}
    twice = '{"role": "step", "evidence": {"when": "a"}}\n\nWait, the quote has to be copied exactly:\n\n{"role": "step", "evidence": {"when": "b"}}'
    assert doc_records.parse(twice) == {"role": "step", "evidence": {"when": "b"}}  # a writer that corrects itself: the last object counts


def test_a_record_is_checked_against_the_rules():
    dispute = BY_ID[DISPUTE]
    wrong = lambda **changes: doc_records.problems({**STEP, **changes}, dispute, TOOLS)
    assert wrong() == []
    assert wrong(role="policy") == ["role is not one of step, lookup, criteria, notice"]
    assert wrong(home_of=["get_referral_link"]) == ["get_referral_link: in home_of but the document does not name it"]
    assert wrong(home_of=["file_dispute_9999"]) == ["file_dispute_9999: not a tool of <tools>"]
    assert wrong(home_of=[]) == ["a step or lookup document needs a tool in home_of"]
    assert wrong(role="criteria") == ["a criteria or notice document has no home_of: the tools it governs go to applies_to"]
    assert wrong(applies_to=["file_dispute_1234"], evidence={**NO_QUOTES, "applies_to": "Use file_dispute_1234."}) == ["file_dispute_1234: in both home_of and applies_to"]
    assert wrong(variant="") == ["variant is null or a short phrase"] and wrong(when="") == ['when is "always" or a condition']
    assert doc_records.problems({"role": "step"}, dispute, TOOLS) == ["missing: home_of, applies_to, variant, when, evidence"]


def test_a_value_needs_a_sentence_of_the_document_behind_it():
    dispute = BY_ID[DISPUTE]
    criteria = {"role": "criteria", "home_of": [], "applies_to": ["get_referral_link"], "variant": None, "when": "fraud is suspected", "evidence": NO_QUOTES}
    assert doc_records.problems(criteria, dispute, TOOLS) == ["evidence.applies_to is empty", "evidence.when is empty"]
    quoted = {**criteria, "evidence": {"applies_to": "Verify the   customer.", "variant": "", "when": "If fraud is suspected, do not proceed"}}
    assert doc_records.problems(quoted, dispute, TOOLS) == []  # spacing may differ, the words may not
    titled = {**criteria, "evidence": {"applies_to": "Internal: Filing a Dispute", "variant": "", "when": "If fraud is suspected, do not proceed"}}
    assert doc_records.problems(titled, dispute, TOOLS) == []  # the title is part of what the writer was shown
    changed = {**criteria, "evidence": {"applies_to": "Verify the client.", "variant": "", "when": "If fraud is suspected, do not proceed"}}
    assert doc_records.problems(changed, dispute, TOOLS) == ["evidence.applies_to is not copied exactly from the document"]


def test_the_cache_lists_for_each_tool_its_documents_with_relation_variant_and_condition():
    records = {
        "b_002": {**STEP, "variant": "savings account"},
        "a_001": {**STEP, "variant": "checking account"},
        "c_003": {"role": "criteria", "home_of": [], "applies_to": ["file_dispute_1234", "log_verification"], "variant": None, "when": "the card is closed", "evidence": NO_QUOTES},
    }
    cache = doc_records.entries(records)
    assert cache["file_dispute_1234"] == [
        {"document": "a_001", "relation": "home", "variant": "checking account", "when": "always"},
        {"document": "b_002", "relation": "home", "variant": "savings account", "when": "always"},
        {"document": "c_003", "relation": "applies", "variant": None, "when": "the card is closed"},
    ]
    assert cache["log_verification"] == [{"document": "c_003", "relation": "applies", "variant": None, "when": "the card is closed"}]


def test_no_task_file_is_read():
    source = Path(doc_records.__file__).read_text()
    assert "TASK_SET" not in source and "required_doc" not in source and "/tasks" not in source


def test_write_asks_once_per_document_and_once_more_after_a_broken_answer(onto, tmp_path, monkeypatch):
    asked = []

    def answer(model, system, user, key):
        doc_id = user.split('"')[1]
        asked.append((doc_id, "Your previous answer broke the rules" in user))
        assert "<tools>\nfile_dispute_1234 | agent | File a dispute.\n" in system
        if doc_id == DISPUTE:
            record = STEP
        elif doc_id == REFERRAL:  # the first answer names a tool the list does not have
            record = {**STEP, "home_of": ["get_referral_link"] if asked[-1][1] else ["get_referral_link_0000"]}
        else:  # never right: a quote that is not in the document
            record = {**NOTICE, "role": "criteria", "applies_to": ["file_dispute_1234"], "evidence": {**NO_QUOTES, "applies_to": "Disputes are filed with the tool."}}
        return {"content": json.dumps(record), "cost": 0.01, "usage": {}}

    monkeypatch.setattr(doc_records, "call_llm", answer)
    out = tmp_path / "doc_records.json"
    assert doc_records.write(onto, DOCS, TOOLS, "sonnet55", workers=1, out=out) == 1  # one document still fails
    saved = json.loads(out.read_text())
    assert set(saved["records"]) == {DISPUTE, REFERRAL} and saved["records"][REFERRAL]["home_of"] == ["get_referral_link"]
    assert saved["failed"] == {FAQ: ["evidence.applies_to is not copied exactly from the document"]}
    assert asked == [(DISPUTE, False), (REFERRAL, False), (REFERRAL, True), (FAQ, False), (FAQ, True)]
    assert saved["meta"]["documents"] == 3 and saved["meta"]["records"] == 2 and saved["meta"]["cost_usd"] == 0.05
    asked.clear()
    assert doc_records.write(onto, DOCS, TOOLS, "sonnet55", workers=1, out=out, ids=[DISPUTE]) == 0 and asked == [(DISPUTE, False)]


def test_the_catalog_is_the_tools_of_the_environment_without_the_wrappers():
    tools = doc_records.catalog()
    assert tools["transfer_to_human_agents"].startswith("agent | ") and tools["apply_for_credit_card"].startswith("customer | ")
    assert not any("discoverable" in name or name.startswith("example_") for name in tools)
