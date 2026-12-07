"""Search-result formats (result_formats.py): what each format shows, what KB_open returns, the retrieval hook."""

import json
from types import SimpleNamespace

import pytest

from experiments.tau_knowledge.ontology_retrieval import ScopedPipeline, header
from experiments.tau_knowledge.result_formats import (
    LISTED,
    READING_RULE,
    RECEIVED,
    RECORD,
    WHEN_FILE,
    FormattedPipeline,
    KnowledgeToolsWithKBOpen,
    records,
    toolkit_class,
)
from experiments.tau_knowledge.tests.test_ontology import (  # noqa: F401  (onto and ontology_dir are fixtures)
    BLUEST,
    DISPUTE,
    GOLD,
    SILVER,
    FakePipeline,
    onto,
    ontology_dir,
)
from tau2.domains.banking_knowledge.retrieval import _scope_by_ontology, build_policy, resolve_variant
from tau2.domains.banking_knowledge.retrieval_mixins import _run_kb_search
from tau2.domains.banking_knowledge.retrieval_toolkits import KnowledgeToolsWithKBSearch

RANKED = [f"{SILVER}_001", DISPUTE, f"{SILVER}_002", f"{BLUEST}_001", f"{GOLD}_002", f"{GOLD}_001"]
QUERY = "unrelated"  # names no product, so the fake's ranking is returned as it is, four at a time


class TimedPipeline(FakePipeline):
    """FakePipeline with the timing fields the stock result formatter prints."""

    def retrieve(self, query, return_timing=False):
        result = super().retrieve(query, return_timing)
        result.timing = SimpleNamespace(retrieval_ms=1.0, postprocessing_ms=0.0, total_ms=1.0)
        return result


def shown(pipeline, query=QUERY, top_k=None) -> dict[str, str]:
    """What one search shows: document id -> the text under Content."""
    return {doc_id: pipeline.get_document_content(doc_id) for doc_id, _ in pipeline.retrieve(query, top_k=top_k)}


def test_records_render_the_slots_of_every_procedure_of_a_document(onto):
    assert records(onto, DISPUTE) == (
        "Procedure: File a dispute\ntrigger: Customer disputes a charge\npreconditions: - Verify the customer.\n"
        "steps: 1. Use file_dispute_1234.\ntools: file_dispute_1234 (agent)\nexceptions: - If fraud is suspected, do not proceed."
    )
    assert records(onto, f"{GOLD}_001") == ""
    onto["procedures"][f"{DISPUTE}#1"]["slots"]["steps"] = "  1. Verify.\n  2. Use file_dispute_1234."
    assert "steps:\n  1. Verify.\n  2. Use file_dispute_1234.\ntools:" in records(onto, DISPUTE)


def test_pointer_shows_a_document_once(ontology_dir, onto):
    plain, pipeline = ScopedPipeline(FakePipeline(RANKED), ontology_dir), FormattedPipeline(FakePipeline(RANKED), ontology_dir, "pointer")
    first = shown(pipeline)
    assert list(first) == RANKED[:4]
    assert first == {doc_id: plain.get_document_content(doc_id) for doc_id in RANKED[:4]}  # the text an arm without a format shows
    again = shown(pipeline, top_k=5)
    assert [again[doc_id] for doc_id in RANKED[:4]] == [f"{header(onto, doc_id)} {RECEIVED}" for doc_id in RANKED[:4]]
    assert again[RANKED[4]] == plain.get_document_content(RANKED[4])


def test_top3_gives_the_text_of_the_first_three_documents(ontology_dir, onto):
    inner = FakePipeline(RANKED)
    plain, pipeline = ScopedPipeline(FakePipeline(RANKED), ontology_dir), FormattedPipeline(inner, ontology_dir, "top3")
    first = shown(pipeline)
    assert [first[doc_id] for doc_id in RANKED[:3]] == [plain.get_document_content(doc_id) for doc_id in RANKED[:3]]
    assert first[RANKED[3]] == f"{header(onto, RANKED[3])} {LISTED}"
    inner.ranked = [RANKED[3], RANKED[4], RANKED[0], RANKED[5]]  # the listed document now ranks first
    second = shown(pipeline)
    assert second[RANKED[3]] == plain.get_document_content(RANKED[3])
    assert second[RANKED[4]] == plain.get_document_content(RANKED[4])
    assert second[RANKED[0]] == f"{header(onto, RANKED[0])} {RECEIVED}"
    assert second[RANKED[5]] == f"{header(onto, RANKED[5])} {LISTED}"


def test_open_returns_the_text_and_counts_as_received(ontology_dir, onto):
    plain, pipeline = ScopedPipeline(FakePipeline(RANKED), ontology_dir), FormattedPipeline(FakePipeline(RANKED), ontology_dir, "top3")
    listed = RANKED[3]
    assert shown(pipeline)[listed].endswith(LISTED)
    opened = pipeline.open([listed, "doc_nowhere_001"])
    assert opened == (
        f"title of {listed}\n   ID: {listed}\n   Content: {plain.get_document_content(listed)}\n\n"
        "doc_nowhere_001\n   No document has this ID. Use an ID from a search result.\n"
    )
    assert shown(pipeline)[listed] == f"{header(onto, listed)} {RECEIVED}"
    assert pipeline.open(RANKED[5]).startswith(f"title of {RANKED[5]}\n")  # one ID instead of a list
    assert pipeline.open([]) == "No document ID was given."


def test_records_shows_no_document_text(ontology_dir, onto):
    pipeline = FormattedPipeline(FakePipeline(RANKED), ontology_dir, "records")
    first = shown(pipeline)
    assert not any("content of" in text for text in first.values())
    assert first[DISPUTE] == f"{header(onto, DISPUTE)} {RECORD}\n{records(onto, DISPUTE)}"
    assert first[RANKED[0]] == f"{header(onto, RANKED[0])} {LISTED}"
    second = shown(pipeline)
    assert second[DISPUTE] == f"{header(onto, DISPUTE)} {RECEIVED}"
    assert second[RANKED[0]] == f"{header(onto, RANKED[0])} {LISTED}"  # nothing of it was shown, so it is listed again
    assert f"content of {RANKED[0]}" in pipeline.open([RANKED[0]])
    assert shown(pipeline)[RANKED[0]] == f"{header(onto, RANKED[0])} {RECEIVED}"


def test_retrieval_variant_takes_a_result_format(ontology_dir):
    plain = resolve_variant("openai_embeddings", ontology_dir=str(ontology_dir))
    top3 = resolve_variant("openai_embeddings", ontology_dir=str(ontology_dir), result_format="top3")
    assert plain.result_format is None and top3.result_format == "top3"
    assert type(_scope_by_ontology(plain, FakePipeline([]))) is ScopedPipeline
    assert isinstance(_scope_by_ontology(top3, FakePipeline([])), FormattedPipeline)
    with pytest.raises(ValueError):  # the formats use the ontology's lines
        resolve_variant("openai_embeddings", result_format="top3")
    with pytest.raises(ValueError):  # a variant with grep would get no KB_open
        resolve_variant("openai_embeddings_grep", ontology_dir=str(ontology_dir), result_format="top3")
    with pytest.raises(ValueError):
        _scope_by_ontology(resolve_variant("openai_embeddings", ontology_dir=str(ontology_dir), result_format="top5"), FakePipeline([]))


def test_only_the_formats_that_list_documents_get_the_open_tool(ontology_dir):
    assert toolkit_class("pointer") is KnowledgeToolsWithKBSearch
    assert toolkit_class("top3") is toolkit_class("records") is KnowledgeToolsWithKBOpen
    tools = KnowledgeToolsWithKBOpen(None, FormattedPipeline(TimedPipeline(RANKED), ontology_dir, "top3"))
    assert {"KB_search", "KB_open"} <= set(tools.get_tools())
    assert "KB_open" not in KnowledgeToolsWithKBSearch(None, None).get_tools()
    assert not tools.tool_mutates_state("KB_open")  # the grader's replay skips it, as it skips KB_search
    schema = tools.get_tools()["KB_open"].openai_schema["function"]
    assert schema["parameters"]["properties"]["doc_ids"]["type"] == "array" and schema["parameters"]["required"] == ["doc_ids"]
    result = tools.KB_search(QUERY)
    assert result.startswith(f"1. title of {RANKED[0]}\n   ID: {RANKED[0]}\n   Score: 1.0000\n   Content: [family: silver rewards card")
    assert result.count(LISTED) == 1 and f"content of {RANKED[3]}" not in result
    assert f"content of {RANKED[3]}" in tools.KB_open([RANKED[3]])


def test_pointer_leaves_a_first_search_as_it_was(ontology_dir):
    """An arm with the pointer format returns, for documents it has not shown, the text of the arm without a format."""
    before = _run_kb_search(ScopedPipeline(TimedPipeline(RANKED), ontology_dir), QUERY)
    pipeline = FormattedPipeline(TimedPipeline(RANKED), ontology_dir, "pointer")
    assert _run_kb_search(pipeline, QUERY) == before
    assert _run_kb_search(pipeline, QUERY).count(RECEIVED) == 4


def test_a_full_text_budget_delays_the_format(ontology_dir, onto):
    """Below the budget a search returns what the arm without a format returns; from then on the format applies."""
    plain = ScopedPipeline(TimedPipeline(RANKED), ontology_dir)
    full = _run_kb_search(plain, QUERY)
    one_search = sum(len(plain.get_document_content(doc_id)) for doc_id in RANKED[:4])  # the text under Content
    inner = TimedPipeline(RANKED)
    pipeline = FormattedPipeline(inner, ontology_dir, "top3", full_text_budget=one_search + 1)
    assert _run_kb_search(pipeline, QUERY) == full  # nothing received yet
    assert _run_kb_search(pipeline, QUERY) == full  # one search received: still below the budget, repeats in full
    inner.ranked = [RANKED[4], RANKED[0], RANKED[1], RANKED[5]]
    late = shown(pipeline)  # the budget is reached: top3, and what came in full before counts as received
    assert late[RANKED[4]] == plain.get_document_content(RANKED[4])
    assert [late[doc_id] for doc_id in RANKED[:2]] == [f"{header(onto, doc_id)} {RECEIVED}" for doc_id in RANKED[:2]]
    assert late[RANKED[5]] == f"{header(onto, RANKED[5])} {LISTED}"


def test_opened_text_counts_toward_the_budget(ontology_dir, onto):
    plain = ScopedPipeline(TimedPipeline(RANKED), ontology_dir)
    budget = len(plain.get_document_content(RANKED[0]))
    untouched = FormattedPipeline(TimedPipeline(RANKED), ontology_dir, "pointer", full_text_budget=budget)
    assert _run_kb_search(untouched, QUERY) == _run_kb_search(plain, QUERY)
    pipeline = FormattedPipeline(TimedPipeline(RANKED), ontology_dir, "pointer", full_text_budget=budget)
    pipeline.open([RANKED[0]])
    first = shown(pipeline)
    assert first[RANKED[0]] == f"{header(onto, RANKED[0])} {RECEIVED}"
    assert first[RANKED[1]] == plain.get_document_content(RANKED[1])


def test_retrieval_variant_takes_a_full_text_budget(ontology_dir):
    before = _run_kb_search(ScopedPipeline(TimedPipeline(RANKED), ontology_dir), QUERY)
    late = resolve_variant("openai_embeddings", ontology_dir=str(ontology_dir), result_format="top3", full_text_budget=150_000)
    assert late.full_text_budget == 150_000
    assert resolve_variant("openai_embeddings", ontology_dir=str(ontology_dir), result_format="top3").full_text_budget is None
    assert _run_kb_search(_scope_by_ontology(late, TimedPipeline(RANKED)), QUERY) == before
    assert toolkit_class(late.result_format) is KnowledgeToolsWithKBOpen  # the tool list does not change mid-conversation
    with pytest.raises(ValueError):  # the budget delays a format, so it needs one
        resolve_variant("openai_embeddings", ontology_dir=str(ontology_dir), full_text_budget=150_000)


def test_listed_gives_no_document_text(ontology_dir, onto):
    pipeline = FormattedPipeline(FakePipeline(RANKED), ontology_dir, "listed")
    assert shown(pipeline) == {doc_id: f"{header(onto, doc_id)} {LISTED}" for doc_id in RANKED[:4]}  # no text, no procedure record
    assert f"content of {RANKED[0]}" in pipeline.open([RANKED[0]])
    again = shown(pipeline)
    assert again[RANKED[0]] == f"{header(onto, RANKED[0])} {RECEIVED}"
    assert again[RANKED[1]] == f"{header(onto, RANKED[1])} {LISTED}"
    assert toolkit_class("listed") is toolkit_class("when") is KnowledgeToolsWithKBOpen


def test_when_adds_the_line_that_says_when_to_open(ontology_dir, onto):
    (ontology_dir / WHEN_FILE).write_text(json.dumps({"lines": {RANKED[0]: "the customer asks which purchases earn travel rewards"}}))
    pipeline = FormattedPipeline(FakePipeline(RANKED), ontology_dir, "when")
    first = shown(pipeline)
    assert first[RANKED[0]] == f"{header(onto, RANKED[0])} Open when: the customer asks which purchases earn travel rewards {LISTED}"
    assert first[RANKED[1]] == f"{header(onto, RANKED[1])} {LISTED}"  # a document without a line is listed as in "listed"
    assert not any("content of" in text for text in first.values())
    pipeline.open([RANKED[0]])
    assert shown(pipeline)[RANKED[0]] == f"{header(onto, RANKED[0])} {RECEIVED}"


def test_when_needs_the_file_of_lines(ontology_dir):
    with pytest.raises(FileNotFoundError, match="when_lines"):
        FormattedPipeline(FakePipeline(RANKED), ontology_dir, "when")


def test_when_rule_shows_what_when_shows(ontology_dir):
    (ontology_dir / WHEN_FILE).write_text(json.dumps({"lines": {RANKED[0]: "the customer asks which purchases earn travel rewards"}}))
    when, rule = (FormattedPipeline(FakePipeline(RANKED), ontology_dir, name) for name in ("when", "when_rule"))
    assert shown(rule) == shown(when)  # the rule is stated in the prompt and the tools: a search result does not change
    assert rule.open([RANKED[0]]) == when.open([RANKED[0]])
    assert shown(rule) == shown(when)


def test_when_rule_describes_the_tools_for_a_list_without_text(ontology_dir):
    (ontology_dir / WHEN_FILE).write_text(json.dumps({"lines": {}}))
    assert toolkit_class("when") is KnowledgeToolsWithKBOpen  # the arms that were run keep the descriptions they had
    tools = toolkit_class("when_rule")(None, FormattedPipeline(TimedPipeline(RANKED), ontology_dir, "when_rule"))
    described = {name: tool.openai_schema["function"]["description"] for name, tool in tools.get_tools().items()}
    assert "a list of documents, not their text" in described["KB_search"] and "KB_open" in described["KB_search"]
    assert "lists documents without their text" in described["KB_open"] and "some documents only" not in described["KB_open"]
    assert not tools.tool_mutates_state("KB_search") and not tools.tool_mutates_state("KB_open")  # the grader's replay skips both
    assert tools.get_tools()["KB_open"].openai_schema["function"]["parameters"]["required"] == ["doc_ids"]
    assert tools.KB_search(QUERY).count(LISTED) == 4 and f"content of {RANKED[0]}" in tools.KB_open([RANKED[0]])


def test_the_policy_states_the_reading_rule_for_when_rule_only(ontology_dir):
    (ontology_dir / WHEN_FILE).write_text(json.dumps({"lines": {}}))
    policy = lambda **kwargs: build_policy(resolve_variant("openai_embeddings", ontology_dir=str(ontology_dir), **kwargs), None)
    assert policy(result_format="when") == policy(result_format="listed") == policy()  # the arms that were run keep their prompt
    assert policy(result_format="when_rule") == policy().rstrip() + "\n\n" + READING_RULE + "\n"
    assert "`KB_open`" in READING_RULE and "in full" in READING_RULE and "Open when" in READING_RULE
