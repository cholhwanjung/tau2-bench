"""The ontology builder, its checks, the audit scorer and the delivery to the agent, on a small synthetic corpus."""

import copy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from experiments.tau_knowledge import ontology, ontology_audit, ontology_retrieval
from experiments.tau_knowledge.make_facts import load_docs
from experiments.tau_knowledge.ontology import (
    CQ_PATH,
    EXHAUSTIVE,
    backbone,
    build,
    candidates,
    category_of,
    family_of,
    find_tools,
    names,
    parse_records,
    run_checks,
)
from experiments.tau_knowledge.ontology_retrieval import ScopedPipeline, card, header, named_families, scope
from tau2.domains.banking_knowledge.retrieval import _scope_by_ontology, build_policy, resolve_variant
from tau2.domains.banking_knowledge.utils import KNOWLEDGE_DOCUMENTS_DIR

GENERAL = "doc_credit_cards_credit_cards_(general)"
GOLD = "doc_credit_cards_gold_rewards_card"
SILVER = "doc_credit_cards_silver_rewards_card"
BLUEST = "doc_checking_accounts_bluest_account"
DISPUTE, REFERRAL = f"{GENERAL}_001", f"{GENERAL}_002"


def doc(doc_id: str, title: str, content: str) -> dict:
    return {"id": doc_id, "title": title, "content": content}


DOCS = [
    doc(f"{GOLD}_001", "Gold Rewards Card: Fees", "Annual fee $95."),
    doc(f"{GOLD}_002", "Gold Rewards Card: Rewards", "2% cash back."),
    doc(f"{GOLD}_003", "FAQ: Gold fees", "Common questions."),
    doc(f"{GOLD}_004", "FAQ: Gold rewards", "More questions."),
    doc(f"{SILVER}_001", "Silver Rewards Card: Fees", "No annual fee."),
    doc(f"{SILVER}_002", "Silver Rewards Card: Rewards", "1% cash back."),
    doc(f"{SILVER}_003", "FAQ: Silver fees", "Common questions."),
    doc(f"{BLUEST}_001", "Bluest Account at a glance", "A checking account."),
    doc(DISPUTE, "Internal: Filing a Dispute", "Verify the customer. Use file_dispute_1234. If fraud is suspected, do not proceed."),
    doc(REFERRAL, "Referral Link (Internal)", "Give the customer get_referral_link(user_id: str). Use log_verification first."),
    doc(f"{GENERAL}_003", "FAQ: Disputes", "You can dispute a charge within 60 days."),
]
FACTS = {
    DISPUTE: (
        "### Procedure: File a dispute\n- name: File a dispute\n- trigger: Customer disputes a charge\n"
        "- preconditions:\n  - Verify the customer.\n- steps:\n  1. Use file_dispute_1234.\n"
        "- tools: file_dispute_1234 (agent)\n- exceptions:\n  - If fraud is suspected, do not proceed.\n\n"
        "### Tool: file_dispute_1234\n- name: file_dispute_1234\n- caller: agent\n- unlock_required: not stated\n"
    ),
    REFERRAL: (
        "### Procedure: Give the referral link tool\n- trigger: Customer asks for a referral link\n"
        "- steps:\n  1. Use log_verification first.\n  2. Give the customer `get_referral_link(user_id: str)`.\n\n"
        "### Tool: `get_referral_link`\n- caller: user\n\n### Tool: log_verification\n- caller: agent\n\n"
        "### Other\nNothing else.\n"
    ),
}
QUESTIONS = json.loads(CQ_PATH.read_text())


@pytest.fixture
def onto() -> dict:
    return build(DOCS, FACTS)


def by_id() -> dict:
    return {d["id"]: d for d in DOCS}


# ---- rules ----


def test_family_and_category_come_from_the_document_id():
    assert family_of(f"{GOLD}_001") == GOLD
    assert category_of(GOLD) == "credit_cards"
    assert category_of("doc_business_credit_cards_green_rewards_card") == "business_credit_cards"
    with pytest.raises(ValueError):
        category_of("doc_mortgages_fixed_rate")


def test_tool_names_need_a_suffix_or_a_typed_argument_list():
    text = "Use file_dispute_1234, then get_referral_link(user_id: str). Call log_verification and get_x() too."
    assert find_tools(text) == {"file_dispute_1234", "get_referral_link"}
    assert names("file_dispute_1234", "run file_dispute_1234.") and not names("file_dispute_1234", "refile_dispute_12345")


def test_products_are_shared_title_prefixes_or_at_a_glance_titles(onto):
    assert {p["name"] for p in onto["products"].values()} == {"Gold Rewards Card", "Silver Rewards Card", "Bluest Account"}
    # "FAQ" is shared by two Gold documents but is used in three families, so it is a kind of document.
    assert onto["products"][f"{GOLD}/Gold Rewards Card"]["documents"] == [f"{GOLD}_001", f"{GOLD}_002"]
    assert onto["families"][GENERAL]["products"] == []


def test_candidates_carry_an_internal_marker_or_name_a_tool():
    assert candidates(backbone(DOCS)) == [DISPUTE, REFERRAL]
    assert backbone(DOCS)["documents"][f"{GENERAL}_003"]["candidate"] is False


def test_rules_reproduce_the_counts_of_the_shipped_documents():
    shipped = backbone(load_docs(KNOWLEDGE_DOCUMENTS_DIR))
    assert {kind: len(nodes) for kind, nodes in shipped.items()} == {
        "families": 71, "products": 64, "procedures": 0, "tools": 48, "documents": 698,
    }
    assert len(candidates(shipped)) == 60
    assert sum(bool(f["products"]) for f in shipped["families"].values()) == 59


# ---- records ----


def test_records_keep_slot_text_and_nested_lines():
    records = parse_records(FACTS[DISPUTE])
    assert [(r["type"], r["name"]) for r in records] == [("Procedure", "File a dispute"), ("Tool", "file_dispute_1234")]
    assert records[0]["slots"]["steps"] == "  1. Use file_dispute_1234."
    assert records[0]["slots"]["exceptions"] == "  - If fraud is suspected, do not proceed."
    assert parse_records(FACTS[REFERRAL])[1]["name"] == "get_referral_link"  # backticks dropped
    assert parse_records("### Other\nfree text\n- not a slot\n")[0]["slots"] == {}


def test_build_links_procedures_tools_and_documents(onto):
    procedure = onto["procedures"][f"{DISPUTE}#1"]
    assert procedure["tools"] == ["file_dispute_1234"] and procedure["family"] == GENERAL
    assert procedure["slots"]["trigger"] == "Customer disputes a charge" and "name" not in procedure["slots"]
    assert onto["tools"]["file_dispute_1234"]["procedures"] == [f"{DISPUTE}#1"]
    assert onto["tools"]["get_referral_link"]["definitions"] == [{"document": REFERRAL, "slots": {"caller": "user"}}]
    assert onto["tool_records_outside_rules"] == [{"document": REFERRAL, "name": "log_verification"}]
    for procedure_id, node in onto["procedures"].items():
        assert sorted(node["tools"]) == sorted(t for t, tool in onto["tools"].items() if procedure_id in tool["procedures"])


# ---- checks ----


def test_checks_pass_on_a_consistent_build(onto):
    results = run_checks(onto, by_id(), FACTS, QUESTIONS)
    assert {k: r["failed"] for k, r in results.items() if "failed" in r} == {k: [] for k in [*EXHAUSTIVE, "tokens"]}
    assert results["Q10.links"]["units"] == len(DOCS) and results["Q10.links"]["unlinked_share"] == pytest.approx(4 / 11)


def test_each_check_fails_when_its_fact_is_broken(onto):
    def failed(check_id, broken, facts=FACTS):
        return run_checks(broken, by_id(), facts, QUESTIONS)[check_id]["failed"]

    dropped = {**FACTS, DISPUTE: FACTS[DISPUTE].replace("file_dispute_1234", "the dispute tool")}
    assert failed("Q2.tools", onto, dropped) == [DISPUTE]
    invented = {**FACTS, DISPUTE: FACTS[DISPUTE] + "\n### Tool: close_account_9999\n- caller: agent\n"}
    assert failed("Q2.tools", onto, invented) == [DISPUTE]

    broken = copy.deepcopy(onto)
    broken["procedures"][f"{DISPUTE}#1"]["family"] = GOLD
    assert failed("Q6.family", broken) == [f"{DISPUTE}#1"]
    broken = copy.deepcopy(onto)
    broken["tools"]["file_dispute_1234"]["documents"] = []
    assert failed("Q7.documents", broken) == ["file_dispute_1234"]
    broken = copy.deepcopy(onto)
    broken["products"][f"{GOLD}/Gold Rewards Card"]["documents"].append(f"{SILVER}_001")
    assert failed("Q8.product", broken) == [f"{GOLD}/Gold Rewards Card"]
    broken = copy.deepcopy(onto)
    broken["families"][GOLD]["products"] = []
    assert failed("Q9.members", broken) == [GOLD]
    broken = copy.deepcopy(onto)
    broken["documents"][DISPUTE]["tools"] = []
    assert failed("Q10.links", broken) == [DISPUTE]


def test_token_and_condition_word_checks_compare_records_with_the_document(onto):
    docs = by_id() | {DISPUTE: doc(DISPUTE, "Internal: Filing a Dispute", by_id()[DISPUTE]["content"] + " Wait 3 days.")}
    assert run_checks(onto, docs, FACTS, QUESTIONS)["tokens"]["failed"] == [DISPUTE]
    # The record's "unlock_required: not stated" does not stand in for the negation the document has.
    softened = {**FACTS, DISPUTE: FACTS[DISPUTE].replace("do not proceed", "proceed")}
    reported = run_checks(onto, by_id(), softened, QUESTIONS)["condition_words"]["reported"]
    assert reported == {DISPUTE: {"not": [1, 0]}}
    assert run_checks(onto, by_id(), FACTS, QUESTIONS)["condition_words"]["reported"] == {}


def test_code_and_competency_questions_name_the_same_checks():
    checks = [c for q in QUESTIONS["competency_questions"] for c in q["checks"]]
    assert {c["id"] for c in checks if c["method"] == "exhaustive"} == set(EXHAUSTIVE) == set(ontology.UNITS)
    assert {c["id"] for c in QUESTIONS["record_checks"]} == {"tokens", "condition_words"}
    audited = [c["id"] for c in QUESTIONS["audit"]["checks"]]
    assert set(audited) == {c["id"] for c in checks if c["method"] == "audit"} == set(ontology_audit.LABELS_KO)
    assert set(ontology_audit.NEEDS_A_TOOL) <= set(audited)


@pytest.mark.parametrize("module", [ontology, ontology_audit, ontology_retrieval])
def test_no_task_file_is_read(module):
    source = Path(module.__file__).read_text()
    assert "TASK_SET" not in source and "required_doc" not in source and "/tasks" not in source


# ---- audit ----


def judgments(verdicts: dict[str, str]) -> dict:
    checks = [c["id"] for c in QUESTIONS["audit"]["checks"]]
    return {
        "meta": {"competency_questions_sha256": hashlib.sha256(CQ_PATH.read_bytes()).hexdigest()},
        "judgments": {
            doc_id: {c: {"verdict": v, "reason": "missing" if v == "fail" else "", "note": ""} for c, v in zip(checks, row)}
            for doc_id, row in verdicts.items()
        },
        "seconds": {doc_id: 90 for doc_id in verdicts},
    }


def test_sample_is_fixed_by_the_frozen_seed():
    ids = [f"doc_{i:02d}" for i in range(60)]
    first, reserve = ontology_audit.sample(list(reversed(ids)), QUESTIONS["audit"])
    assert len(first) == 30 and sorted(first + reserve) == ids
    assert (first, reserve) == ontology_audit.sample(ids, QUESTIONS["audit"])


def test_score_is_pass_over_pass_plus_fail():
    result = ontology_audit.score(judgments({"a": ["pass"] * 6, "b": ["pass", "pass", "na", "pass", "fail", "na"]}))
    assert (result["pass"], result["fail"], result["not_applicable"]) == (9, 1, 2)
    assert result["accuracy"] == pytest.approx(0.9) and result["problems"] == [] and result["minutes"] == 3
    assert result["per_check"]["Q5.exceptions"]["accuracy"] == pytest.approx(0.5)
    assert result["failures"] == [{"document": "b", "check": "Q5.exceptions", "reason": "missing", "note": ""}]


def test_score_reports_what_keeps_an_audit_from_being_complete():
    data = judgments({"a": ["pass"] * 6})
    data["judgments"]["a"]["Q2.order"] = {"verdict": "fail", "reason": "", "note": ""}
    del data["judgments"]["a"]["Q3.caller"]
    data["meta"]["competency_questions_sha256"] = "other"
    assert ontology_audit.score(data)["problems"] == [
        "a Q2.order: fail without a reason",
        "a Q3.caller: not judged",
        "the judgments were made against another competency_questions.json",
    ]


def test_sheet_template_has_one_data_slot():
    assert ontology_audit.TEMPLATE_PATH.read_text().count("__DATA__") == 1


# ---- model judges ----


def audited(doc_id: str, tools: list[str]) -> dict:
    """A document as a judge gets it."""
    return {
        **by_id()[doc_id],
        "tools": tools,
        "prefilled_na": [] if tools else list(ontology_audit.NEEDS_A_TOOL),
        "records": [{"type": r["type"], "name": r["name"], "text": r["text"]} for r in parse_records(FACTS[doc_id])],
    }


def judged(document: dict, changed: dict | None = None) -> dict:
    """A judge's verdicts for one document: every check it has to judge passes, except those in `changed`."""
    row = {
        c["id"]: {"verdict": "pass", "reason": "", "note": "", "document_quote": "", "record_quote": ""}
        for c in QUESTIONS["audit"]["checks"]
        if c["id"] not in document["prefilled_na"]
    }
    for check_id, judgment in (changed or {}).items():
        row[check_id] = {**row[check_id], **judgment}
    return row


def test_each_pass_gives_every_document_to_one_judge():
    ids = [f"doc_{i:02d}" for i in range(30)]
    first, second = ontology_audit.judge_batches(ids, 1), ontology_audit.judge_batches(ids, 2)
    assert [len(batch) for batch in first] == [8, 8, 8, 6] and sum(first, []) == ids
    assert sorted(sum(second, [])) == ids and second != first
    assert second == ontology_audit.judge_batches(ids, 2)


def test_a_judge_gets_the_instructions_the_documents_and_every_record():
    text = ontology_audit.render_bundle(QUESTIONS, [audited(DISPUTE, ["file_dispute_1234"]), audited(REFERRAL, [])])
    assert "{checks}" not in text and all(c["pass"] in text for c in QUESTIONS["audit"]["checks"])
    assert "checks to judge: Q9.procedure_present, Q2.order, Q3.caller, Q4.preconditions, Q5.exceptions, Q7.unlock\n" in text
    assert "checks to judge: Q9.procedure_present, Q2.order, Q4.preconditions, Q5.exceptions\n" in text
    assert "Verify the customer. Use file_dispute_1234." in text and text.count("| Procedure | counts]") == 2
    assert "| Other | does not count]\n### Other\nNothing else." in text


def test_a_judges_file_is_checked_against_the_texts():
    document = audited(DISPUTE, ["file_dispute_1234"])
    fail = {"verdict": "fail", "reason": "wrong", "note": "The order is changed.", "document_quote": "Internal: Filing a Dispute", "record_quote": "1. Use  file_dispute_1234."}
    rows, problems = ontology_audit.check_batch({"judgments": {DISPUTE: judged(document, {"Q2.order": fail})}}, [document], QUESTIONS)
    assert problems == [] and rows[DISPUTE]["Q2.order"]["reason"] == "wrong" and rows[DISPUTE]["Q4.preconditions"]["verdict"] == "pass"

    bad = judged(document, {
        "Q2.order": {"verdict": "fail", "note": "The order is changed."},
        "Q3.caller": {"verdict": "na"},
        "Q4.preconditions": {"document_quote": "Verify the caller."},
        "Q5.exceptions": {"record_quote": "Transfer to a supervisor."},
    })
    del bad["Q7.unlock"]
    assert ontology_audit.check_batch({"judgments": {DISPUTE: bad}}, [document], QUESTIONS)[1] == [
        f"{DISPUTE} Q2.order: fail without a reason",
        f"{DISPUTE} Q3.caller: na without a note",
        f"{DISPUTE} Q4.preconditions: document_quote does not occur in the text",
        f"{DISPUTE} Q5.exceptions: record_quote does not occur in the text",
        f"{DISPUTE} Q7.unlock: no verdict",
    ]


def test_a_document_without_a_tool_gets_caller_and_unlock_by_rule():
    document = audited(REFERRAL, [])
    rows, problems = ontology_audit.check_batch({"judgments": {REFERRAL: judged(document)}}, [document], QUESTIONS)
    assert problems == [] and {c for c, j in rows[REFERRAL].items() if j.get("prefilled")} == set(ontology_audit.NEEDS_A_TOOL)
    assert ontology_audit.score({"meta": judgments({})["meta"], "judgments": rows})["not_applicable"] == 2


def test_two_passes_combine_to_the_more_severe_verdict():
    def one(verdict: str, note: str = "") -> dict:
        return {"verdict": verdict, "reason": "wrong" if verdict == "fail" else "", "note": note, "document_quote": "", "record_quote": ""}

    by_rule = {"verdict": "na", "reason": "", "note": "", "prefilled": True}
    first = {"a": {"Q2.order": one("pass"), "Q4.preconditions": one("pass"), "Q5.exceptions": one("na", "no procedure"), "Q3.caller": by_rule}}
    second = {"a": {"Q2.order": one("pass"), "Q4.preconditions": one("fail", "a changed number"), "Q5.exceptions": one("pass"), "Q3.caller": by_rule}}
    final, agreement = ontology_audit.combine(first, second)
    assert {c: j["verdict"] for c, j in final["a"].items()} == {"Q2.order": "pass", "Q4.preconditions": "fail", "Q5.exceptions": "na", "Q3.caller": "na"}
    assert final["a"]["Q4.preconditions"]["reason"] == "wrong" and final["a"]["Q4.preconditions"]["passes"] == ["pass", "fail"]
    assert (agreement["judged"], agreement["agreed"]) == (3, 1) and agreement["per_check"]["Q2.order"] == 1.0
    assert [(d["check"], d["pass_1"], d["pass_2"]) for d in agreement["disagreements"]] == [("Q4.preconditions", "pass", "fail"), ("Q5.exceptions", "na", "pass")]


# ---- delivery ----


def test_a_query_names_the_families_of_the_longest_product_names(onto):
    onto["products"][f"{GOLD}/Gold"] = {"name": "Gold", "family": BLUEST, "documents": []}
    onto["products"][f"{SILVER}/Silver (personal)"] = {"name": "Silver (personal)", "family": SILVER, "documents": []}
    assert named_families(onto, "fees of the gold rewards card") == {GOLD}  # "Gold" alone sits inside the longer name
    assert named_families(onto, "is Gold good?") == {BLUEST}
    assert named_families(onto, "Silver fees") == {SILVER}  # the parenthetical is optional
    assert named_families(onto, "Golden years, silverware") == set()


def test_scope_swaps_only_documents_of_other_products(onto):
    ranked = [f"{SILVER}_001", DISPUTE, f"{SILVER}_002", f"{BLUEST}_001", f"{GOLD}_002", f"{GENERAL}_003", f"{GOLD}_001", f"{GOLD}_003"]
    assert scope(onto, "how to dispute a charge", ranked, 4) == ranked[:4]
    # Gold documents replace the lowest-ranked documents of other products; the procedure document stays.
    assert scope(onto, "Gold Rewards Card fees", ranked, 4) == [f"{GOLD}_002", f"{GOLD}_001", f"{GOLD}_003", DISPUTE]
    assert scope(onto, "Gold Rewards Card fees", ranked, 4, max_swaps=1) == [f"{GOLD}_002", f"{SILVER}_001", DISPUTE, f"{SILVER}_002"]
    # Nothing to replace when the top results hold no document of another product.
    assert scope(onto, "Gold Rewards Card fees", [DISPUTE, REFERRAL, f"{GOLD}_001"], 2) == [DISPUTE, REFERRAL]


def test_header_says_what_a_document_describes(onto):
    assert header(onto, f"{GOLD}_001") == "[family: gold rewards card | category: credit cards | product: Gold Rewards Card]"
    assert header(onto, DISPUTE) == "[family: credit cards (general) | category: credit cards | procedures: File a dispute]"


def test_card_lists_products_and_procedures_and_names_no_tool(onto):
    text = card(onto)
    assert "- credit cards. products: Gold Rewards Card; Silver Rewards Card. topics: credit cards (general)" in text
    assert "- File a dispute: Customer disputes a charge" in text
    assert not any(tool in text for tool in onto["tools"])
    onto["procedures"][f"{DISPUTE}#1"]["slots"]["trigger"] = "After file_dispute_1234 fails"
    assert "- File a dispute\n" in card(onto)  # a trigger that names a tool is left out
    onto["procedures"][f"{DISPUTE}#1"]["name"] = "Run file_dispute_1234"
    with pytest.raises(ValueError):
        card(onto)


class FakePipeline:
    def __init__(self, ranked, postprocessors=()):
        self.ranked, self.postprocessors, self.retrievers = ranked, list(postprocessors), [SimpleNamespace(top_k=4)]
        self.retriever_top_k = None

    def set_overrides(self, retriever_top_k=None, postprocessor_top_k=None):
        self.retriever_top_k = retriever_top_k

    def retrieve(self, query, return_timing=False):
        return SimpleNamespace(results=[(d, 1 - i / 10) for i, d in enumerate(self.ranked)], timing="t")

    def get_document_title(self, doc_id):
        return f"title of {doc_id}"

    def get_document_content(self, doc_id):
        return f"content of {doc_id}"


@pytest.fixture
def ontology_dir(tmp_path, onto) -> Path:
    (tmp_path / "ontology.json").write_text(json.dumps(onto))
    return tmp_path


def test_scoped_pipeline_ranks_every_document_then_scopes(ontology_dir):
    ranked = [f"{SILVER}_001", DISPUTE, f"{SILVER}_002", f"{BLUEST}_001", f"{GOLD}_002", f"{GOLD}_001"]
    inner = FakePipeline(ranked)
    pipeline = ScopedPipeline(inner, ontology_dir)
    assert inner.retriever_top_k == len(DOCS)
    result = pipeline.retrieve("Gold Rewards Card fees", return_timing=True)
    assert result.timing == "t"
    assert result.results == [(f"{GOLD}_002", 0.6), (f"{GOLD}_001", 0.5), (f"{SILVER}_001", 1.0), (DISPUTE, 0.9)]
    assert [d for d, _ in pipeline.retrieve("unrelated", top_k=2)] == ranked[:2]
    assert pipeline.get_document_title(DISPUTE) == f"title of {DISPUTE}"
    assert pipeline.get_document_content(DISPUTE) == f"{header(json.loads((ontology_dir / 'ontology.json').read_text()), DISPUTE)}\ncontent of {DISPUTE}"
    with pytest.raises(ValueError):
        ScopedPipeline(FakePipeline(ranked, postprocessors=["reranker"]), ontology_dir)


def test_retrieval_variant_takes_an_ontology_dir(ontology_dir, onto):
    plain = resolve_variant("openai_embeddings")
    scoped = resolve_variant("openai_embeddings", ontology_dir=str(ontology_dir))
    assert plain.ontology_dir is None and scoped.ontology_dir == ontology_dir
    assert build_policy(scoped, None) == build_policy(plain, None).rstrip() + "\n\n" + card(onto) + "\n"
    inner = FakePipeline([])
    assert _scope_by_ontology(plain, inner) is inner
    assert isinstance(_scope_by_ontology(scoped, inner), ScopedPipeline)
    with pytest.raises(ValueError):
        resolve_variant("no_knowledge", ontology_dir=str(ontology_dir))
