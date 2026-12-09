"""The step classifier and the delivery from the document records (doc_delivery.py), with the model scripted."""

import json
from pathlib import Path

from experiments.tau_knowledge import doc_delivery
from experiments.tau_knowledge.doc_delivery import Catalog, cache, empty, given, replay, request_documents, take, turns
from tau2.user.user_simulator_base import STOP

ATM = "The customer disputes an ATM withdrawal."
record = lambda role, home=(), applies=(), variant=None, when="always": {"role": role, "home_of": list(home), "applies_to": list(applies), "variant": variant, "when": when, "evidence": {}}
RECORDS = {
    "open_001": record("step", ["open_account_1"], ["move_money_2"], "personal checking account"),
    "open_002": record("step", ["open_account_1"], variant="business savings account"),
    "dispute_003": record("step", ["file_dispute_3"]),
    "credit_004": record("criteria", applies=["file_dispute_3"]),
    "atm_005": record("criteria", applies=["file_dispute_3", "move_money_2"], when=ATM),
    "faq_006": record("notice"),
}
TOOLS = {"open_account_1": "agent | Open an account.", "file_dispute_3": "agent | File a dispute.", "move_money_2": "agent | Move money."}
TITLES = {doc: f"Title of {doc}" for doc in RECORDS}
CATALOG = Catalog(cache(RECORDS), TOOLS, TITLES)
QUOTABLE = "i want to dispute a charge and open a business savings account. the atm gave me less cash"
item = lambda name, quote: {"id": name, "quote": quote}


def test_the_cache_lists_for_each_tool_its_instruction_and_the_documents_that_govern_it():
    entries = cache(RECORDS)
    assert entries["open_account_1"] == {"home": {"open_001": "personal checking account", "open_002": "business savings account"}, "always": [], "when": {}}
    assert entries["file_dispute_3"] == {"home": {"dispute_003": None}, "always": ["credit_004"], "when": {"atm_005": ATM}}
    assert entries["move_money_2"] == {"home": {}, "always": [], "when": {"atm_005": ATM}}  # not open_001: a step document lists there what its procedure calls
    assert set(entries) == {"open_account_1", "file_dispute_3", "move_money_2"}


def test_the_classifier_is_shown_steps_kinds_and_conditions_under_short_ids():
    assert CATALOG.steps == {"S01": "file_dispute_3", "S02": "move_money_2", "S03": "open_account_1"}
    assert CATALOG.kinds == {"S03.K1": ("open_account_1", "open_001"), "S03.K2": ("open_account_1", "open_002")}
    assert CATALOG.conditions == {"C01": "atm_005"}
    steps = CATALOG.system.split("<steps>\n")[-1].split("\n</steps>")[0].splitlines()
    assert steps == ["S01 | file_dispute_3 | agent | File a dispute. | Title of dispute_003", "S02 | move_money_2 | agent | Move money.",
                     "S03 | open_account_1 | agent | Open an account.", "    S03.K1 | personal checking account", "    S03.K2 | business savings account"]
    assert f"<conditions>\nC01 | S01, S02 | {ATM}\n</conditions>" in CATALOG.system


def test_a_selection_needs_a_known_id_and_a_phrase_of_the_customer_or_the_records():
    state = empty()
    answer = {"steps": [item("S01", "dispute a charge"), item("S09", "dispute a charge"), item("S02", "move my money")],
              "kinds": [item("S03.K2", "business savings account")], "conditions": [item("C01", "The ATM  gave me less cash"), item("C01", "")]}
    assert take(answer, CATALOG, state, QUOTABLE, 1) == ["steps: unknown id", "steps: quote not found", "conditions: quote not found", "kinds: step not selected"]
    assert state == {"steps": {"file_dispute_3": 1}, "kinds": {}, "named": {}, "conditions": {"atm_005": 1}, "cases": {}, "questions": {}}
    later = {"kinds": [item("S03.K2", "business savings account"), item("S03.K1", "open a business")], "steps": [item("S03", "open a business savings account"), item("S01", "dispute")]}
    assert take(later, CATALOG, state, QUOTABLE, 2) == []  # the kind's step comes in the same answer; what is selected stays as it was
    assert state == {"steps": {"file_dispute_3": 1, "open_account_1": 2}, "kinds": {"open_account_1": "open_002"}, "named": {"open_account_1": ["open_002", "open_001"]},
                     "conditions": {"atm_005": 1}, "cases": {}, "questions": {}}  # the first kind is the one the classifier is shown; every named kind is kept
    assert doc_delivery.selected(CATALOG, state) == "steps: S01, S03 (S03.K2)\nconditions: C01"
    assert take({"steps": "S01", "kinds": [3]}, CATALOG, state, QUOTABLE, 3) == ["kinds: unknown id"]  # a broken answer selects nothing


def test_what_is_selected_becomes_documents():
    entries = cache(RECORDS)
    assert given(entries, empty()) == set()
    assert given(entries, {"steps": {"file_dispute_3": 1}, "kinds": {}, "conditions": {}}) == {"dispute_003", "credit_004"}
    assert given(entries, {"steps": {"file_dispute_3": 1}, "kinds": {}, "conditions": {"atm_005": 2}}) == {"dispute_003", "credit_004", "atm_005"}
    assert given(entries, {"steps": {}, "kinds": {}, "conditions": {"atm_005": 1}}) == set()  # a condition without one of its steps gives nothing
    assert given(entries, {"steps": {"open_account_1": 1}, "kinds": {}, "conditions": {}}) == set()  # several instructions: none while the kind is unknown
    assert given(entries, {"steps": {"open_account_1": 1}, "kinds": {"open_account_1": "open_002"}, "conditions": {}}) == {"open_002"}


def conversation() -> dict:
    call = lambda call_id, name: {"id": call_id, "name": name, "arguments": {}}
    result = lambda call_id, text, requestor="assistant": {"role": "tool", "id": call_id, "content": text, "requestor": requestor}
    return {"task_id": "task_x", "trial": 2, "messages": [
        {"role": "assistant", "content": "Hi! How can I help you today?"},
        {"role": "user", "content": "I want to dispute a charge."},
        {"role": "assistant", "tool_calls": [call("c1", "KB_search"), call("c2", "get_accounts"), call("c3", "unlock_discoverable_agent_tool")]},
        result("c1", "1. Some document\n   ID: dispute_003\n"), result("c2", '{"accounts":\n [{"type": "business savings"}]}'), result("c3", "Tool unlocked"),
        {"role": "assistant", "content": "Which charge? " + "x" * 700},
        {"role": "user", "tool_calls": [call("c4", "submit_form")]}, result("c4", "Form submitted", "user"),
        {"role": "user", "content": "The   ATM gave me less cash."},
        {"role": "assistant", "content": "Done."},
        {"role": "user", "content": f"Thanks. {STOP}"},
    ]}


def test_a_conversation_is_read_as_customer_utterances_with_what_came_before_each():
    first, second = turns(conversation())  # the closing message never reaches the agent
    assert first == {"since": [("agent", "Hi! How can I help you today?")], "customer": "I want to dispute a charge."}
    assert second["customer"] == "The   ATM gave me less cash."
    assert [who for who, _ in second["since"]] == ["records", "agent"]  # no search result, no tool listing, nothing of the customer's own tools
    assert second["since"][0][1] == '{"accounts":\n [{"type": "business savings"}]}'


def test_replay_asks_once_per_utterance_and_keeps_what_each_one_selected():
    asked = []

    def scripted(system, user):
        asked.append(user)
        answers = [{"steps": [item("S01", "dispute a charge")], "kinds": [], "conditions": []},
                   {"steps": [item("S03", "business savings")], "kinds": [item("S03.K2", "business savings")], "conditions": [item("C01", "ATM gave me less cash"), item("C01", "which charge?")]}]
        assert system == CATALOG.system
        return {"content": "Here it is:\n" + json.dumps(answers[len(asked) - 1]), "cost": 0.002, "billed": 0.002, "prompt_tokens": 900, "completion_tokens": 40, "cached_tokens": 800}

    row = replay(conversation(), CATALOG, scripted)
    assert asked[0] == ("<conversation>\n(nothing before the newest part)\n</conversation>\n\n<selected>\nsteps: none\nconditions: none\n</selected>\n\n"
                        "<newest>\nagent: Hi! How can I help you today?\ncustomer: I want to dispute a charge.\n</newest>")
    earlier, rest = asked[1].split("\n</conversation>\n\n")
    assert earlier == "<conversation>\nagent: Hi! How can I help you today?\ncustomer: I want to dispute a charge."
    assert rest.startswith('<selected>\nsteps: S01\nconditions: none\n</selected>\n\n<newest>\nrecords: {"accounts": [{"type": "business savings"}]}\nagent: Which charge? xxx')
    assert rest.endswith(" ...\ncustomer: The ATM gave me less cash.\n</newest>") and len(rest.split("agent: ")[1].split("\n")[0]) == doc_delivery.AGENT + 4
    assert (row["task"], row["trial"]) == ("task_x", 2)
    first, second = row["turns"]
    assert (first["steps"], first["kinds"], first["conditions"], first["given"], first["discarded"]) == (["file_dispute_3"], {}, [], ["credit_004", "dispute_003"], [])
    assert (second["steps"], second["kinds"], second["conditions"]) == (["open_account_1"], {"open_account_1": "open_002"}, ["atm_005"])
    assert second["given"] == ["atm_005", "open_002"] and second["discarded"] == ["conditions: quote not found"]  # the agent's words are no source
    assert second["cost"] == 0.002 and second["cached_tokens"] == 800


def test_a_quote_of_the_agent_selects_nothing():
    only_agent = lambda system, user: {"content": json.dumps({"steps": [item("S02", "How can I help you today")]}), "cost": 0.0, "billed": 0.0}
    row = replay(conversation(), CATALOG, only_agent)
    assert [turn["steps"] for turn in row["turns"]] == [[], []] and row["turns"][0]["discarded"] == ["steps: quote not found"]


REQUEST_TOOLS = {**TOOLS, "get_cards_4": "agent | Read the customer's cards.", "apply_for_card": "customer | Apply for a card."}
WHEN = {"file_dispute_3": {"when": "the customer disputes a charge", "not_when": "a cash back dispute: apply_for_card"}, "apply_for_card": {"when": "the customer applies for a card", "not_when": ""}}


def test_the_request_catalog_lists_no_look_up_and_no_condition():
    records = {**RECORDS, "cards_007": record("lookup", ["get_cards_4"])}
    request = Catalog(cache(records), REQUEST_TOOLS, {**TITLES, "cards_007": "Title of cards_007"}, request=True)
    assert request.steps == {"S01": "file_dispute_3", "S02": "move_money_2", "S03": "open_account_1"} and request.conditions == {}
    assert "<conditions>" not in request.system and '{"steps": [], "kinds": []}' in request.system
    assert doc_delivery.selected(request, {"steps": {"file_dispute_3": 1}, "kinds": {}, "conditions": {}}) == "steps: S01"


def test_every_tool_gives_a_request_a_step_of_its_own_even_without_a_document():
    listed = Catalog(cache(RECORDS), REQUEST_TOOLS, TITLES, request=True, every_tool=True, when=WHEN)
    assert listed.steps == {"S01": "apply_for_card", "S02": "file_dispute_3", "S03": "move_money_2", "S04": "open_account_1"}  # not the look-up
    steps = listed.system.split("<steps>\n")[-1].split("\n</steps>")[0].splitlines()
    assert steps[0] == "S01 | apply_for_card | customer | Apply for a card. | when: the customer applies for a card"
    assert steps[1] == "S02 | file_dispute_3 | agent | File a dispute. | Title of dispute_003 | when: the customer disputes a charge | not when: a cash back dispute: apply_for_card"
    answer = lambda system, user: {"content": json.dumps({"steps": [item("S01", "dispute a charge"), item("S02", "dispute a charge")]}), "cost": 0.0, "billed": 0.0}
    first = replay(conversation(), listed, answer)["turns"][0]
    assert (first["steps"], first["other"], first["given"]) == (["file_dispute_3"], ["apply_for_card"], ["credit_004", "dispute_003"])  # a step without a document gives none
    assert given(cache(RECORDS), {"steps": {"apply_for_card": 1}, "kinds": {}, "conditions": {}}) == set()


def test_a_step_line_names_only_tools_of_the_catalog_and_stays_short():
    problems = doc_delivery.line_problems
    assert problems({"when": "the customer disputes a charge", "not_when": "a debit card charge: file_dispute_3"}, TOOLS) == []
    assert problems({"when": "", "not_when": "see close_card_9"}, TOOLS) == ['"when" is empty', "close_card_9: not a tool of <steps>"]
    assert problems({"when": "word " * 46, "not_when": "like file_dispute"}, TOOLS) == ['"when" is longer than 45 words']  # the common start of a tool family is a name
    assert problems({"when": ["x"]}, TOOLS) == ['"when" and "not_when" must be strings']
    assert problems({"when": "the issue_reason is a lost card", "not_when": ""}, TOOLS, "Pass issue_reason to the tool.") == []  # a name of the step's documents


def test_the_read_ahead_adds_what_the_instructions_and_the_conversation_show():
    records = {**RECORDS, "cards_007": record("lookup", ["get_cards_4"])}
    docs = {doc: {"title": f"Title of {doc}", "content": f"Text of {doc}. Check the card first."} for doc in records}
    request = Catalog(cache(records), REQUEST_TOOLS, {doc: docs[doc]["title"] for doc in docs}, request=True)
    ahead = doc_delivery.Ahead(request, records, REQUEST_TOOLS, docs)
    assert (ahead.lookups, ahead.documents) == ({"L01": "get_cards_4"}, {"D01": "atm_005", "D02": "credit_004", "D03": "faq_006"})
    assert "L01 | get_cards_4 | agent | Read the customer's cards. | Title of cards_007" in ahead.system
    assert f"D01 | Title of atm_005 | with S01, S02 when: {ATM}" in ahead.system and "D02 | Title of credit_004 | with S01\n" in ahead.system and "D03 | Title of faq_006\n" in ahead.system
    asked = []

    def scripted(system, user):
        asked.append((system, user))
        if system == request.system:
            return {"content": json.dumps({"steps": [item("S03", "dispute a charge")] if len(asked) == 1 else []}), "cost": 0.001, "billed": 0.001}
        because = lambda name, phrase: {"id": name, "because": phrase}
        return {"content": json.dumps({"kinds": [because("S03.K2", "Text of open_002")], "lookups": [because("L01", "check the card first"), because("L09", "check the card first")],
                                       "steps": [because("S01", "dispute a charge"), because("S03", "dispute a charge")], "documents": [because("D01", "the agent said so")]}), "cost": 0.002, "billed": 0.002}

    first, second = replay(conversation(), request, scripted, ahead)["turns"]
    read, = first["ahead"]
    assert second["ahead"] == [] and len(asked) == 3  # one read-ahead: only for the step the first utterance selected
    assert asked[1][0] == ahead.system and asked[1][1].startswith("<step>\nS03 | open_account_1\n    S03.K1 | personal checking account\n    S03.K2 | business savings account\n</step>\n\n<instructions>\n<document title=\"Title of open_001\">")
    assert asked[1][1].endswith("<conversation>\nagent: Hi! How can I help you today?\ncustomer: I want to dispute a charge.\n</conversation>")
    assert (read["step"], read["kinds"], read["lookups"], read["steps"], read["documents"]) == ("open_account_1", ["open_002"], ["get_cards_4"], ["file_dispute_3"], [])
    assert read["discarded"] == ["lookups: unknown id", "steps: unknown id", "documents: phrase not found"] and read["cost"] == 0.002  # not the step itself, no words of the agent


CASES = {"file_dispute_3": [{"name": "ATM dispute", "when": "the disputed transaction is an ATM withdrawal", "decided_by": "said", "documents": ["atm_x"]},
                            {"name": "any", "when": "always", "decided_by": "said", "documents": ["rule_x"]}]}


def test_cases_and_questions_are_listed_and_selected_with_a_phrase():
    records, titles = {**RECORDS, "hold_009": record("notice")}, {**TITLES, "hold_009": "What is a hold?"}
    catalog = Catalog(cache(records), REQUEST_TOOLS, titles, request=True, cases=CASES, questions={"hold_009": "the customer asks what a hold is"})
    assert catalog.cases == {"S01.C1": ("file_dispute_3", "ATM dispute")} and catalog.questions == {"Q01": "hold_009"}  # "any" is not a choice
    assert "    S01.C1 | ATM dispute | when: the disputed transaction is an ATM withdrawal" in catalog.system
    assert "Q01 | What is a hold? | when: the customer asks what a hold is" in catalog.system and '"cases": [], "questions": []}' in catalog.system
    state = empty()
    answer = {"steps": [item("S01", "dispute a charge")], "cases": [item("S01.C1", "the atm gave me less cash")],
              "questions": [item("Q01", "open a business savings account"), item("Q01", "never said")]}
    assert take(answer, catalog, state, QUOTABLE, 2) == ["questions: quote not found"]
    assert state["cases"] == {("file_dispute_3", "ATM dispute"): 2} and state["questions"] == {"hold_009": 2}
    assert doc_delivery.selected(catalog, state) == "steps: S01\ncases: S01.C1\nquestions: Q01"
    assert take({"cases": [item("S01.C1", "dispute a charge")]}, catalog, empty(), QUOTABLE, 1) == ["cases: step not selected"]
    assert "hold_009" in doc_delivery.question_documents(records, cache(records))


def test_the_cases_of_a_step_must_hold_every_conditional_document():
    shown = {"D1": "atm_004", "D2": "fee_005"}
    good = {"cases": [{"name": "ATM dispute", "when": "an ATM withdrawal is disputed", "decided_by": "said", "documents": ["D1"]},
                      {"name": "any", "when": "always", "decided_by": "records", "documents": ["D2"]}]}
    assert doc_delivery.case_problems(good, shown) == []
    problems = doc_delivery.case_problems({"cases": [{"name": "ATM dispute", "when": "", "decided_by": "agent", "documents": ["D1", "D9"]}]}, shown)
    assert len(problems) == 5 and problems[-2:] == ["D1 is in no case", "D2 is in no case"]


def test_a_dependency_needs_both_quotes_in_their_documents():
    long, body = {"P01": "a", "P02": "b"}, {"a": "the limit depends on the card tier", "b": "entry tier: bronze card, eco card"}
    edge = {"from": "P01", "to": "P02", "kind": "term", "strength": "must", "from_quote": "depends on the card tier", "to_quote": "Entry tier: Bronze card"}
    assert doc_delivery.edge_problem(edge, ["P01"], long, body) == ""
    assert doc_delivery.edge_problem({**edge, "to_quote": "premium tier: gold card"}, ["P01"], long, body) == "quote not found"
    assert doc_delivery.edge_problem({**edge, "from": "P02", "to": "P01"}, ["P01"], long, body) == "unknown or wrong id"
    assert doc_delivery.edge_problem({**edge, "kind": "topic"}, ["P01"], long, body) == "unknown kind or strength"


def test_the_request_key_gives_the_documents_of_its_composition():
    entries = cache({**RECORDS, "cards_007": record("lookup", ["get_cards_4"]), "limits_008": record("criteria", applies=["get_cards_4"]),
                     "hand_009": record("criteria", applies=["transfer_to_human_agents"]), "accounts_010": record("lookup", ["get_all_user_accounts_by_user_id_3847"])})
    docs = lambda steps, examples={}, cases={}, depends={}, takes={}, **more: request_documents(entries, {**empty(), "steps": dict.fromkeys(steps, 1), **more}, examples, cases, depends, takes)
    assert docs([]) == set()
    assert docs(["file_dispute_3"]) == {"dispute_003", "credit_004"}  # no train task: the links as the records give them, no condition followed
    seen = {"file_dispute_3": {"always": [], "lookups": ["get_cards_4"], "documents": ["faq_006"]}}
    assert docs(["file_dispute_3"], seen) == {"dispute_003", "faq_006", "cards_007", "limits_008"}  # the checked links, what train tasks needed, their look-up
    assert docs(["open_account_1"]) == set() and docs(["open_account_1"], named={"open_account_1": ["open_002", "open_001"]}) == {"open_001", "open_002"}
    assert docs(["transfer_to_human_agents"]) == set()  # a hand-over brings no always link
    assert docs(["get_cards_4"]) == set() and docs(["some_tool"], takes={"some_tool": ["account_id"]}) == set()  # a look-up or a step without a document brings nothing by itself
    kinds = {"file_dispute_3": [{"name": "any", "documents": ["faq_006"]}, {"name": "ATM dispute", "documents": ["atm_005"]}]}
    assert docs(["file_dispute_3"], cases=kinds) == {"dispute_003", "credit_004", "faq_006"}
    state = {**empty(), "steps": {"file_dispute_3": 1}, "cases": {("file_dispute_3", "ATM dispute"): 2}}
    assert request_documents(entries, state, {}, kinds, {}, {}) == {"dispute_003", "credit_004", "faq_006", "atm_005"}
    takes = {"move_money_2": ["amount", "source_account_id"], "file_dispute_3": ["card_id"], "get_debit_cards_by_account_id_7823": ["account_id"], "get_all_user_accounts_by_user_id_3847": ["user_id"]}
    assert doc_delivery.producers("file_dispute_3", takes) == {"get_debit_cards_by_account_id_7823", "get_all_user_accounts_by_user_id_3847"}
    assert docs(["file_dispute_3"], takes=takes) == {"dispute_003", "credit_004", "accounts_010"}  # the look-up that returns the id its tool takes
    depends = doc_delivery.must([{"from": "dispute_003", "to": "faq_006", "strength": "must"}, {"from": "dispute_003", "to": "open_001", "strength": "may"},
                                 {"from": "faq_006", "to": "open_002", "strength": "must"}])
    assert docs(["file_dispute_3"], depends=depends) == {"dispute_003", "credit_004", "faq_006"}  # one hop, "must" only


def test_replay_gives_the_documents_of_the_function_it_is_handed():
    answers = iter([{"steps": [item("S03", "dispute a charge")], "kinds": [item("S03.K2", "dispute a charge"), item("S03.K1", "dispute a charge")]}, {}])
    scripted = lambda system, user: {"content": json.dumps(next(answers))}
    row = replay(conversation(), CATALOG, scripted, give=lambda state: {doc for docs in state["named"].values() for doc in docs})
    first, second = row["turns"]
    assert (first["kinds"], first["named"], first["given"]) == ({"open_account_1": "open_002"}, {"open_account_1": ["open_002", "open_001"]}, ["open_001", "open_002"])
    assert (second["named"], second["given"]) == ({}, [])


def test_no_task_file_is_read():
    source = Path(doc_delivery.__file__).read_text()
    assert "TASK_SET" not in source and "required_doc" not in source and "/tasks" not in source
