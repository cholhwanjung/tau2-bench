"""The procedure documents a conversation needs next: a step classifier and the delivery from the document records.

Retrieval caching gives the agent the procedure documents of the steps a conversation takes, as the conversation
makes them necessary, in place of a search. doc_records.py says for which tools (steps) each procedure-side
document has to be read. This module chooses the steps at run time. At every customer utterance one small-model
call reads the conversation and returns only what is new: steps the request now needs, the kind of a step that has
several instruction documents, and conditions that now hold, each with a phrase copied from the customer's words
or from a result of the agent's tools. Code checks the phrase, keeps what is selected and turns it into documents:

  a step        its instruction document (for a step with several, the one of the selected kind, and none while
                the kind is unknown) and the documents that always govern its use
  a condition   the documents that govern a selected step under that condition

Two catalogs. "full" is the first design: every step with a document, look-ups included, and the conditions.
"request" asks only for the request key: the steps a customer asks for (look-ups and conditions are left out and
are meant to come from links between steps); "request-all" also lists the tools of the environment that have no
document, so that a request for one of them is not put on a neighbour. `lines` writes, per step, when it is the
right step and when it is not, from its documents; `replay --lines` shows them in the catalog.

`replay --read-ahead` adds a second call for every step the classifier newly selects: it reads the step's instruction
documents with the conversation and says what else this customer's case needs (further kinds of the step, look-ups,
other steps, criteria and notices). What goes with a step depends on the case, so a fixed list per step does not hold it.

usage:
  uv run python -m experiments.tau_knowledge.doc_delivery replay RESULTS.json --out FILE [--catalog full|request|request-all]
      [--lines FILE] [--effort none|low] [--cases FILE] [--questions] [--examples FILE] [--deps FILE] [--read-ahead]
      [--workers 8] [--limit N]
  uv run python -m experiments.tau_knowledge.doc_delivery lines [--out FILE] [--model sonnet55]
  uv run python -m experiments.tau_knowledge.doc_delivery cases [--out FILE] [--model sonnet55]
  uv run python -m experiments.tau_knowledge.doc_delivery deps [--out FILE] [--model sonnet55] [--parts 4]

`cases` (billed, one call per step) groups the documents that govern a step only in some situations into named
cases; `replay --cases FILE` lists them under their steps and the classifier selects them like kinds (the rows
carry them as [step, case name]; the caller turns them into documents with the case records). `replay --questions`
lists the criteria and notice documents no request step links to, for requests that are questions. `deps` (billed,
--parts calls that all see every document) writes which documents each document relies on, with a quote from both.

`replay --examples FILE [--deps FILE]` gives the documents of the request key in full. For every selected step that
is not a look-up and has a document:
  its instruction document, and of a step with several every kind the classifier named
  the documents that always govern it, as checked against the train tasks of the step (none for a hand-over)
  every procedure-side document a train task of the step needed
  the documents of its "any" case and of the cases the classifier selected (--cases)
  the instruction and always documents of the look-ups that every train task of the step made, and of the
  look-ups that return an id the step's tool takes
and what any of these documents must be read with (--deps: one hop of the "must" dependencies). FILE is written by
step_examples.py, the only module that opens task files (train tasks). Question entries are selected but not given.

`replay` is billed: the classifier on the saved conversations of a results file, one call per customer utterance
the agent received (answers are kept on disk, so a second run costs nothing). It writes per conversation what was
selected at which utterance, as tools and document ids: {"meta": ..., "conversations": [{"task", "trial",
"turns": [{"steps": [tool], "other": [tool], "kinds": {tool: document}, "named": {tool: [document]},
"conditions": [document], "cases": [[tool, case name]], "questions": [document], "given": [document],
"discarded": [reason], "answer": {...}, "ahead": [...], ...}]}]}; "other" are selected steps that have no document,
"kinds" the first kind named for a step and "named" every kind named for it, "given" the documents newly given at
that utterance, "ahead" what the read-ahead of each newly selected step added (kinds and documents as document ids,
look-ups and steps as tools).
`lines` is billed: one call per step (answers are kept on disk).
Only the saved messages, the document records, the documents, the tools of the environment and the files named by
the options are read; no task file. The classifier sees what the customer and the agent said and the results of the agent's tools on the
customer's records, without the tools' names; it does not see search results.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import inspect
import json
import re
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from experiments.tau_knowledge import doc_records
from experiments.tau_knowledge.analysis import SEARCH_TOOLS
from experiments.tau_knowledge.make_facts import CACHE_DIR, call_llm, load_docs
from experiments.tau_knowledge.models import CACHE_POINTS, resolve
from experiments.tau_knowledge.ontology import ONTOLOGY_DIR
from tau2.data_model.message import SystemMessage, UserMessage
from tau2.domains.banking_knowledge.utils import KNOWLEDGE_DOCUMENTS_DIR
from tau2.user.user_simulator_base import OUT_OF_SCOPE, STOP, TRANSFER
from tau2.utils.llm_utils import generate

MODEL = resolve("haiku55", "none")[0]
ANSWER_TOKENS = {"none": 600, "low": 4000}  # effort -> max_tokens; thinking counts toward it
LINES_FILE = "step_lines.json"
LINES_MODEL = "sonnet55"
CASES_FILE, DEPENDENCIES_FILE, WHEN_FILE = "step_cases.json", "doc_dependencies.json", "when.json"
ANY = "any"  # the case of a step that holds whatever the situation: its documents go with the step
EDGE_KINDS = ("term", "rule", "tool", "codes")
CASE_DOCUMENT = 2500  # characters of a conditional document shown to the writer of the cases
NOTHING = {"home": {}, "always": [], "when": {}}  # a step without a document
is_lookup = lambda tool: tool.startswith("get_")  # the environment names the tools that only read records get_*
is_handover = lambda tool: "transfer_to_human" in tool  # the steps that pass the customer on to a person
PRODUCER = {  # an id a tool takes -> the look-up that returns it
    "card_id": "get_debit_cards_by_account_id_7823", "account_id": "get_all_user_accounts_by_user_id_3847", "source_account_id": "get_all_user_accounts_by_user_id_3847",
    "destination_account_id": "get_all_user_accounts_by_user_id_3847", "checking_account_id": "get_all_user_accounts_by_user_id_3847",
    "credit_card_account_id": "get_credit_card_accounts_by_user",
}
NOT_RECORDS = SEARCH_TOOLS | {"KB_open", "unlock_discoverable_agent_tool", "give_discoverable_user_tool", "list_discoverable_agent_tools"}
EARLIER, AGENT, RECORDS = 200, 600, 800  # characters shown of an earlier line, of the agent's newest words, of a new tool result
SYSTEM = """You watch a bank's customer-service conversation on behalf of a retrieval system. For every step the agent is about to take, the system hands the agent the internal documents it has to read first, so that the agent does not search. You say what the conversation has newly made necessary. What you select decides which documents the agent gets: a step selected without need costs the agent reading, a needed step that is missed leaves the agent without its instructions.

<steps> lists the steps: id | tool | who uses it | what it does | its instruction document, when there is one. A step with several instruction documents lists its kinds on the lines below it.
<conditions> lists conditions: id | the steps it belongs to | the condition. Under a condition the agent needs one more document for those steps.

You are given the conversation so far, what is selected already, and the newest part: what the agent said and what its tools returned about the customer ("records") since the previous customer message, and then the latest customer message.

Answer with one JSON object and nothing else:
{"steps": [{"id": "S07", "quote": "..."}], "kinds": [{"id": "S07.K2", "quote": "..."}], "conditions": [{"id": "C03", "quote": "..."}]}

- steps: steps not selected yet that the agent now has to take to do what the customer wants. Select a step when the customer asks for what it does, or when what the customer wants cannot be done without it. Look-ups are steps too: the agent cannot act on an account, a card, a transaction or a dispute without first reading it from the records, so when you select a step, also select the look-up steps that read the records it works on (the customer's accounts, cards, transactions, or earlier disputes and requests of the same kind). Do not select a step because the agent mentioned or offered it while the customer has not taken it up, and do not select steps for requests the customer may make later.
- kinds: for a selected step that lists kinds, the kind this request is about, once the customer's words or the records show it. Leave it out while it is not known.
- conditions: conditions not selected yet that the conversation now shows to hold.
- quote: for every item, a phrase copied exactly from a customer message or from records: the words that show it. An item whose quote is not found there is discarded.
- Most turns add nothing. Then the answer is {"steps": [], "kinds": [], "conditions": []}.

<steps>
{steps}
</steps>

<conditions>
{conditions}
</conditions>"""

REQUEST_SYSTEM = """You watch a bank's customer-service conversation on behalf of a retrieval system. When a customer asks for something, the system hands the agent the internal instructions of the step that does it, so that the agent does not search. You say which steps the conversation has newly made necessary. What you select decides which documents the agent gets: a step selected without need costs the agent reading, a needed step that is missed leaves the agent without its instructions.

<steps> lists the steps an agent or a customer can take: id | tool | who uses it | what it does | its instruction document, when there is one | where it is written, when the step is the right one and when it is not. A step with several instruction documents lists its kinds on the lines below it. Look-ups of the customer's records are not listed: they come with the steps.

You are given the conversation so far, what is selected already, and the newest part: what the agent said and what its tools returned about the customer ("records") since the previous customer message, and then the latest customer message.

Answer with one JSON object and nothing else:
{"steps": [{"id": "S07", "quote": "..."}], "kinds": [{"id": "S07.K2", "quote": "..."}]}

- steps: steps not selected yet that have to be taken to do what the customer asks for. Go by the request and by what the records show about the thing it concerns, for example whether the card is a credit card or a debit card; steps that look alike differ in what they act on. Do not select a step because the agent mentioned or offered it while the customer has not taken it up, and do not select steps for requests the customer may make later.
- kinds: for a selected step that lists kinds, the kind this request is about, once the customer's words or the records show it. Leave it out while it is not known.
- quote: for every item, a phrase copied exactly from a customer message or from records: the words that show it. An item whose quote is not found there is discarded.
- Most turns add nothing. Then the answer is {"steps": [], "kinds": []}.

<steps>
{steps}
</steps>"""
AHEAD_SYSTEM = """You work for the retrieval system of a bank's customer service. A classifier has just decided that the agent has to take a step, and the system hands the agent that step's instructions. You read the same instructions ahead of the agent and say what else the agent will need for this customer, so that it gets those documents now instead of searching for them. A document handed over without need costs the agent reading; a needed one that is missed sends the agent searching.

<lookups> lists the look-ups of the customer's records: id | tool | what it returns | its instruction document.
<steps> lists the steps: id | tool | who uses it | what it does | its instruction document, when there is one.
<documents> lists rules, criteria and notices: id | title | the steps and look-ups it belongs to and when it applies, where that is known.

You are given the step with its kinds, when it has several, its instructions, and the conversation so far: what the customer and the agent said, and "records", what the agent's tools returned about the customer.

Answer with one JSON object and nothing else:
{"kinds": [{"id": "S07.K2", "because": "..."}], "lookups": [{"id": "L03", "because": "..."}], "steps": [{"id": "S12", "because": "..."}], "documents": [{"id": "D17", "because": "..."}]}

- kinds: when the step lists kinds, every kind this customer's request involves.
- lookups: the look-ups the agent has to make for this step in this customer's case: records it has to read to check a condition of the instructions, or to get an id the step's tool takes.
- steps: other steps the instructions say have to come first or have to follow in this customer's case. Leave out a step that depends on a decision still open.
- documents: documents whose rules the agent has to apply in this customer's case: the instructions turn on their subject, or the customer's situation is the one they are about.
- because: for every item, a phrase copied exactly from the instructions or from the conversation: the words that show the need. An item whose phrase is not found there is discarded.
- Select only what this case needs. When nothing more is needed, the answer is {"kinds": [], "lookups": [], "steps": [], "documents": []}.

<lookups>
{lookups}
</lookups>

<steps>
{steps}
</steps>

<documents>
{documents}
</documents>"""
LINES_SYSTEM = """You write one entry of a catalog. A classifier reads the catalog to decide which step a bank's customer-service agent has to take for what a customer asks, and it confuses steps that look alike.

<steps> lists every step: tool | who uses it | what it does.
You are given one step and the bank's internal documents for it. Say when this step is the right one, so that it is not taken for a neighbour in <steps>.

Answer with one JSON object and nothing else:
{"when": "...", "not_when": "..."}

- when: what the customer asks for, or what the customer's records show, when this step has to be taken. Use words a customer would use, not the document's headings. At most 30 words.
- not_when: the cases that look alike but belong to another step of <steps> (name that step by its tool name), and any condition in the documents under which the step is not taken although the customer asks for it. At most 45 words. "" when there is nothing to say.
- Say only what the documents and <steps> support.

<steps>
{steps}
</steps>"""


SITUATION_SYSTEM = """You watch a bank's customer-service conversation on behalf of a retrieval system. When a customer asks for something, the system hands the agent the internal instructions of the step that does it and the rules that apply to this customer's situation, so that the agent does not search. You say what the conversation has newly made necessary. What you select decides which documents the agent gets: an item selected without need costs the agent reading, a needed item that is missed leaves the agent without its document.

<steps> lists the steps an agent or a customer can take: id | tool | who uses it | what it does | its instruction document, when there is one | where it is written, when the step is the right one and when it is not. A step with several instruction documents lists its kinds on the lines below it. A step whose rules depend on the situation lists its cases there too: id | the case | when it applies. Look-ups of the customer's records are not listed: they come with the steps.

<questions> lists subjects a customer can ask about that no step covers by itself: id | the document that answers it | when it is the one to read.

You are given the conversation so far, what is selected already, and the newest part: what the agent said and what its tools returned about the customer ("records") since the previous customer message, and then the latest customer message.

Answer with one JSON object and nothing else:
{"steps": [{"id": "S07", "quote": "..."}], "kinds": [{"id": "S07.K2", "quote": "..."}], "cases": [{"id": "S07.C1", "quote": "..."}], "questions": [{"id": "Q03", "quote": "..."}]}

- steps: steps not selected yet that have to be taken to do what the customer asks for. Go by the request and by what the records show about the thing it concerns, for example whether the card is a credit card or a debit card; steps that look alike differ in what they act on. Do not select a step because the agent mentioned or offered it while the customer has not taken it up, and do not select steps for requests the customer may make later.
- kinds: for a selected step that lists kinds, the kind this request is about, once the customer's words or the records show it. Leave it out while it is not known.
- cases: for a selected step that lists cases, every case not selected yet that the customer's words or the records show to apply. A case is about this customer's situation, not about the step in general: select it only when what its "when" describes has been said or is shown in the records. A step can have several cases at once, or none.
- questions: an entry not selected yet whose "when" describes what is happening now and whose subject no step of <steps> carries out. Two situations qualify: the customer wants to know something and nothing more (what a term means, what a policy says, how something works in general), or the agent has reached the situation the entry names (for example it has to recommend one product among several, or to read a status shown in the records). A customer who reports a problem to be fixed, or who asks the agent to do or to look up something for them, is asking for a step: select no entry for that, even when an entry is about the same subject and even while the step is not selected yet. Do not select an entry because the agent brought the subject up. Most conversations select no entry.
- quote: for every item, a phrase copied exactly from a customer message or from records: the words that show it. An item whose quote is not found there is discarded.
- Most turns add nothing. Then the answer is {"steps": [], "kinds": [], "cases": [], "questions": []}.

<steps>
{steps}
</steps>

<questions>
{questions}
</questions>"""

CASES_SYSTEM = """You write part of a catalog for a bank's customer-service knowledge base. A classifier reads the catalog during a conversation: once it knows which step the agent has to take, it must tell which of the step's situation-dependent documents this customer's situation calls for. You are given one step and <documents>: the criteria and notice documents that apply to the step only in some situations, each with the condition a first reading gave it.

Group these documents into cases of the step. A case is a situation of the customer or of the request that can be told apart from the others during a conversation: what the request concerns (for example which product, or a first card against a replacement), a state of the customer's records (for example a flag on a card, or holding several accounts), or a code or claim the customer brings.

Answer with one JSON object and nothing else:
{"cases": [{"name": "...", "when": "...", "decided_by": "said", "documents": ["D1"]}]}

- name: at most 6 words, naming the situation, not the document.
- when: at most 25 words: how the case is recognised from what the customer says or from what the records show. Name the field or the value where the documents do.
- decided_by: "records" when the customer's records alone show it, otherwise "said".
- documents: the ids of the documents the agent needs in this case. Every document of <documents> belongs to at least one case. Documents needed in the same situation share a case; do not make one case per document unless their situations differ.
- A document that is needed whenever the step is taken, whatever the situation, goes into a case named "any" with "when": "always". Use it only for a rule or table the step cannot be carried out without.
- At most 5 cases."""

DEPENDENCIES_SYSTEM = """You annotate the knowledge base of a bank's customer service. <documents> holds its procedure-side documents, each starting with a line "=== id | title ===". For the documents named in <from>, say which other documents a support agent who is applying that document would also have to read, because the document relies on something it does not contain and the other document does.

A dependency A -> B is one of four kinds:
- term: A uses a classification, category, tier or defined term (its members, thresholds or meaning) and the definition or member list is in B, not in A.
- rule: A tells the agent to apply, check or follow a rule, criteria, limit, fee table or procedure that is stated in B, whether or not A names B.
- tool: applying A requires calling a tool or obtaining data about the customer (which accounts or cards they hold, histories, statuses), and B explains how to call that tool or obtain that data while A does not.
- codes: A uses a list of codes or statuses (reason codes, error or decline codes, status values) that B enumerates or explains.

Not a dependency: A and B only share a topic; B is a customer-facing restatement of A that adds no rule or data A needs; general background. When several documents contain what A lacks, write one edge for each of them; "to" is always a single id.

Answer with one JSON object and nothing else:
{"edges": [{"from": "P07", "to": "P31", "kind": "term", "strength": "must", "when": "", "from_quote": "...", "to_quote": "..."}]}

- from: a document of <from>. Go through every document of <from>; a document may have no dependency.
- strength: "must" when A cannot be applied correctly without B in the ordinary case; "may" when B is needed only in some cases, and then "when" says in a few words which.
- from_quote: 5 to 30 words copied exactly from A, from one place, showing what A relies on. to_quote: 5 to 30 words copied exactly from B, showing that B provides it. A program checks both; an edge whose quotes are not found is discarded.

The tools the documents may name: {tools}

<documents>
{documents}
</documents>"""


def cache(records: dict[str, dict]) -> dict[str, dict]:
    """tool -> its documents: "home" {document: variant}, "always" [document], "when" {document: condition}.

    The applies_to of a step or lookup document is left out: it lists tools the document's own procedure calls,
    not tools whose use needs the document.
    """
    found = defaultdict(lambda: {"home": {}, "always": [], "when": {}})
    for doc, record in sorted(records.items()):
        for tool in record["home_of"]:
            found[tool]["home"][doc] = record["variant"]
        if record["role"] in ("criteria", "notice"):
            for tool in record["applies_to"]:
                if record["when"] == "always":
                    found[tool]["always"].append(doc)
                else:
                    found[tool]["when"][doc] = record["when"]
    return dict(found)


class Catalog:
    """The steps, kinds and conditions as the classifier is shown them, and what its ids stand for."""

    def __init__(self, entries: dict[str, dict], tools: dict[str, str], titles: dict[str, str], request: bool = False,
                 every_tool: bool = False, when: dict[str, dict] | None = None, cases: dict[str, list[dict]] | None = None,
                 questions: dict[str, str] | None = None):
        """request: only the request key (no look-up, no condition). every_tool: also the tools without a document.
        when: tool -> {"when", "not_when"}, shown on the step's line. cases: tool -> its cases ({"name", "when", ...}),
        listed under the step ("any" is not a choice). questions: document -> when it is the one to read."""
        self.entries = entries
        names = sorted(tool for tool in set(entries) | (set(tools) if every_tool else set()) if not (request and is_lookup(tool)))
        self.steps = {f"S{n:02d}": tool for n, tool in enumerate(names, 1)}
        self.kinds: dict[str, tuple[str, str]] = {}  # id -> (tool, its instruction document of that kind)
        self.cases: dict[str, tuple[str, str]] = {}  # id -> (tool, the name of the case)
        lines = []
        for sid, tool in self.steps.items():
            homes, said = entries.get(tool, NOTHING)["home"], (when or {}).get(tool)
            lines.append(f"{sid} | {tool} | {tools.get(tool, 'agent | ')}" + (f" | {titles[next(iter(homes))]}" if len(homes) == 1 else "")
                         + (f" | when: {said['when']}" + (f" | not when: {said['not_when']}" if said["not_when"] else "") if said else ""))
            for k, (doc, variant) in enumerate(sorted(homes.items()) if len(homes) > 1 else [], 1):
                self.kinds[f"{sid}.K{k}"] = (tool, doc)
                lines.append(f"    {sid}.K{k} | {variant or titles[doc]}")
            for c, case in enumerate([case for case in (cases or {}).get(tool, []) if case["name"] != ANY], 1):
                self.cases[f"{sid}.C{c}"] = (tool, case["name"])
                lines.append(f"    {sid}.C{c} | {case['name']} | when: {case['when']}")
        conditional = [] if request else sorted({doc for entry in entries.values() for doc in entry["when"]})
        self.conditions = {f"C{n:02d}": doc for n, doc in enumerate(conditional, 1)}
        rules = []
        for cid, doc in self.conditions.items():
            of = [sid for sid, tool in self.steps.items() if doc in entries[tool]["when"]]
            rules.append(f"{cid} | {', '.join(of)} | {entries[self.steps[of[0]]]['when'][doc]}")
        self.questions = {f"Q{n:02d}": doc for n, doc in enumerate(sorted(questions or {}), 1)}
        asked = [f"{qid} | {titles[doc]} | when: {questions[doc]}" for qid, doc in self.questions.items()]
        situation = cases is not None or questions is not None  # the request key with the cases of its steps and the questions
        self.system = (((SITUATION_SYSTEM if situation else REQUEST_SYSTEM) if request else SYSTEM).replace("{steps}", "\n".join(lines))
                       .replace("{conditions}", "\n".join(rules)).replace("{questions}", "\n".join(asked) or "(none)"))
        self.step_id = {tool: sid for sid, tool in self.steps.items()}
        self.kind_id = {pair: kid for kid, pair in self.kinds.items()}
        self.condition_id = {doc: cid for cid, doc in self.conditions.items()}
        self.case_id = {pair: cid for cid, pair in self.cases.items()}
        self.question_id = {doc: qid for qid, doc in self.questions.items()}


def turns(sim: dict) -> list[dict]:
    """One entry per customer utterance the agent received: the utterance, and before it the agent's words and
    the results of its tools on the customer's records since the previous utterance, in order."""
    calls = {call["id"]: call for m in sim["messages"] for call in m.get("tool_calls") or []}
    found, since = [], []
    for m in sim["messages"]:
        text = m.get("content") or ""
        if m["role"] == "user" and text:
            if any(token in text for token in (STOP, TRANSFER, OUT_OF_SCOPE)):  # the closing message never reaches the agent
                break
            found.append({"since": since, "customer": text})
            since = []
        elif m["role"] == "assistant" and text:
            since.append(("agent", text))
        elif m["role"] == "tool" and m.get("requestor") == "assistant" and text and m.get("id") in calls and calls[m["id"]]["name"] not in NOT_RECORDS:
            since.append(("records", text))
    return found


squeeze = lambda text: " ".join(str(text).split())
cut = lambda text, limit: text if len(text) <= limit else text[:limit] + " ..."


def empty() -> dict:
    """What is selected in a conversation: step -> the utterance that selected it, step -> the instruction document of its kind, condition document -> utterance."""
    return {"steps": {}, "kinds": {}, "named": {}, "conditions": {}, "cases": {}, "questions": {}}  # named: step -> every kind named for it (kinds keeps the first, which
    # the classifier is shown); cases: (step, case name) -> utterance; questions: document -> utterance


def selected(catalog: Catalog, state: dict) -> str:
    steps = [catalog.step_id[tool] + (f" ({catalog.kind_id[(tool, state['kinds'][tool])]})" if tool in state["kinds"] else "") for tool in state["steps"]]
    conditions = f"\nconditions: {', '.join(catalog.condition_id[doc] for doc in state['conditions']) or 'none'}" if catalog.conditions else ""
    cases = f"\ncases: {', '.join(catalog.case_id[tuple(pair)] for pair in state.get('cases', {})) or 'none'}" if catalog.cases else ""
    questions = f"\nquestions: {', '.join(catalog.question_id[doc] for doc in state.get('questions', {})) or 'none'}" if catalog.questions else ""
    return f"steps: {', '.join(steps) or 'none'}" + conditions + cases + questions


def take(answer: dict, catalog: Catalog, state: dict, quotable: str, turn: int) -> list[str]:
    """Add to the state what an answer newly selects; return why the other items were discarded."""
    discarded = []
    quoted = lambda item: isinstance(item, dict) and len(squeeze(item.get("quote") or "")) >= 3 and squeeze(item["quote"]).lower() in quotable
    for kind, known in (("steps", catalog.steps), ("conditions", catalog.conditions), ("questions", catalog.questions), ("kinds", catalog.kinds),
                        ("cases", catalog.cases)):  # kinds and cases last: their step may be new
        items = answer.get(kind)
        for item in items if isinstance(items, list) else []:
            name = item.get("id") if isinstance(item, dict) else None
            if name not in known:
                discarded.append(f"{kind}: unknown id")
            elif not quoted(item):
                discarded.append(f"{kind}: quote not found")
            elif kind in ("kinds", "cases"):
                tool, what = known[name]
                if tool not in state["steps"]:
                    discarded.append(f"{kind}: step not selected")
                elif kind == "kinds":
                    state["kinds"].setdefault(tool, what)
                    if what not in state.setdefault("named", {}).setdefault(tool, []):
                        state["named"][tool].append(what)
                else:
                    state.setdefault("cases", {}).setdefault((tool, what), turn)
            else:
                state.setdefault(kind, {}).setdefault(known[name], turn)
    return discarded


def given(entries: dict[str, dict], state: dict) -> set[str]:
    """The documents of what is selected."""
    found = set()
    for tool in state["steps"]:
        entry = entries.get(tool, NOTHING)
        homes = entry["home"]
        found |= set(homes) if len(homes) == 1 else {state["kinds"][tool]} if tool in state["kinds"] else set()
        found |= set(entry["always"]) | {doc for doc in entry["when"] if doc in state["conditions"]}
    return found


def arguments() -> dict[str, list[str]]:
    """tool -> the names of the arguments it takes, for every function of the environment's toolkits."""
    from tau2.domains.banking_knowledge.tools import KnowledgeTools, KnowledgeUserTools

    return {name: [arg for arg in inspect.signature(function).parameters if arg != "self"]
            for kit in (KnowledgeTools, KnowledgeUserTools) for name, function in inspect.getmembers(kit, predicate=inspect.isfunction)}


def producers(tool: str, takes: dict[str, list[str]]) -> set[str]:
    """The look-ups that return an id the tool takes, and the look-ups those take an id from in turn."""
    found, todo = set(), list(takes.get(tool, []))
    while todo:
        lookup = PRODUCER.get(todo.pop())
        if lookup and lookup not in found and lookup != tool:
            found.add(lookup)
            todo += takes.get(lookup, [])
    return found


def must(edges: list[dict]) -> dict[str, set[str]]:
    """document -> the documents it must be read with, from the dependencies `deps` wrote."""
    found = defaultdict(set)
    for edge in edges:
        if edge["strength"] == "must":
            found[edge["from"]].add(edge["to"])
    return found


def request_documents(entries: dict[str, dict], state: dict, examples: dict[str, dict], cases: dict[str, list[dict]], depends: dict[str, set[str]],
                      takes: dict[str, list[str]]) -> set[str]:
    """The documents of what is selected under the request key (the module text lists them). examples: what
    step_examples.py wrote; cases: what `cases` wrote; depends: must(edges); takes: arguments()."""
    found, lookups = set(), set()
    for tool in state["steps"]:
        if is_lookup(tool) or tool not in entries:  # a look-up comes with its step; a step without a document brings nothing
            continue
        entry, seen = entries[tool], examples.get(tool, {})
        found |= set(entry["home"]) if len(entry["home"]) == 1 else set(state.get("named", {}).get(tool, ()))
        if not is_handover(tool):
            found |= set(seen.get("always", entry["always"]))
        found |= set(seen.get("documents", ()))
        found |= {doc for case in cases.get(tool, []) if case["name"] == ANY or (tool, case["name"]) in state.get("cases", {}) for doc in case["documents"]}
        lookups |= set(seen.get("lookups", ())) | producers(tool, takes)
    for tool in lookups:
        entry = entries.get(tool, NOTHING)
        found |= (set(entry["home"]) if len(entry["home"]) == 1 else set()) | set(examples.get(tool, {}).get("always", entry["always"]))
    return found | {doc for given in found for doc in depends.get(given, ())}


def ask(system: str, user: str, effort: str = "none") -> dict:
    """One classifier call. The answer is kept on disk; an answer read from there has "billed": 0."""
    key = ("doc_delivery", MODEL, system, user) if effort == "none" else ("doc_delivery", MODEL, effort, system, user)
    path = CACHE_DIR / f"{hashlib.sha256(chr(0).join(key).encode()).hexdigest()}.json"
    if path.exists():
        return {**json.loads(path.read_text()), "billed": 0.0}
    args = {**resolve("haiku55", effort)[1], "max_tokens": ANSWER_TOKENS[effort], "cache_control_injection_points": CACHE_POINTS[:1]}  # only the system prompt repeats
    reply = generate(model=MODEL, messages=[SystemMessage(role="system", content=system), UserMessage(role="user", content=user)],
                     call_name="step_classifier", **args)
    usage = (reply.raw_data or {}).get("usage") or {}
    record = {"content": reply.content or "", "cost": reply.cost or 0.0, "prompt_tokens": usage.get("prompt_tokens", 0),
              "completion_tokens": usage.get("completion_tokens", 0), "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0) or 0}
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record))
    return {**record, "billed": record["cost"]}


def replay(sim: dict, catalog: Catalog, ask=ask, ahead: Ahead | None = None, give=None) -> dict:
    """The classifier on a saved conversation: what each customer utterance newly selected, and with `ahead` what the
    read-ahead of each newly selected step added. give(state) -> the documents of what is selected (default: given)."""
    give = give or (lambda state: given(catalog.entries, state))
    state, earlier, quotable, rows = empty(), [], "", []
    for n, turn in enumerate(turns(sim), 1):
        shown = lambda limits: [f"{who}: {cut(squeeze(text), limits[who])}" for who, text in turn["since"]] + [f"customer: {squeeze(turn['customer'])}"]
        newest = shown({"agent": AGENT, "records": RECORDS})
        user = (f"<conversation>\n{chr(10).join(earlier) or '(nothing before the newest part)'}\n</conversation>\n\n"
                f"<selected>\n{selected(catalog, state)}\n</selected>\n\n<newest>\n{chr(10).join(newest)}\n</newest>")
        quotable += " " + " ".join(line.split(": ", 1)[1] for line in newest if not line.startswith("agent: ")).lower()
        answer = ask(catalog.system, user)
        before = copy.deepcopy(state)
        said = doc_records.parse(answer["content"])
        discarded = take(said, catalog, state, quotable, n)
        new = [tool for tool in state["steps"] if tool not in before["steps"]]
        rows.append({
            "steps": [tool for tool in new if tool in catalog.entries], "other": [tool for tool in new if tool not in catalog.entries], "answer": said,
            "kinds": {tool: doc for tool, doc in state["kinds"].items() if tool not in before["kinds"]},
            "conditions": [doc for doc in state["conditions"] if doc not in before["conditions"]],
            "cases": [list(pair) for pair in state["cases"] if pair not in before["cases"]],
            "questions": [doc for doc in state["questions"] if doc not in before["questions"]],
            "named": {tool: new for tool, docs in state["named"].items() if (new := [doc for doc in docs if doc not in before["named"].get(tool, [])])},
            "discarded": discarded, "given": sorted(give(state) - give(before)),
            **{name: answer.get(name, 0) for name in ("cost", "billed", "prompt_tokens", "completion_tokens", "cached_tokens")},
        })
        if ahead:
            rows[-1]["ahead"] = [read_ahead(tool, state, ahead, "\n".join(earlier + newest), quotable, ask) for tool in rows[-1]["steps"]]
        earlier += shown({"agent": EARLIER, "records": EARLIER})
    return {"task": sim["task_id"], "trial": sim.get("trial", 0), "turns": rows}


class Ahead:
    """What a read-ahead can add to a selected step, as it is shown them: look-ups, steps, and criteria and notices."""

    def __init__(self, catalog: Catalog, records: dict[str, dict], tools: dict[str, str], docs: dict[str, dict]):
        entries = catalog.entries
        self.catalog, self.docs = catalog, docs
        self.lookups = {f"L{n:02d}": tool for n, tool in enumerate(sorted(t for t in entries if is_lookup(t) and (entries[t]["home"] or entries[t]["always"])), 1)}
        self.documents = {f"D{n:02d}": doc for n, doc in enumerate(sorted(d for d, r in records.items() if r["role"] in ("criteria", "notice")), 1)}
        name = {**{tool: lid for lid, tool in self.lookups.items()}, **catalog.step_id}
        home = lambda tool: f" | {docs[next(iter(entries[tool]['home']))]['title']}" if tool in entries and len(entries[tool]["home"]) == 1 else ""
        listed = []
        for did, doc in self.documents.items():
            record = records[doc]
            of = ", ".join(name[tool] for tool in record["applies_to"] if tool in name)
            listed.append(f"{did} | {docs[doc]['title']}" + (f" | with {of}" + ("" if record["when"] == "always" else f" when: {record['when']}") if of else ""))
        self.system = (AHEAD_SYSTEM.replace("{lookups}", "\n".join(f"{lid} | {tool} | {tools.get(tool, 'agent | ')}{home(tool)}" for lid, tool in self.lookups.items()))
                       .replace("{steps}", "\n".join(f"{sid} | {tool} | {tools.get(tool, 'agent | ')}{home(tool)}" for sid, tool in catalog.steps.items()))
                       .replace("{documents}", "\n".join(listed)))


def read_ahead(tool: str, state: dict, ahead: Ahead, transcript: str, quotable: str, ask=ask) -> dict:
    """What a newly selected step brings with it in this conversation, read from its instruction documents."""
    catalog, docs = ahead.catalog, ahead.docs
    entry = catalog.entries.get(tool, NOTHING)
    kinds = {kid: doc for kid, (of, doc) in catalog.kinds.items() if of == tool}
    shown = [state["kinds"][tool]] if tool in state["kinds"] else list(entry["home"])
    text = "\n\n".join(f'<document title="{docs[doc]["title"]}">\n{docs[doc]["content"]}\n</document>' for doc in shown)
    listed = "".join(f"\n    {kid} | {entry['home'][doc] or docs[doc]['title']}" for kid, doc in kinds.items())
    user = (f"<step>\n{catalog.step_id[tool]} | {tool}{listed}\n</step>\n\n<instructions>\n{text or '(this step has no instruction document)'}\n</instructions>\n\n"
            f"<conversation>\n{transcript}\n</conversation>")
    answer = ask(ahead.system, user)
    said, source = doc_records.parse(answer["content"]), quotable + " " + squeeze(text).lower()
    found = {"step": tool, "kinds": [], "lookups": [], "steps": [], "documents": [], "discarded": [], "cost": answer.get("cost", 0), "billed": answer.get("billed", 0)}
    for kind, known in (("kinds", kinds), ("lookups", ahead.lookups), ("steps", catalog.steps), ("documents", ahead.documents)):
        items = said.get(kind)
        for item in items if isinstance(items, list) else []:
            name = item.get("id") if isinstance(item, dict) else None
            if name not in known or known[name] == tool:
                found["discarded"].append(f"{kind}: unknown id")
            elif len(squeeze(item.get("because") or "")) < 3 or squeeze(item["because"]).lower() not in source:
                found["discarded"].append(f"{kind}: phrase not found")
            elif known[name] not in found[kind]:
                found[kind].append(known[name])
    return found


def line_problems(answer: dict, tools: dict[str, str], known: str = "") -> list[str]:
    """What keeps the line of one step from being used. known: the step's documents; a name they use, such as an argument, is no invented tool."""
    when, not_when = answer.get("when"), answer.get("not_when")
    if not isinstance(when, str) or not isinstance(not_when, str):
        return ['"when" and "not_when" must be strings']
    found = [] if when.strip() else ['"when" is empty']
    found += [f'"{name}" is longer than {limit} words' for name, text, limit in (("when", when, 45), ("not_when", not_when, 60)) if len(text.split()) > limit]  # the prompt asks for 30 and 45
    named = sorted(set(re.findall(r"\b[a-z]+(?:_[a-z0-9]+)+\b", when + " " + not_when)))
    return found + [f"{name}: not a tool of <steps>" for name in named if name not in known and not any(tool.startswith(name) for tool in tools)]  # a family of tools may go by its common start


def write_lines(entries: dict[str, dict], tools: dict[str, str], docs: dict[str, dict], model: str, workers: int, out: Path) -> int:
    """One line per step that is not a look-up: when it is the right step and when it is not, from its documents."""
    steps = sorted(tool for tool in tools if not is_lookup(tool))
    system = LINES_SYSTEM.replace("{steps}", "\n".join(f"{tool} | {tools[tool]}" for tool in steps))

    def one(tool: str) -> tuple[dict, list[str], float]:
        entry = entries.get(tool, NOTHING)
        shown = [f'<document title="{docs[doc]["title"]}">\n{docs[doc]["content"]}\n</document>' for doc in [*entry["home"], *entry["always"]]]
        user, cost = f"<step>\n{tool} | {tools[tool]}\n</step>\n\n" + ("\n\n".join(shown) or "(the bank has no internal document for this step)"), 0.0
        for _ in range(doc_records.ATTEMPTS):
            answer = call_llm(model, system, user, hashlib.sha256("\x00".join(("step_lines", model, system, user)).encode()).hexdigest())
            cost += answer.get("cost") or 0.0
            said = doc_records.parse(answer["content"])
            wrong = line_problems(said, tools, user)
            if not wrong:
                break
            user += "\n\nYour previous answer broke the rules. Answer again and fix these:\n" + "\n".join(wrong)
        return said, wrong, cost

    with ThreadPoolExecutor(workers) as pool:
        answers = list(pool.map(one, steps))
    lines = {tool: {"when": squeeze(said["when"]), "not_when": squeeze(said["not_when"])} for tool, (said, wrong, _) in zip(steps, answers) if not wrong}
    failed = {tool: wrong for tool, (_, wrong, _) in zip(steps, answers) if wrong}
    cost = sum(c for _, _, c in answers)
    meta = {"model": model, "prompt_sha256": hashlib.sha256(system.encode()).hexdigest(), "steps": len(steps), "cost_usd": round(cost, 4)}
    out.write_text(json.dumps({"meta": meta, "lines": lines, "failed": failed}, indent=1) + "\n")
    print(f"{len(lines)} of {len(steps)} steps -> {out}; answers used ${cost:.4f}; failed {failed or 'none'}")
    return 1 if failed else 0


def question_documents(records: dict[str, dict], entries: dict[str, dict]) -> list[str]:
    """The criteria and notice documents that no step of the request key links to: a customer can ask about their
    subject without a step being taken."""
    linked = {doc for tool, entry in entries.items() if not is_lookup(tool) for doc in [*entry["always"], *entry["when"]]}
    return sorted(doc for doc, record in records.items() if record["role"] in ("criteria", "notice") and doc not in linked)


def case_problems(said: dict, shown: dict[str, str]) -> list[str]:
    """What keeps the cases of one step from being used. shown: the ids of the step's conditional documents."""
    cases = said.get("cases")
    if not isinstance(cases, list) or not 1 <= len(cases) <= 5 or not all(isinstance(case, dict) for case in cases):
        return ['"cases" must be a list of 1 to 5 objects']
    found, held = [], set()
    for case in cases:
        name, when, docs = case.get("name"), case.get("when"), case.get("documents")
        if not isinstance(name, str) or not name.strip() or len(name.split()) > 8:  # the prompt asks for 6
            found.append(f"a name is missing or longer than 8 words: {name!r}")
        if not isinstance(when, str) or not when.strip() or len(when.split()) > 35:  # the prompt asks for 25
            found.append(f'"when" of {name!r} is missing or longer than 35 words')
        if case.get("decided_by") not in ("said", "records"):
            found.append(f'"decided_by" of {name!r} must be "said" or "records"')
        if not isinstance(docs, list) or not docs or not all(isinstance(doc, str) and doc in shown for doc in docs):
            found.append(f'"documents" of {name!r} must be ids of <documents>')
        else:
            held |= set(docs)
    names = [squeeze(str(case.get("name"))).lower() for case in cases]
    if len(set(names)) < len(names):
        found.append("two cases share a name")
    return found + [f"{doc} is in no case" for doc in sorted(set(shown) - held)]


def write_cases(entries: dict[str, dict], tools: dict[str, str], docs: dict[str, dict], lines: dict[str, dict], model: str, workers: int, out: Path) -> int:
    """The conditional documents of every step that is not a look-up, grouped into named cases."""
    steps = sorted(tool for tool, entry in entries.items() if entry["when"] and not is_lookup(tool))

    def one(tool: str) -> tuple[list[dict], list[str], float]:
        entry, line = entries[tool], lines.get(tool) or {}
        ids = {f"D{n}": doc for n, doc in enumerate(sorted(entry["when"]), 1)}
        shown = [f'<document id="{did}" title="{docs[doc]["title"]}" first_reading="{squeeze(entry["when"][doc])}">\n{cut(docs[doc]["content"], CASE_DOCUMENT)}\n</document>' for did, doc in ids.items()]
        user = (f"<step>\n{tool} | {tools.get(tool, 'agent | ')}" + (f" | when: {line['when']}" if line else "") + "\n</step>\n\n"
                f"<instructions>\n{chr(10).join(docs[doc]['title'] for doc in entry['home']) or '(no instruction document)'}\n</instructions>\n\n"
                "<documents>\n" + "\n\n".join(shown) + "\n</documents>")
        cost, said, wrong = 0.0, {}, []
        for _ in range(doc_records.ATTEMPTS):
            answer = call_llm(model, CASES_SYSTEM, user, hashlib.sha256("\x00".join(("step_cases", model, CASES_SYSTEM, user)).encode()).hexdigest())
            cost += answer.get("cost") or 0.0
            said = doc_records.parse(answer["content"])
            wrong = case_problems(said, ids)
            if not wrong:
                break
            user += "\n\nYour previous answer broke the rules. Answer again and fix these:\n" + "\n".join(wrong)
        cases = [] if wrong else [{"name": ANY if ANY == squeeze(case["name"]).lower() or squeeze(case["when"]).lower() == "always" else squeeze(case["name"]), "when": squeeze(case["when"]), "decided_by": case["decided_by"],
                                   "documents": sorted({ids[doc] for doc in case["documents"]})} for case in said["cases"]]
        return cases, wrong, cost

    with ThreadPoolExecutor(workers) as pool:
        answers = list(pool.map(one, steps))
    cases = {tool: found for tool, (found, wrong, _) in zip(steps, answers) if not wrong}
    failed = {tool: wrong for tool, (_, wrong, _) in zip(steps, answers) if wrong}
    cost = sum(c for _, _, c in answers)
    meta = {"model": model, "prompt_sha256": hashlib.sha256(CASES_SYSTEM.encode()).hexdigest(), "steps": len(steps), "cost_usd": round(cost, 4)}
    out.write_text(json.dumps({"meta": meta, "cases": cases, "failed": failed}, indent=1) + "\n")
    print(f"{len(cases)} of {len(steps)} steps, {sum(len(found) for found in cases.values())} cases -> {out}; answers used ${cost:.4f}; failed {failed or 'none'}")
    return 1 if failed else 0


def edge_problem(edge: dict, mine: list[str], long: dict[str, str], body: dict[str, str]) -> str:
    """Why a dependency is not kept ("" when it is). mine: the short ids this call was asked about; long: short id ->
    document; body: document -> its title and text, squeezed and lowered."""
    if not isinstance(edge, dict) or not isinstance(edge.get("to"), str) or edge.get("from") not in mine or edge["to"] not in long or edge["from"] == edge["to"]:
        return "unknown or wrong id"
    if edge.get("kind") not in EDGE_KINDS or edge.get("strength") not in ("must", "may"):
        return "unknown kind or strength"
    here, there = (squeeze(edge.get(name) or "").lower() for name in ("from_quote", "to_quote"))
    if len(here.split()) < 3 or len(there.split()) < 3 or here not in body[long[edge["from"]]] or there not in body[long[edge["to"]]]:
        return "quote not found"
    return ""


def write_dependencies(docs: dict[str, dict], ids: list[str], tools: dict[str, str], model: str, parts: int, out: Path) -> int:
    """Which documents each document relies on. Every call sees all the documents (the same system prompt, so the later
    calls read it from the prompt cache) and answers for one part of them."""
    short = {doc: f"P{n:02d}" for n, doc in enumerate(sorted(ids), 1)}
    long = {name: doc for doc, name in short.items()}
    body = {doc: squeeze(docs[doc]["title"] + " " + docs[doc]["content"]).lower() for doc in short}
    system = DEPENDENCIES_SYSTEM.replace("{tools}", ", ".join(sorted(tools))).replace(
        "{documents}", "\n\n".join(f"=== {short[doc]} | {docs[doc]['title']} ===\n{docs[doc]['content'].strip()}" for doc in sorted(short)))
    order, edges, dropped, cost = sorted(long), [], Counter(), 0.0
    for k in range(parts):
        mine = order[k * len(order) // parts:(k + 1) * len(order) // parts]
        user = f"<from>\n{', '.join(mine)}\n</from>"
        answer = call_llm(model, system, user, hashlib.sha256("\x00".join(("doc_dependencies", model, system, user)).encode()).hexdigest())
        cost += answer.get("cost") or 0.0
        found = doc_records.parse(answer["content"]).get("edges")
        if not isinstance(found, list):
            dropped["no edge list in an answer"] += 1
        for edge in found if isinstance(found, list) else []:
            reason = edge_problem(edge, mine, long, body)
            if reason:
                dropped[reason] += 1
            else:
                edges.append({"from": long[edge["from"]], "to": long[edge["to"]], "kind": edge["kind"], "strength": edge["strength"], "when": squeeze(edge.get("when") or ""),
                              "from_quote": squeeze(edge["from_quote"]), "to_quote": squeeze(edge["to_quote"])})
    meta = {"model": model, "prompt_sha256": hashlib.sha256(system.encode()).hexdigest(), "documents": len(short), "parts": parts, "cost_usd": round(cost, 4)}
    out.write_text(json.dumps({"meta": meta, "ids": short, "edges": edges, "dropped": dict(dropped)}, indent=1) + "\n")
    print(f"{len(edges)} dependencies ({dict(Counter(edge['kind'] for edge in edges))}; {dict(Counter(edge['strength'] for edge in edges))}) -> {out}; "
          f"answers used ${cost:.4f}; dropped {dict(dropped) or 'nothing'}")
    return 1 if dropped.get("no edge list in an answer") else 0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    rp = sub.add_parser("replay", help="billed: the classifier on the saved conversations of a results file")
    rp.add_argument("results", help="results.json of saved runs")
    rp.add_argument("--out", type=Path, required=True)
    rp.add_argument("--records", type=Path, default=ONTOLOGY_DIR / doc_records.RECORDS_FILE)
    rp.add_argument("--catalog", choices=("full", "request", "request-all"), default="full")
    rp.add_argument("--lines", type=Path, help="the file `lines` wrote; its lines are shown in the catalog")
    rp.add_argument("--effort", choices=tuple(ANSWER_TOKENS), default="none")
    rp.add_argument("--read-ahead", action="store_true", help="billed: one more call for every newly selected step")
    rp.add_argument("--cases", type=Path, help="the file `cases` wrote; the cases are listed under their steps (request catalogs)")
    rp.add_argument("--questions", action="store_true", help="list the criteria and notice documents no request step links to, with their lines of when.json")
    rp.add_argument("--examples", type=Path, help="the file step_examples.py wrote; gives the documents of the request key in full")
    rp.add_argument("--deps", type=Path, help="the file `deps` wrote; with --examples, what a given document must be read with is given too")
    rp.add_argument("--workers", type=int, default=8)
    rp.add_argument("--limit", type=int, help="only the first N conversations")
    ln = sub.add_parser("lines", help="billed: when each step is the right one, written from its documents")
    ln.add_argument("--out", type=Path, default=ONTOLOGY_DIR / LINES_FILE)
    ln.add_argument("--records", type=Path, default=ONTOLOGY_DIR / doc_records.RECORDS_FILE)
    ln.add_argument("--model", default=LINES_MODEL, help="a preset name or model id from models.py")
    ln.add_argument("--workers", type=int, default=8)
    cs = sub.add_parser("cases", help="billed: the situation-dependent documents of each step, grouped into named cases")
    cs.add_argument("--out", type=Path, default=ONTOLOGY_DIR / CASES_FILE)
    cs.add_argument("--records", type=Path, default=ONTOLOGY_DIR / doc_records.RECORDS_FILE)
    cs.add_argument("--lines", type=Path, default=ONTOLOGY_DIR / LINES_FILE, help="the file `lines` wrote")
    cs.add_argument("--model", default=LINES_MODEL, help="a preset name or model id from models.py")
    cs.add_argument("--workers", type=int, default=8)
    dp = sub.add_parser("deps", help="billed: which documents each procedure-side document relies on")
    dp.add_argument("--out", type=Path, default=ONTOLOGY_DIR / DEPENDENCIES_FILE)
    dp.add_argument("--records", type=Path, default=ONTOLOGY_DIR / doc_records.RECORDS_FILE)
    dp.add_argument("--model", default=LINES_MODEL, help="a preset name or model id from models.py")
    dp.add_argument("--parts", type=int, default=4, help="the number of calls the documents are divided over")
    args = ap.parse_args()
    records = json.loads(args.records.read_text())["records"]
    docs = {doc["id"]: doc for doc in load_docs(KNOWLEDGE_DOCUMENTS_DIR)}
    if args.command == "lines":
        raise SystemExit(write_lines(cache(records), doc_records.catalog(), docs, args.model, args.workers, args.out))
    if args.command == "cases":
        raise SystemExit(write_cases(cache(records), doc_records.catalog(), docs, json.loads(args.lines.read_text())["lines"], args.model, args.workers, args.out))
    if args.command == "deps":
        raise SystemExit(write_dependencies(docs, sorted(records), doc_records.catalog(), args.model, args.parts, args.out))
    titles = {doc_id: doc["title"] for doc_id, doc in docs.items()}
    when = json.loads(args.lines.read_text())["lines"] if args.lines else None
    cases = json.loads(args.cases.read_text())["cases"] if args.cases else None
    questions = None
    if args.questions:
        lines_of = json.loads((ONTOLOGY_DIR / WHEN_FILE).read_text())["lines"]
        questions = {doc: lines_of[doc] for doc in question_documents(records, cache(records))}
    catalog = Catalog(cache(records), doc_records.catalog(), titles, request=args.catalog != "full", every_tool=args.catalog == "request-all", when=when,
                      cases=cases, questions=questions)
    ahead = Ahead(catalog, records, doc_records.catalog(), docs) if args.read_ahead else None
    give = None
    if args.examples:
        examples, depends, takes = json.loads(args.examples.read_text())["examples"], must(json.loads(args.deps.read_text())["edges"] if args.deps else []), arguments()
        give = lambda state: request_documents(catalog.entries, state, examples, cases or {}, depends, takes)
    sims = [sim for sim in json.loads(Path(args.results).read_text())["simulations"] if sim.get("messages")][: args.limit]
    with ThreadPoolExecutor(args.workers) as pool:
        rows = list(pool.map(lambda sim: replay(sim, catalog, lambda system, user: ask(system, user, args.effort), ahead, give), sims))
    calls = [turn for row in rows for turn in row["turns"]]
    total = lambda name: sum(turn[name] for turn in calls)
    meta = {"results": args.results, "model": MODEL, "catalog": args.catalog, "effort": args.effort, "lines": str(args.lines) if args.lines else None,
            "cases": str(args.cases) if args.cases else None, "questions": bool(args.questions),
            "examples": str(args.examples) if args.examples else None, "deps": str(args.deps) if args.deps else None,
            "prompt_sha256": hashlib.sha256(catalog.system.encode()).hexdigest(), "ahead_prompt_sha256": hashlib.sha256(ahead.system.encode()).hexdigest() if ahead else None,
            "conversations": len(rows),
            "calls": len(calls), "cost_usd": round(total("cost"), 4), "billed_now_usd": round(total("billed"), 4)}
    args.out.write_text(json.dumps({"meta": meta, "conversations": rows}, indent=1) + "\n")
    reasons = Counter(reason for turn in calls for reason in turn["discarded"])
    print(f"{len(rows)} conversations, {len(calls)} calls -> {args.out}; billed now ${total('billed'):.4f}, answers used ${total('cost'):.4f} "
          f"(${total('cost') / max(1, len(calls)):.5f} per call, ${total('cost') / max(1, len(rows)):.4f} per conversation); "
          f"prompt tokens {total('prompt_tokens') / max(1, len(calls)):.0f} per call, {total('cached_tokens') / max(1, total('prompt_tokens')):.1%} read from the cache")
    print(f"per conversation: steps {sum(len(t['steps']) for t in calls) / max(1, len(rows)):.2f}, steps without a document {sum(len(t['other']) for t in calls) / max(1, len(rows)):.2f}, kinds {sum(len(t['kinds']) for t in calls) / max(1, len(rows)):.2f}, "
          f"conditions {sum(len(t['conditions']) for t in calls) / max(1, len(rows)):.2f}, documents {sum(len(t['given']) for t in calls) / max(1, len(rows)):.2f}; "
          f"discarded {dict(reasons) or 'nothing'}")
    if cases is not None or questions is not None:
        print(f"per conversation: cases {sum(len(t['cases']) for t in calls) / max(1, len(rows)):.2f}, questions {sum(len(t['questions']) for t in calls) / max(1, len(rows)):.2f}")
    if ahead:
        reads = [read for turn in calls for read in turn["ahead"]]
        count = lambda kind: sum(len(read[kind]) for read in reads) / max(1, len(rows))
        print(f"read-ahead: {len(reads)} calls, billed now ${sum(read['billed'] for read in reads):.4f}, answers used ${sum(read['cost'] for read in reads):.4f} "
              f"(${sum(read['cost'] for read in reads) / max(1, len(rows)):.4f} per conversation); per conversation: kinds {count('kinds'):.2f}, look-ups {count('lookups'):.2f}, "
              f"steps {count('steps'):.2f}, documents {count('documents'):.2f}; discarded {dict(Counter(reason for read in reads for reason in read['discarded'])) or 'nothing'}")


if __name__ == "__main__":
    main()
