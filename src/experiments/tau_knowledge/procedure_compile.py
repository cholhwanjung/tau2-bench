"""Compile the plan cache's fragments into procedure graph entries and keep those the train replay accepts
(PLAN 24.15, stage 0b).

usage:
  PYTHONPATH=src uv run python -m experiments.tau_knowledge.procedure_compile prompts [--wider-from COMPILED_DIR]
        PLANS_DIR OUT_DIR [PROCEDURE_ID ...]
  PYTHONPATH=src uv run python -m experiments.tau_knowledge.procedure_compile run PLANS_DIR OUT_DIR --budget DOLLARS
        [--model sonnet55] [--effort high] [--attempts 3] [--wider-from COMPILED_DIR] [PROCEDURE_ID ...]   # billed

prompts writes what would be sent for each fragment to OUT_DIR/prompts/ and prints its size by part. No model call.
run asks a model for one entry per fragment of PLANS_DIR/plans.json, checks each answer, and asks again with what
the checks found, at most --attempts times per fragment. No new call is made once --budget dollars went to new
calls: the answers already kept are still checked. It writes OUT_DIR/graphs.json (verify, the entries that can be
loaded, the train examples) and OUT_DIR/report.json, which says which entries are promoted. Answers are kept in
OUT_DIR/answers/ by request, so a rerun pays only for what is new.

What the model is given for a fragment. All of it is train side: no test task is read, and no gold action.
  - the format of an entry (procedure_graph) and the hand-written entries of procedure_graphs_seed.json, without
    the one for this fragment when there is one
  - the fragment: its steps with where their values came from, its procedure's preconditions and exceptions
  - the documents the passing runs were given: the procedure's source document and the required documents of the
    fragment's train tasks (the cache was built from runs made with golden retrieval)
  - the descriptions of the fragment's tools
  - one passing conversation per train task of the fragment, in full: the first trial among the cache's runs
  - with --wider-from, for a fragment whose promoted entry in COMPILED_DIR names a product (a card, an account
    level) of which the fragment was given a document: every document of the product families of that product's
    category (family_documents). Such an entry wrote the product's rule from the product's own documents, and the
    other products of the category have documents the fragment was never given: on them it can only stop (stage 0c:
    8 of the 12 covered test tasks that did not match stopped there). Without the option nothing changes.
What it answers: the entry and, per conversation, the slot values that customer gave, or null when the conversation
did not carry this procedure out (a fragment also lists the tasks that used its tools under another procedure). The
answer calls these "slots": the pilot's models gave the list form of the file's "examples" when it was called that.

Checks, in this order. What they find goes back to the model with the next attempt.
  1. the answer is the JSON asked for and the entry is well formed (procedure_graph.problems); it can need verify
     and nothing else, so an entry makes its own look-ups
  2. every slot value of an example was given by the customer: it is in their words, a yes-no, or a word of a
     tool's description of one of the entry's arguments, where the options of a choice are listed
     (plan_cache.mentions). Each time the check missed an option, the model replaced a sound slot by a rule of its
     own: in the pilot, when only a slot passed as it is counted, keyword matching on the customer's words; in the
     full compile, when only options written as "one of: 'a', 'b'" counted, a closing reason read off the
     transactions and a delivery option the customer never chose
  3. no expression holds a value of a customer's own records: a record id, a field named ..._id, a name, an email,
     a phone number, an address or a date of birth that no document has
  4. the train replay finds no fault of the entry on the tasks it claims (procedure_replay.check). A look-up
     beyond the reference's ("wider") is no fault and asks for no new answer. When an answer has to be given again
     for another reason it is told with the rest: the instructions say that look-ups are compared
An entry is promoted when the replay finds no fault of it on a task that starts it and checks 1 to 3 found nothing
in its last answer. Gold is read by the replay only; what reaches the model of it is the replay's verdict on train
tasks (a call missed or added).

A task's examples start with verify, with the slots of the passing run's own verification call (the customer's
record: these examples do not judge verify), then run the entries that claim the task in the order the run first
called a tool of their procedure. Fragments with the same steps and the same tasks are one unit there: the cache
attributes the same calls to each of them, so a task runs one of them. The fragment being judged stands for its own
unit; another unit is run by its first fragment that claims the task, one nothing was found in before the others.
(The first full compile ran them all one after another: the second then repeated the first one's state change and
was held at fault for it.) The list ends before a unit none of whose fragments has a loadable entry yet, as a replay
ends at an entry that stops: the task then says nothing of the entries after it. Fragments are worked on in the
order of the runs, twice, so that an entry that had to wait for an earlier one gets its verdict in the second pass.
"""
import argparse
import ast
import hashlib
import json
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from loguru import logger

from experiments.tau_knowledge import plan_cache as pc
from experiments.tau_knowledge import procedure_graph as pg
from experiments.tau_knowledge import procedure_replay as pr
from experiments.tau_knowledge.models import resolve
from experiments.tau_knowledge.ontology import category_of, family_of
from tau2.domains.banking_knowledge.tools import KnowledgeTools, KnowledgeUserTools, format_discoverable_tool_for_agent, parse_discoverable_tool_docstring
from tau2.domains.banking_knowledge.utils import KNOWLEDGE_DOCUMENTS_DIR, KNOWLEDGE_TASK_SET_PATH

SEED_PATH = Path(__file__).with_name("procedure_graphs_seed.json")
IDENTITY = ("name", "email", "phone_number", "address", "date_of_birth")  # the fields of a customer's own record
MAX_TOKENS = 32000  # thinking counts toward it: the preset's 16000 can cut an answer off
INSTRUCTIONS = """You write one entry of a procedure graph for the customer support of a bank.

An entry is a small program for one support procedure. Once a customer's request is known to be this procedure, a deterministic engine runs the entry in place of the support agent, so that the same request on the same account data always leads to the same tool calls. The engine cannot talk and cannot judge: what it does has to follow from the slots (what the customer said), from the outputs of the tools it calls, and from rules you take from the documents.

Below are the format of an entry with a file of entries written by hand, then one procedure: the steps taken by conversations that resolved it correctly, the documents those conversations were given, the procedure's tools, and one such conversation per customer scenario.

How to write the entry
- The entry needs "verify" and no other entry. After verify, `user` is the verified customer's record as verify read it (user['user_id'], user['name'], ...) and `now` is the answer of the clock tool. Do not repeat verify's calls. Every other look-up the procedure needs is made inside the entry, also when another procedure would make the same one.
- A node names a tool by its own name. The engine unlocks an agent's tool, gives the customer a tool and wraps the call itself. A step the customer runs has "actor": "customer".
- A slot holds something only the customer can supply: which account or card they mean, an address, a choice among the options a tool lists, a yes or no. Whatever a tool output or a rule of the documents determines (an id, an amount, which transactions qualify, whether a condition holds) is computed in the entry and is never a slot.
- Conditions, rates, limits, fees and the choice among a tool's options come from the documents: write them as rules. Constants come from the documents and the tool descriptions, never from one customer's records.
- Each conversation shows one customer. The entry has to act correctly for any customer the documents cover. Where the documents do not settle what to do, the entry stops instead of guessing: only(...) stops when it finds none or several, and so does reading a key a dict does not have. Leaving out an account, a card or a transaction of a kind the documents given say nothing of would be deciding that nothing is due: there too the entry stops.
- Today's date comes from `now` (days(a, now) counts the days since a); no date is written into the entry.
- The entry makes the calls the procedure requires and no other. It will be run on the starting data of each conversation and its calls compared with reference calls: every call that changes something, and every look-up with a tool that has to be unlocked.
- Expressions sit in JSON strings: escape quotes and backslashes accordingly.

Answer with one JSON object and nothing else:
{"entry": ENTRY, "slots": {"task_NNN": {slot: value, ...} or null, ...}}
"slots" has one key per conversation given. Its value is an object with the values that customer gave for this entry's slots, written as the tools take them: {} when the entry has no slot, never the list form of the file's "examples", and nothing of verify. It is null when the conversation did not carry this procedure out (it used the same tools for another procedure, or the procedure did not apply)."""


@dataclass
class Material:
    plans: dict  # plans.json of the plan cache: the fragments and what they were built from
    runs: dict[str, dict]  # train task -> the passing run shown for it
    tasks: dict[str, dict]  # train task -> its task file
    seed: dict  # the hand-written graphs: verify, and the entries shown as examples
    wider: dict[str, list[str]] = field(default_factory=dict)  # fragment -> the documents of product families it is given as well


def load(plans_dir: str | Path, wider_from: str | Path | None = None) -> Material:
    plans = pc.load(plans_dir, "plans.json")
    meta = plans["meta"]
    passes = None if meta["passes"] == "reward 1" else json.loads(Path(meta["passes"]).read_text())
    runs: dict[str, dict] = {}
    for sim in sorted(pc.passing(json.loads(Path(meta["results"]).read_text()), passes), key=lambda sim: sim.get("trial", 0)):
        runs.setdefault(sim["task_id"], sim)  # passing() refuses a run of a task outside the train split
    tasks = {task_id: json.loads((Path(KNOWLEDGE_TASK_SET_PATH) / f"{task_id}.json").read_text()) for task_id in runs}
    material = Material(plans, runs, tasks, pg.load(SEED_PATH))
    if wider_from is not None:
        entries = json.loads((Path(wider_from) / "graphs.json").read_text())["entries"]
        promoted = [pid for pid, found in json.loads((Path(wider_from) / "report.json").read_text())["entries"].items() if found["promoted"]]
        material.wider = {pid: added for pid in promoted if (added := family_documents(pid, entries[pid], material))}
    return material


# --- what the model is given ---------------------------------------------------------------------

def transcript(sim: dict) -> str:
    """A saved conversation as text: what was said, each tool call under the tool's own name, each answer in full."""
    names, lines = {}, []
    for message in sim["messages"]:
        if message["role"] == "tool":
            lines.append(f"answer to {names.get(message['id'], 'a call')}:\n{message.get('content') or ''}")
            continue
        who = "agent" if message["role"] == "assistant" else "customer"
        if message.get("content"):
            lines.append(f"{who}: {message['content']}")
        for call in message.get("tool_calls") or []:
            if call["name"] in pc.WRAPPERS:
                via, name_key = pc.WRAPPERS[call["name"]]
                tool, arguments = call["arguments"][name_key], call["arguments"].get("arguments") or "{}"
                lines.append({"unlock": f"{who} unlocks {tool}", "give": f"{who} gives the customer {tool}({arguments})", "call": f"{who} calls {tool}({arguments})"}[via])
            else:
                tool = call["name"]
                lines.append(f"{who} calls {tool}({json.dumps(call['arguments'])})")
            names[call["id"]] = tool
    return "\n".join(lines)


def procedure_text(pid: str, plans: dict) -> str:
    fragment = plans["fragments"][pid]
    lines = [
        f"{pid}: {fragment['name']}",
        f"When it applies: {plans['procedures'][pid]['trigger']}",
        f"Steps of {fragment['runs']} passing conversation(s) of train task(s) {', '.join(fragment['tasks'])}, written as an agent makes them. "
        "[fixed]: every conversation had the step, the same number of times. [variable]: only some had it, or the number differed. "
        "per item: once for each account, card or transaction. values: where each argument's value was first seen, with the number of conversations.",
        pc.numbered(fragment["steps"]),
    ]
    lines += [f"{part.capitalize()}:\n{fragment[part]}" for part in ("preconditions", "exceptions") if fragment[part]]
    return "\n".join(lines)


def tool_text(tool: str) -> str:
    method = next(getattr(kit, tool) for kit in (KnowledgeTools, KnowledgeUserTools) if hasattr(kit, tool))
    return format_discoverable_tool_for_agent(parse_discoverable_tool_docstring(method))


def given_documents(pid: str, material: Material) -> list[str]:
    """The documents the passing runs of a fragment's tasks were given: the procedure's own, then the required ones."""
    fragment = material.plans["fragments"][pid]
    required = {doc_id for task_id in fragment["tasks"] for doc_id in material.tasks[task_id]["required_documents"]}
    return [fragment["document"], *sorted(required - {fragment["document"]})]


def topic(family: str) -> str:
    """What a family of documents is about, as records name it: doc_checking_accounts_green_account_(checking) is 'green account'."""
    return re.sub(r"_\((checking|savings)\)$", "", family[len(f"doc_{category_of(family)}_"):]).replace("_", " ")


def family_documents(pid: str, entry: dict, material: Material) -> list[str]:
    """The documents of the product families an entry took its rules from only in part, without those the fragment
    was given already. A product family is a family of documents that holds no procedure document. The entry names
    a product when a text constant of an expression has the family's topic in it; when the fragment was given a
    document of that family, every product family of the family's category is returned."""
    families: dict[str, list[str]] = {}
    for path in sorted(KNOWLEDGE_DOCUMENTS_DIR.glob("*.json")):
        families.setdefault(family_of(path.stem), []).append(path.stem)
    procedures = {other.split("#")[0] for other in material.plans["procedures"]}
    products = {family: topic(family) for family, ids in families.items() if not procedures & set(ids)}
    named = set()
    for text in constants(entry):
        taken: list[tuple[int, int]] = []  # the longest topic at a place is the one named: 'light green account' is not 'green account'
        for family, name in sorted(products.items(), key=lambda item: -len(item[1])):
            for found in re.finditer(rf"(?<![a-z]){re.escape(name)}(?![a-z])", text.lower()):
                if not any(start < found.end() and found.start() < end for start, end in taken):
                    taken.append(found.span())
                    named.add(family)
    given = set(given_documents(pid, material))
    categories = {category_of(family) for family in named if given & set(families[family])}
    return sorted(doc_id for family in products if category_of(family) in categories for doc_id in families[family] if doc_id not in given)


def sections(pid: str, material: Material) -> dict[str, str]:
    """What the model is given for a fragment, by part (see the module docstring)."""
    fragment = material.plans["fragments"][pid]
    shown = {entry_id: entry for entry_id, entry in material.seed["entries"].items() if entry_id != pid}  # not the answer itself
    examples = {task_id: [a for a in activations if a["entry"] in shown] for task_id, activations in material.seed["examples"].items()}
    tools = dict.fromkeys(tool for step in fragment["steps"] for tool in (*step.get("look_up_first", ()), step["tool"]))
    documents = [json.loads((KNOWLEDGE_DOCUMENTS_DIR / f"{doc_id}.json").read_text()) for doc_id in (*given_documents(pid, material), *material.wider.get(pid, ()))]
    return {
        "instructions": INSTRUCTIONS,
        "format": pg.__doc__[pg.__doc__.index("A procedure is cached"):].rstrip()
        + f"\nEvery helper: {', '.join(sorted(pg.HELPERS))}. Methods of texts and dicts: {', '.join(sorted(pg.METHODS))}.",
        "hand_written": json.dumps({"entries": shown, "examples": examples}, indent=1),
        "procedure": procedure_text(pid, material.plans),
        "documents": "\n\n".join(f'<document id="{doc["id"]}" title="{doc["title"]}">\n{doc["content"]}\n</document>' for doc in documents),
        "tools": "\n\n".join(tool_text(tool) for tool in tools if tool in pr.DISCOVERABLE),
        "conversations": "\n\n".join(f'<conversation task="{task_id}">\n{transcript(material.runs[task_id])}\n</conversation>' for task_id in fragment["tasks"]),
    }


def system(pid: str, material: Material) -> str:
    """The part of a request that stays the same over the attempts on a fragment: the preset caches it."""
    return "\n\n".join(text if name == "instructions" else f"<{name}>\n{text}\n</{name}>" for name, text in sections(pid, material).items())


def request(pid: str, previous: str | None = None, found: list[str] = ()) -> str:
    """The user message of an attempt: the first one, or one that follows an answer the checks found something in."""
    ask = f"Write the entry for procedure {pid}."
    if previous is None:
        return ask
    return (
        f"{ask}\n\nYour previous answer:\n{previous}\n\nWhat the checks found in it:\n" + "\n".join(f"- {line}" for line in found)
        + "\n\nAnswer again in the same form with the entry corrected. Correct the rule that led to each finding: "
        "a customer's own values (an id, an amount of theirs) do not belong in the entry."
    )


# --- checking an answer --------------------------------------------------------------------------

def parse(text: str) -> dict:
    """The answer as {"entry": {...}, "slots": {...}}; ValueError says what is wrong with it. The object is read
    wherever it starts: a model that explains itself first has still answered."""
    decoder, wrong = json.JSONDecoder(), None
    for start in (found.start() for found in re.finditer(r"\{", text)):
        try:
            answer = decoder.raw_decode(text, start)[0]
        except json.JSONDecodeError as error:
            wrong = wrong or f"the answer is not one JSON object: {error}"
            continue
        if isinstance(answer.get("entry"), dict) and isinstance(answer.get("slots"), dict):
            return answer
        wrong = wrong or 'the answer must be {"entry": {...}, "slots": {...}}'
    raise ValueError(wrong or "the answer is not one JSON object: it has no {")


def described(tool: str, argument: str) -> str:
    """What a tool's description says of an argument: the options of a choice are listed there, quoted or not."""
    doc = next((getattr(kit, tool).__doc__ or "" for kit in (KnowledgeTools, KnowledgeUserTools) if hasattr(kit, tool)), "")
    line = re.search(rf"^\s*{re.escape(argument)} \(.*$", doc, re.MULTILINE)
    return line.group(0) if line else ""


def unsaid(entry: dict, slots: dict, said: str) -> list[str]:
    """The slots whose value the customer did not give (check 2). said: everything the customer wrote."""
    options = "\n".join(described(node["tool"], argument) for node in entry["nodes"] if "tool" in node for argument in node.get("args") or {})

    def given(value) -> bool:
        if value is None or isinstance(value, bool):
            return True
        if isinstance(value, (list, dict)):
            return all(given(item) for item in (value.values() if isinstance(value, dict) else value))
        return pc.mentions(value, said) or (isinstance(value, str) and pc.mentions(value, options))

    return [slot for slot, value in slots.items() if not given(value)]


def own_values(sim: dict) -> set[str]:
    """What identifies the customer in the tool outputs of a run and no document has (check 3)."""
    out = set()
    for message in sim["messages"]:
        if message["role"] != "tool":
            continue
        listed = pg.parsed(message.get("content") or "")
        for record in [*pg.records(message.get("content") or ""), *(listed if isinstance(listed, list) else [])]:
            if isinstance(record, dict):
                out |= {v for field, v in record.items() if isinstance(v, str) and (field == "Record ID" or field.endswith("_id") or field in IDENTITY)}
    return {value for value in out if len(value) >= 4 and not pc.mentions(value, pc.documents_text())}


def constants(entry: dict) -> set[str]:
    """The text constants in the expressions of an entry."""
    return {
        part.value
        for node in entry["nodes"] for _, expr, _ in pg.expressions(node) if isinstance(expr, str)
        for part in ast.walk(ast.parse(expr, mode="eval")) if isinstance(part, ast.Constant) and isinstance(part.value, str)
    }


def first_call(pid: str, task_id: str, material: Material) -> int:
    """Where the passing run of a task first called a tool the ontology names under the procedure."""
    own = set(material.plans["procedures"][pid]["tools"])
    steps = pc.run_steps(material.runs[task_id])
    return next((place for place, step in enumerate(steps) if step["tool"] in own), len(steps))


def verify_slots(sim: dict) -> dict | None:
    """verify's slots for a run, from the run's own verification call."""
    call = next((step for step in pc.run_steps(sim) if step["tool"] == "log_verification"), None)
    return call and {"customer_name": call["arguments"]["name"], **{field: call["arguments"][field] for field in ("date_of_birth", "email", "phone_number", "address")}}


def grouped(pids: list[str], fragments: dict) -> list[list[str]]:
    """Fragments in the order given, those with the same steps and the same tasks together as one unit."""
    out: list[list[str]] = []
    for pid in pids:
        unit = next((unit for unit in out if all(fragments[unit[0]][part] == fragments[pid][part] for part in ("steps", "tasks"))), None)
        out.append([pid]) if unit is None else unit.append(pid)
    return out


def units(task_id: str, material: Material) -> list[list[str]]:
    """The fragments that list a task, in the order of its run, those with the same steps and the same tasks
    together: the cache attributes the same calls to each of them, so one of them is run for all."""
    fragments = material.plans["fragments"]
    return grouped(sorted((pid for pid in fragments if task_id in fragments[pid]["tasks"]), key=lambda pid: (first_call(pid, task_id, material), pid)), fragments)


def assemble(state: dict[str, dict], material: Material, tasks: list[str] | None = None, judged: str | None = None) -> dict:
    """The graphs of the answers so far: verify, every entry that can be loaded, and the examples of the train
    tasks that have a fragment (of `tasks` only, when given). judged: the fragment that stands for its own unit."""
    examples = {}
    for task_id in tasks or sorted({task_id for fragment in material.plans["fragments"].values() for task_id in fragment["tasks"]}):
        slots = verify_slots(material.runs[task_id])
        examples[task_id] = [{"entry": "verify", "slots": slots}] if slots else []
        for unit in units(task_id, material):
            loaded = [judged] if judged in unit else [pid for pid in unit if pid in state and state[pid]["entry"] is not None]
            if not loaded:
                break  # the task says nothing of the entries after this unit
            claiming = sorted((pid for pid in loaded if task_id in state[pid]["examples"]), key=lambda pid: bool(state[pid]["static"] or state[pid]["faults"]))
            if claiming:
                examples[task_id].append({"entry": claiming[0], "slots": state[claiming[0]]["examples"][task_id]})
    entries = {pid: mine["entry"] for pid, mine in state.items() if mine["entry"] is not None}
    return {"entries": {"verify": material.seed["entries"]["verify"], **entries}, "examples": examples}


def examine(pid: str, state: dict[str, dict], material: Material) -> None:
    """Check the latest answer for a fragment (checks 1 to 4) and note in its state what was found: `static` by
    checks 1 to 3, `faults` by the replay, and `found`, which has the faults with the look-ups beyond the reference's."""
    mine = state[pid]
    mine.update(entry=None, examples={}, static=[], faults=[], found=[])
    tasks = material.plans["fragments"][pid]["tasks"]
    try:
        answer = parse(mine["answer"])
    except ValueError as error:
        mine["static"] = [str(error)]
        return
    entry, examples = answer["entry"], answer["slots"]
    if set(examples) != set(tasks) or not all(slots is None or isinstance(slots, dict) for slots in examples.values()):
        mine["static"] = [f'"slots" must give an object of the entry\'s slots, or null, for {", ".join(tasks)} and for no other task']
        return
    claimed = {task_id: slots for task_id, slots in examples.items() if slots is not None}
    alone = {"entries": {"verify": material.seed["entries"]["verify"], pid: entry}, "examples": {task_id: [{"entry": pid, "slots": slots}] for task_id, slots in claimed.items()}}
    mine["static"] = pg.problems(alone)
    if mine["static"]:
        return
    mine.update(entry=entry, examples=claimed)
    for task_id, slots in claimed.items():
        said = "\n".join(message["content"] for message in material.runs[task_id]["messages"] if message["role"] == "user" and message.get("content"))
        mine["static"] += [
            f"{task_id}: the customer did not give {slots[slot]!r}, the value of slot {slot!r}; a slot holds what the customer said, the rest is computed in the entry"
            for slot in unsaid(entry, slots, said)
        ]
    theirs = set().union(*(own_values(material.runs[task_id]) for task_id in tasks))
    mine["static"] += [f"an expression holds {text!r}, a value of one customer's own records" for text in sorted(constants(entry)) if any(value in text for value in theirs)]
    results, _ = pr.check(assemble(state, material, tasks, pid), material.tasks)
    said_of = {"stopped": "the entry stopped: {}", "extra": "it made a call the reference does not have: {}({})", "missing": "it did not make a call the reference has: {}({})"}
    said_of["wider"] = said_of["extra"]
    place = {"stopped": 0, "extra": 0, "wider": 1, "missing": 2}  # what it did beyond the reference, then what it did not do
    for task_id, result in results.items():
        for kind, *what in sorted([*result["faults"].get(pid, ()), *(["wider", *key] for key in result["wider"].get(pid, ()))], key=lambda item: place[item[0]]):
            mine["found"].append(f"{task_id}: {said_of[kind].format(*what)}")
            mine["faults"] += mine["found"][-1:] if kind != "wider" else []


# --- asking the model ----------------------------------------------------------------------------

def call_model(model: str, effort: str, system: str, user: str, **transport) -> dict:
    """One billed call through the preset: the answer, why it ended, the tokens and the cost. transport: a
    stand-in client for the tests."""
    from litellm import completion

    from tau2.utils.llm_utils import get_response_cost

    model_id, args = resolve(model, effort)
    if "max_tokens" in args:
        args = {**args, "max_tokens": MAX_TOKENS}
    response = completion(model=model_id, messages=[{"role": "system", "content": system}, {"role": "user", "content": user}], num_retries=3, **args, **transport)
    usage = response.usage
    return {
        "content": response.choices[0].message.content or "",
        "finish": response.choices[0].finish_reason,
        "usage": {name: getattr(usage, name, None) for name in ("prompt_tokens", "completion_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")},
        "cost": get_response_cost(response),
        "model": model_id,
        "effort": effort,
        "created_at": datetime.now().isoformat(),
    }


class OverBudget(Exception):
    pass


class Answers:
    """ask(system, user): the model's answer, kept on disk by request. A new call is refused once `budget`
    dollars went to new calls."""

    def __init__(self, directory: Path, model: str, effort: str, budget: float, call=call_model):
        self.directory, self.model, self.effort, self.budget, self.call, self.spent = directory, model, effort, budget, call, 0.0

    def __call__(self, system: str, user: str) -> dict:
        key = hashlib.sha256("\x00".join((self.model, self.effort, system, user)).encode()).hexdigest()
        path = self.directory / f"{key}.json"
        if path.exists():
            return json.loads(path.read_text())
        if self.spent >= self.budget:
            raise OverBudget(f"${self.spent:.2f} went to new calls, the budget is ${self.budget:.2f}")
        record = {"asked": user.split("\n", 1)[0], **self.call(self.model, self.effort, system, user)}
        self.spent += record["cost"]
        self.directory.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(record, indent=1) + "\n")
        return record


def work(pid: str, state: dict[str, dict], material: Material, ask, attempts: int) -> None:
    """Ask for a fragment's entry and check it, again with what was found, until nothing is found or the attempts
    are used up. An answer already there is checked again first: the entries before it may have changed."""
    mine = state.setdefault(pid, {"attempts": 0, "cost": 0.0, "answer": None, "entry": None, "examples": {}, "static": [], "faults": [], "found": []})
    while True:
        if mine["answer"] is not None:
            examine(pid, state, material)
            if not (mine["static"] or mine["faults"]):
                return
        if mine["attempts"] >= attempts:
            return
        reply = ask(system(pid, material), request(pid, mine["answer"], mine["static"] + mine["found"]))
        mine["attempts"] += 1
        mine["cost"] += reply["cost"]
        mine["answer"] = reply["content"] if reply["finish"] != "length" else "(the answer was cut off at the token limit)"


def ordered(pids: list[str], material: Material) -> list[str]:
    """Fragments in the order of the runs: by where, on average, the runs of their tasks first called a tool of theirs."""
    def place(pid: str) -> float:
        tasks = material.plans["fragments"][pid]["tasks"]
        return sum(first_call(pid, task_id, material) for task_id in tasks) / len(tasks)

    return sorted(pids, key=lambda pid: (place(pid), pid))


def report(state: dict[str, dict], material: Material) -> tuple[dict, dict]:
    """(the graphs of the last answers, what became of each fragment and of each train task). A fragment is judged
    standing for its own unit; a task is replayed with one fragment per unit, as the graphs' examples say."""
    graphs = assemble(state, material)
    entries = {}
    for pid, mine in state.items():
        own = pr.check(assemble(state, material, material.plans["fragments"][pid]["tasks"], pid), material.tasks)[0] if mine["entry"] is not None else {}
        faults = {task_id: result["faults"][pid] for task_id, result in own.items() if pid in result["faults"]}
        entries[pid] = {
            "promoted": bool(faults) and not any(faults.values()) and not mine["static"],
            "attempts": mine["attempts"],
            "cost": mine["cost"],
            "claims": sorted(mine["examples"]),
            "judged_on": sorted(faults),
            "static": mine["static"],
            "faults": {task_id: found for task_id, found in faults.items() if found},
            "wider": {task_id: result["wider"][pid] for task_id, result in own.items() if pid in result["wider"]},
        }
    tasks = {task_id: {name: result[name] for name in ("exact", "db_match", "stopped", "missing")} for task_id, result in pr.check(graphs, material.tasks)[0].items()}
    return graphs, {"entries": entries, "tasks": tasks}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    for name, about in (("prompts", "write what would be sent, call no model"), ("run", "billed: compile, check, correct")):
        command = sub.add_parser(name, help=about)
        command.add_argument("plans_dir", help="the directory of the plan cache's plans.json")
        command.add_argument("out", help="where prompts/, answers/, graphs.json and report.json go")
        command.add_argument("procedures", nargs="*", help="fragments to work on (default: all)")
        command.add_argument("--wider-from", help="a compiled directory: fragments whose promoted entry there names a product it was given documents of get the documents of the product families")
    run = sub.choices["run"]
    run.add_argument("--budget", type=float, required=True, help="dollars of new model calls after which no further call is made")
    run.add_argument("--model", default="sonnet55")
    run.add_argument("--effort", default="high")
    run.add_argument("--attempts", type=int, default=3, help="answers asked per fragment at most")
    args = ap.parse_args()
    logger.disable("tau2")  # the environment logs every tool answer
    material, out = load(args.plans_dir, args.wider_from), Path(args.out)
    if unknown := sorted(set(args.procedures) - set(material.plans["fragments"])):
        raise SystemExit(f"no such fragment: {', '.join(unknown)}")
    pids = ordered(args.procedures or list(material.plans["fragments"]), material)
    if args.command == "prompts":
        (out / "prompts").mkdir(parents=True, exist_ok=True)
        for number, pid in enumerate(pids, 1):
            (out / "prompts" / f"{number:02d}_{re.sub(r'[^A-Za-z0-9]+', '_', pid)}.txt").write_text(f"{system(pid, material)}\n\n=== user ===\n{request(pid)}\n")
            print(pid, *(f"{name} {len(text)}" for name, text in sections(pid, material).items()))
        return
    ask, state = Answers(out / "answers", args.model, args.effort, args.budget), {}
    for _ in range(2):  # the second pass gives an entry that had to wait for an earlier one its verdict
        for pid in pids:
            try:
                work(pid, state, material, ask, args.attempts)
            except OverBudget as stop:
                print(f"{pid}: not asked again: {stop}")
            print(f"{pid}: {state[pid]['attempts']} answer(s), ${state[pid]['cost']:.2f}, {len(state[pid]['static']) + len(state[pid]['faults'])} finding(s)", flush=True)
    graphs, found = report(state, material)
    made = {"model": args.model, "effort": args.effort, "attempts": args.attempts, "plans": args.plans_dir, "created_at": datetime.now().isoformat()}
    if args.wider_from:
        made |= {"wider_from": args.wider_from, "wider": {pid: len(added) for pid, added in material.wider.items()}}
    paid = sum(mine["cost"] for mine in state.values())
    out.mkdir(parents=True, exist_ok=True)
    (out / "graphs.json").write_text(json.dumps({"about": {**made, "source": "procedure_compile.py; report.json says which entries are promoted"}, **graphs}, indent=1) + "\n")
    (out / "report.json").write_text(json.dumps({"meta": {**made, "budget": args.budget, "new_calls_cost": ask.spent, "answers_cost": paid}, **found}, indent=1) + "\n")
    promoted = [pid for pid, entry in found["entries"].items() if entry["promoted"]]
    print(f"promoted {len(promoted)} of {len(state)} fragment(s); answers cost ${paid:.2f}, of which new ${ask.spent:.2f}")
    print("->", out / "graphs.json", "and", out / "report.json")


if __name__ == "__main__":
    main()
