"""Procedure graphs: a cached procedure as a graph that code runs (PLAN section 24.15, stage 0a).

A procedure is cached as an entry. Its nodes are tool calls and rules, listed in the order they run; an edge goes
to a node from everything its expressions read (a slot, an earlier node, a node of an entry it needs). Given the
same slots and the same tool outputs, an entry makes the same calls with the same arguments: no model is involved.

File
  {"entries": {entry id: ENTRY}, "examples": {task id: [{"entry": entry id, "slots": {slot: value}}]}}

ENTRY
  name     what the procedure is
  needs    entries that must have run earlier in the conversation; this entry may read their slots and nodes
  slots    {slot: what it is}: the values that come from the customer's words, given by whoever starts the entry
  nodes    [NODE]

NODE, a tool call
  id       the name its output is read by; like a slot's name, lowercase letters, digits and underscores
  tool     the tool, by its own name; the engine adds the unlocking, the giving and the call wrapper
  actor    "agent" (default) or "customer": the customer runs it, after the agent gave the tool when it must
  args     {argument: EXPR}; an argument whose value is None is left out
  when     EXPR; when it is false the node is skipped and its value is None
  foreach  EXPR giving a list; one call per element, read as `item` in args; the value is the list of outputs
NODE, a rule
  id, set  EXPR; the value is what it evaluates to
  when     as above

EXPR is text holding a Python expression over the slots, the node ids and the helpers; a JSON number, boolean or
null stands for itself. Allowed: literals, operators, comparisons, subscripts, conditionals, comprehensions,
f-strings, calls of the helpers and of a few text and dict methods. The value of a tool node is the tool's
output, as the text an agent would be shown. Helpers besides the usual len, sum, min, max, round, sorted, ...:
  records(text)          the records a tool output lists, each {"table", "Record ID", field: text, ...}
  parsed(text)           the value of a tool output that is JSON (a list of cards, ...), None when it is not JSON
  search(pattern, text)  the first group (or the whole match) of a regular expression, None when absent
  search_all(pattern, text)  every match in order, as re.findall gives them: for outputs that list without records
  num(text)              the first number in a text: "$1,702.24" is 1702.24, "126 points" is 126.0
  days(a, b)             days from date a to date b, each "MM/DD/YYYY" or "YYYY-MM-DD" somewhere in a text
  only(list)             its single element; with none or several the entry stops, it does not pick one
"""
import ast
import json
import re
from collections import Counter
from dataclasses import dataclass
from datetime import date
from functools import lru_cache
from typing import Container, Generator, Iterator

ID = re.compile(r"[a-z][a-z0-9_]*\Z")
ENTRY_KEYS = {"name", "needs", "slots", "nodes"}
NODE_KEYS = {"tool": {"id", "tool", "actor", "args", "when", "foreach"}, "set": {"id", "set", "when"}}
OPENERS = {"agent": ("unlock_discoverable_agent_tool", "agent_tool_name"), "customer": ("give_discoverable_user_tool", "discoverable_tool_name")}
WRAPPERS = {"agent": ("call_discoverable_agent_tool", "agent_tool_name"), "customer": ("call_discoverable_user_tool", "discoverable_tool_name")}
FAILED = ("Error", "Failed")  # how a banking tool starts its answer when it did nothing


# --- helpers an expression may call --------------------------------------------------------------

def records(text) -> list[dict]:
    """The records a tool output lists, in order: every field as text, with the table and the record id."""
    out, table, record = [], None, None
    for line in str(text).splitlines():
        if found := re.match(r"Found \d+ record\(s\) in '(.*)':$", line.strip()):
            table, record = found[1], None
        elif head := re.match(r"\d+\. Record ID: (.*)$", line.strip()):
            record = {"table": table, "Record ID": head[1]}
            out.append(record)
        elif record is not None and (field := re.match(r" {3}(\S[^:]*): ?(.*)$", line)):
            record[field[1]] = field[2]
        elif not line.strip():
            record = None
    return out


def parsed(text):
    try:
        return json.loads(str(text))
    except json.JSONDecodeError:
        return None


def search(pattern: str, text):
    match = re.search(pattern, str(text))
    if not match:
        return None
    return match[1] if match.groups() else match[0]


def search_all(pattern: str, text) -> list:
    return re.findall(pattern, str(text))


def num(text):
    match = re.search(r"(-?)\$?(\d[\d,]*(?:\.\d+)?)", str(text))
    return float(match[1] + match[2].replace(",", "")) if match else None


def _day(text) -> date:
    if iso := re.search(r"(\d{4})-(\d{2})-(\d{2})", str(text)):
        return date(int(iso[1]), int(iso[2]), int(iso[3]))
    us = re.search(r"(\d{2})/(\d{2})/(\d{4})", str(text))
    if not us:
        raise ValueError(f"no date in {text!r}")
    return date(int(us[3]), int(us[1]), int(us[2]))


def days(a, b) -> int:
    return (_day(b) - _day(a)).days


def only(items):
    if len(items) != 1:
        raise ValueError(f"expected one, got {len(items)}")
    return items[0]


HELPERS = {f.__name__: f for f in (len, sum, min, max, abs, round, sorted, any, all, zip, str, int, float, bool, list, set, records, parsed, search, search_all, num, days, only)}
METHODS = {"lower", "upper", "strip", "startswith", "endswith", "split", "replace", "join", "get", "items", "keys", "values"}
SYNTAX = (
    ast.Expression, ast.Constant, ast.Name, ast.Load, ast.Store, ast.Subscript, ast.Slice, ast.List, ast.Tuple, ast.Dict, ast.Set,
    ast.BoolOp, ast.And, ast.Or, ast.BinOp, ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.UnaryOp, ast.Not, ast.USub,
    ast.Compare, ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.In, ast.NotIn, ast.Is, ast.IsNot, ast.IfExp,
    ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp, ast.comprehension, ast.Call, ast.keyword, ast.Attribute,
    ast.JoinedStr, ast.FormattedValue,
)


# --- expressions ---------------------------------------------------------------------------------

@lru_cache(maxsize=None)
def compiled(expr: str):
    """(code, the names it reads) of an expression; ValueError when it goes outside the allowed syntax."""
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as error:
        raise ValueError(f"not an expression: {expr!r} ({error.msg})") from None
    called = {id(node.func) for node in ast.walk(tree) if isinstance(node, ast.Call)}
    for node in ast.walk(tree):
        if not isinstance(node, SYNTAX):
            raise ValueError(f"{type(node).__name__} is not allowed: {expr!r}")
        if isinstance(node, ast.Attribute) and (id(node) not in called or node.attr not in METHODS):
            raise ValueError(f".{node.attr} is not allowed: {expr!r}")
        if isinstance(node, ast.Call) and not isinstance(node.func, ast.Attribute) and getattr(node.func, "id", None) not in HELPERS:
            raise ValueError(f"only the helpers can be called: {expr!r}")
    names = [node for node in ast.walk(tree) if isinstance(node, ast.Name)]
    bound = {node.id for node in names if isinstance(node.ctx, ast.Store)}
    return compile(tree, "<expr>", "eval"), frozenset(node.id for node in names) - bound - set(HELPERS)


def evaluate(expr, values: dict):
    """The value of an expression over the given names; a value that is not text stands for itself."""
    if not isinstance(expr, str):
        return expr
    return eval(compiled(expr)[0], {"__builtins__": {}, **HELPERS, **values})  # one namespace, so comprehensions see it


def reads(expr) -> frozenset[str]:
    return compiled(expr)[1] if isinstance(expr, str) else frozenset()


# --- the graph: what each node reads, and whether a file is well formed -------------------------------

def expressions(node: dict) -> list[tuple[str, object, frozenset[str]]]:
    """(label, expression, names it may read beyond the entry's) for every expression of a node."""
    item = frozenset({"item"}) if "foreach" in node else frozenset()
    out = [(key, node[key], frozenset()) for key in ("when", "foreach", "set") if key in node]
    return out + [(f"args.{name}", expr, item) for name, expr in (node.get("args") or {}).items()]


def edges(entry: dict) -> list[tuple[str, str]]:
    """(name read, node that reads it) for every node of an entry, in the order the nodes are listed."""
    return [
        (name, node["id"])
        for node in entry["nodes"]
        for name in sorted(set().union(*(reads(expr) - local for _, expr, local in expressions(node))))
    ]


SHAPE = "an entry has a list of nodes, each an object with a text id; its slots are an object, its needs a list"


def shaped(entry) -> bool:
    return (
        isinstance(entry, dict) and isinstance(entry.get("slots") or {}, dict) and isinstance(entry.get("needs") or [], list)
        and isinstance(entry.get("nodes"), list) and bool(entry["nodes"])
        and all(isinstance(node, dict) and isinstance(node.get("id"), str) for node in entry["nodes"])
    )


def names(entry: dict) -> list[str]:
    """The slots and the node ids of an entry: what its own expressions and those of later entries may read."""
    return list(entry.get("slots") or {}) + [node["id"] for node in entry["nodes"]]


def needed(entries: dict, entry_id: str) -> set[str]:
    """Every defined entry an entry needs, directly or through another one."""
    out, todo = set(), list(entries[entry_id].get("needs") or [])
    while todo:
        need = todo.pop()
        if need in entries and need not in out:
            out.add(need)
            todo.extend(entries[need].get("needs") or [])
    return out


def problems(graphs: dict) -> list[str]:
    """What is wrong with a file of entries, as text; empty when it can be run."""
    entries = graphs.get("entries") or {}
    out = [f"{entry_id}: {SHAPE}" for entry_id, entry in entries.items() if not shaped(entry)]
    if out:
        return out  # nothing below can be said of a file that has no such shape
    for entry_id, entry in entries.items():
        def say(text: str) -> None:
            out.append(f"{entry_id}: {text}")

        if set(entry) - ENTRY_KEYS:
            say(f"unknown keys {sorted(set(entry) - ENTRY_KEYS)}")
        for need in entry.get("needs") or []:
            if need not in entries:
                say(f"needs {need}, which is not defined")
        if entry_id in needed(entries, entry_id):
            say("needs itself")
        known = {name for need in needed(entries, entry_id) for name in names(entries[need])}
        for name, count in Counter(names(entry)).items():
            if not ID.match(name) or name in HELPERS or name == "item":
                say(f"{name!r} cannot be the name of a slot or a node")
            elif count > 1 or name in known:
                say(f"{name} is defined more than once")
        known |= set(entry.get("slots") or {})
        for node in entry["nodes"]:
            kind = "tool" if "tool" in node else "set"
            if ("tool" in node) == ("set" in node) or set(node) - NODE_KEYS[kind]:
                say(f"{node['id']}: a node is a tool call {sorted(NODE_KEYS['tool'])} or a rule {sorted(NODE_KEYS['set'])}")
            if node.get("actor", "agent") not in WRAPPERS:
                say(f"{node['id']}: the actor is agent or customer, not {node['actor']!r}")
            for label, expr, local in expressions(node):
                try:
                    unknown = reads(expr) - known - local
                except ValueError as error:
                    say(f"{node['id']}.{label}: {error}")
                    continue
                if unknown:
                    say(f"{node['id']}.{label} reads {sorted(unknown)}, defined nowhere before it")
            known.add(node["id"])
    for task_id, activations in (graphs.get("examples") or {}).items():
        for activation in activations:
            entry = entries.get(activation.get("entry"))
            if entry is None:
                out.append(f"example {task_id}: runs {activation.get('entry')}, which is not defined")
            elif set(activation.get("slots") or {}) != set(entry.get("slots") or {}):
                out.append(f"example {task_id}: {activation['entry']} takes the slots {sorted(entry.get('slots') or {})}")
    return out


def load(path) -> dict:
    graphs = json.load(open(path))
    if found := problems(graphs):
        raise ValueError(f"{path}: " + "; ".join(found))
    return graphs


# --- the engine ----------------------------------------------------------------------------------

@dataclass(frozen=True)
class Call:
    """A tool call the engine asks for, named as the environment names it (a wrapper for a discoverable tool)."""

    actor: str  # "agent" or "customer"
    name: str
    arguments: dict


class Stopped(Exception):
    """The engine cannot go on with an entry: something it needs is missing, an expression or a tool failed."""


def drive(run: Generator[Call, str, None], answer) -> Iterator[Call]:
    """Step an entry to its end, answering each call with answer(call); yields the calls whose answer the engine took."""
    call = next(run, None)
    while call is not None:
        output = answer(call)
        try:
            following = run.send(output)
        except StopIteration:
            following = None
        yield call
        call = following


class Conversation:
    """What the engine keeps through one conversation: the values read so far and the tools already opened."""

    def __init__(self, graphs: dict, discoverable: Container[str]):
        self.entries = graphs["entries"]
        self.discoverable = discoverable  # the tools that are unlocked or given and then called through a wrapper
        self.values: dict = {}
        self.ran: list[str] = []
        self.opened: set[tuple[str, str]] = set()

    def run(self, entry_id: str, slots: dict) -> Generator[Call, str, None]:
        """Run an entry: yields each call, takes the tool's output back through send()."""
        if entry_id not in self.entries:
            raise Stopped(f"no entry {entry_id}")
        entry = self.entries[entry_id]
        if missing := [need for need in entry.get("needs") or [] if need not in self.ran]:
            raise Stopped(f"{entry_id} needs {missing} to have run")
        if set(slots) != set(entry.get("slots") or {}):
            raise Stopped(f"{entry_id} takes the slots {sorted(entry.get('slots') or {})}, not {sorted(slots)}")
        self.values.update(slots)
        for node in entry["nodes"]:
            self.values[node["id"]] = yield from self._node(f"{entry_id}.{node['id']}", node)
        self.ran.append(entry_id)

    def _node(self, where: str, node: dict):
        if "when" in node and not self._value(where, node["when"]):
            return None
        if "set" in node:
            return self._value(where, node["set"])
        items = self._value(where, node["foreach"]) if "foreach" in node else [None]
        if not isinstance(items, (list, tuple)):
            raise Stopped(f"{where}: foreach gave {type(items).__name__}, not a list")
        outputs = []
        for item in items:
            local = {"item": item} if "foreach" in node else {}
            args = {name: self._value(where, expr, local) for name, expr in (node.get("args") or {}).items()}
            outputs.append((yield from self._call(where, node, {name: value for name, value in args.items() if value is not None})))
        return outputs if "foreach" in node else outputs[0]

    def _value(self, where: str, expr, local: dict | None = None):
        try:
            return evaluate(expr, {**self.values, **(local or {})})
        except Exception as error:  # an expression is data: whatever it raises stops the entry, not the program
            raise Stopped(f"{where}: {expr!r} raised {type(error).__name__}: {error}") from None

    def _call(self, where: str, node: dict, args: dict):
        tool, actor = node["tool"], node.get("actor", "agent")
        if tool not in self.discoverable:
            return (yield from self._ask(where, Call(actor, tool, args)))
        if (actor, tool) not in self.opened:
            opener, key = OPENERS[actor]
            yield from self._ask(where, Call("agent", opener, {key: tool}))
            self.opened.add((actor, tool))
        wrapper, key = WRAPPERS[actor]
        return (yield from self._ask(where, Call(actor, wrapper, {key: tool, "arguments": json.dumps(args)})))

    def _ask(self, where: str, call: Call):
        output = yield call
        if str(output).startswith(FAILED):
            raise Stopped(f"{where}: {call.name} answered {str(output).splitlines()[0]!r}")
        return output
