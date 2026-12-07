"""Search-result formats for the ontology-scoped KB_search: less text per search, documents read on request.

Switched on with the retrieval kwarg ``result_format`` next to ``ontology_dir`` (see
tau2.domains.banking_knowledge.retrieval):

  --retrieval-config openai_embeddings \
  --retrieval-config-kwargs '{"ontology_dir": "data/tau2/domains/banking_knowledge/ontology", "result_format": "top3"}'

  pointer  a document this conversation has already received comes back as one line that says so
  top3     pointer, and only the first three documents of a search come with their text; the others are
           listed by title and ontology line, and the tool KB_open returns the text of the documents it is given
  records  no document text in search results: a document is listed by title and ontology line, followed by
           its procedure records where the ontology has any; KB_open returns the original text
  listed   no document text in search results: every document is listed by title and ontology line; KB_open
           returns the text
  when     listed, and the ontology line is followed by "Open when: ..." with the document's line from
           when.json in the ontology directory (when_lines.py writes it): the situation in which to read it
  when_rule  when, and the agent is told how to read such a result: the policy ends with READING_RULE (decide
           from the lines, read a document that looks needed in full with KB_open before relying on it), and
           KB_search and KB_open are described as a list without text and the tool that reads the text

``"full_text_budget": 150000`` next to ``result_format`` delays the format: search results stay as they are
without a format (every document in full, repeats included) until the conversation has received that many
characters under Content, from searches and from KB_open. From the next search on the format applies, and
what came in full before counts as received. The tools are those of the format from the first turn.

Which documents a search returns, and in which order, is ScopedPipeline's and does not change. tau2 builds
one environment, and so one pipeline, per conversation: what the conversation has received is kept on the
pipeline. KB_search and KB_open only read, so the grader's replay of a conversation skips them.
"""

from __future__ import annotations

import json
from pathlib import Path

from experiments.tau_knowledge.ontology_retrieval import ScopedPipeline, header
from tau2.domains.banking_knowledge.retrieval_toolkits import KnowledgeToolsWithKBSearch
from tau2.environment.toolkit import ToolKitType, ToolType, is_tool

FORMATS = ("pointer", "top3", "records", "listed", "when", "when_rule")
WHEN_FILE = "when.json"  # in the ontology directory: {"lines": {document id: when to open it}}
FULL_TEXT_RANKS = 3  # top3: a search gives the text of the documents at these ranks
RECEIVED = "(shown earlier in this conversation)"
LISTED = "(text not shown: KB_open returns it)"
RECORD = "(procedure record extracted from this document; KB_open returns its text)"
READING_RULE = """## Reading the knowledge base

`KB_search` returns a list of documents, not their text. In place of the text, an entry shows in brackets what the document belongs to and, after "Open when:", the situation in which it is the document to read.

- Decide from an entry's title and these lines whether the document is needed for the situation at hand. Open the documents that look needed and leave the others.
- Read a document that looks needed in full with `KB_open` before you rely on it.
- The lines say when to read a document, never what it says. Do not answer the customer, decide or act from a title or a line alone."""


def policy_section(result_format: str) -> str:
    """What the policy says about reading search results in this format; empty for the formats that add nothing."""
    return READING_RULE if result_format == "when_rule" else ""


def records(onto: dict, doc_id: str) -> str:
    """The procedure records the ontology holds for a document, as text; empty when it holds none."""
    blocks = []
    for procedure_id in onto["documents"][doc_id]["procedures"]:
        procedure = onto["procedures"][procedure_id]
        lines = [f"Procedure: {procedure['name']}"]
        for slot, text in procedure["slots"].items():
            text = text.strip("\n").rstrip()
            lines.append(f"{slot}:\n{text}" if "\n" in text else f"{slot}: {text.strip()}")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


class FormattedPipeline(ScopedPipeline):
    """A ScopedPipeline that shows less text per search and remembers what the conversation has received."""

    def __init__(self, pipeline, ontology_dir: str | Path, result_format: str, full_text_budget: int | None = None):
        if result_format not in FORMATS:
            raise ValueError(f"unknown result_format {result_format!r}: one of {', '.join(FORMATS)}")
        super().__init__(pipeline, ontology_dir)
        self._format = result_format
        self._budget = full_text_budget  # characters the conversation receives before the format applies
        self._chars = 0  # characters given so far under Content, by searches and by KB_open
        self._received: set[str] = set()  # documents whose text or record the conversation has been given
        self._views: dict[str, str] = {}  # what the latest search shows for each document it returned
        self._when: dict[str, str] = {}  # format "when": the line of each document
        if result_format in ("when", "when_rule"):
            path = Path(ontology_dir) / WHEN_FILE
            if not path.exists():
                raise FileNotFoundError(f"no when-to-open lines at {path}: run 'python -m experiments.tau_knowledge.when_lines write' first")
            self._when = json.loads(path.read_text())["lines"]

    def retrieve(self, query: str, top_k: int | None = None, return_timing: bool = False):
        result = super().retrieve(query, top_k, return_timing=True)
        full = self._budget is not None and self._chars < self._budget
        self._views = {doc_id: self._view(doc_id, rank, full) for rank, (doc_id, _) in enumerate(result.results, 1)}
        self._chars += sum(map(len, self._views.values()))
        return result if return_timing else result.results

    def _view(self, doc_id: str, rank: int, full: bool) -> str:
        if full:  # below the full-text budget
            self._received.add(doc_id)
            return super().get_document_content(doc_id)
        head = header(self._onto, doc_id)
        if doc_id in self._received:
            return f"{head} {RECEIVED}"
        if self._format == "records":
            text = records(self._onto, doc_id)
            if not text:
                return f"{head} {LISTED}"
            self._received.add(doc_id)
            return f"{head} {RECORD}\n{text}"
        if self._format == "top3" and rank > FULL_TEXT_RANKS:
            return f"{head} {LISTED}"
        if self._format in ("listed", "when", "when_rule"):
            when = self._when.get(doc_id)
            return f"{head} Open when: {when} {LISTED}" if when else f"{head} {LISTED}"
        self._received.add(doc_id)
        return super().get_document_content(doc_id)

    def get_document_content(self, doc_id: str):
        return self._views[doc_id]

    def open(self, doc_ids: list[str]) -> str:
        """The text of the documents with these IDs, laid out like a search result."""
        if isinstance(doc_ids, str):  # a model may give one ID instead of a list
            doc_ids = [doc_ids]
        blocks = []
        for doc_id in doc_ids:
            if doc_id not in self._onto["documents"]:
                blocks.append(f"{doc_id}\n   No document has this ID. Use an ID from a search result.\n")
                continue
            self._received.add(doc_id)
            text = super().get_document_content(doc_id)
            self._chars += len(text)
            blocks.append(f"{self.get_document_title(doc_id)}\n   ID: {doc_id}\n   Content: {text}\n")
        return "\n".join(blocks) or "No document ID was given."


class KBOpenMixin(metaclass=ToolKitType):
    """MixIn that provides the KB_open tool; expects ``self._kb_pipeline`` to be a FormattedPipeline."""

    @is_tool(ToolType.READ)
    def KB_open(self, doc_ids: list[str]) -> str:
        """Read knowledge base documents in full by their IDs.

        KB_search gives the text of some documents only and lists the others by title and description.
        Read a listed document here before you rely on it.

        Args:
            doc_ids: The IDs of the documents to read, as shown in the search results

        Returns:
            The text of each document
        """
        return self._kb_pipeline.open(doc_ids)


class KnowledgeToolsWithKBOpen(KBOpenMixin, KnowledgeToolsWithKBSearch):
    """Base banking tools + KB_search + KB_open."""


class KnowledgeToolsWithKBList(KnowledgeToolsWithKBOpen):
    """Base banking tools + KB_search + KB_open, both described for search results that carry no document text."""

    @is_tool(ToolType.READ)
    def KB_search(self, query: str) -> str:
        """Search the knowledge base. Returns a list of documents, not their text.

        Each entry gives a document's title, its ID, what the document belongs to and when to open it.
        Read the documents you need with KB_open.

        Args:
            query: The search query to find relevant documents

        Returns:
            The documents found, one entry each
        """
        return super().KB_search(query)

    @is_tool(ToolType.READ)
    def KB_open(self, doc_ids: list[str]) -> str:
        """Read knowledge base documents in full by their IDs.

        KB_search lists documents without their text. When a listed document looks needed for the
        situation at hand, read it here before you rely on it.

        Args:
            doc_ids: The IDs of the documents to read, as shown in the search results

        Returns:
            The text of each document
        """
        return super().KB_open(doc_ids)


def toolkit_class(result_format: str) -> type:
    """KB_open comes with the formats that list documents without their text; pointer hides nothing."""
    if result_format == "pointer":
        return KnowledgeToolsWithKBSearch
    return KnowledgeToolsWithKBList if result_format == "when_rule" else KnowledgeToolsWithKBOpen
