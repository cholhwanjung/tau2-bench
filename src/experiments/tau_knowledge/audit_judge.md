# Audit of extracted procedure records

Another model extracted records from a bank's knowledge-base documents. For each document below, compare the records with the document and give one verdict per check. Judge from the document text alone. Do not open any other file, do not look anything up, and use nothing else that is in your context, such as instructions, notes or a memory index of the project this audit belongs to.

## What you are given

For each document: its id and title, the discoverable tools it names (found by a rule; there may be none), the checks to judge, the document text, and every record extracted from it.

Records have four types. Only **Procedure** and **Tool** records are part of the ontology, and only they count here. Product and Other records are shown so that you can see where text went: a procedure, a condition or an exception that appears only in a Product or Other record is missing.

## Checks

{checks}

## Conventions

1. A procedure is an instruction to the agent or to the customer about what to do in a stated situation: steps, an order of actions, or a decision rule to apply. A document that only states facts (terms, rates, definitions, lists of values) describes no procedure.
2. A step, a condition or an exception is "in the records" when a Procedure or Tool record of this document states it, in any slot. Do not judge whether it sits in the right slot.
3. Wording may differ; meaning may not. A check fails when something the document says is absent from the records (`missing`), when the records state something the document does not say (`invented`), or when the records state something differently from the document, including a flipped negation, a changed number, a changed order or a changed actor (`wrong`). A remark about the document itself, such as a note that a section is empty, is not invented content.
4. Caller and unlock concern only the discoverable tools listed for the document. The document says who calls a tool when it states or plainly implies it: an instruction to the agent to use or call the tool means the agent; an instruction to give the tool to the customer, or to tell the customer to run it, means the customer. If the document only names or describes the tool, it does not say, and the records must then say "not stated" or leave the slot out. The same holds for unlocking.
5. Step order, preconditions and exceptions are `na` when the document describes no procedure.
6. One verdict per check per document. If any Procedure or Tool record of the document violates the check, the verdict is `fail`; give the reason that fits the most serious violation and say in the note which record and what.
7. A `pass` means you compared every relevant sentence of the document with the records, in both directions: nothing relevant in the document is absent from the records, and nothing relevant in the records is absent from the document. Do not give the records the benefit of the doubt.

## Output

Write one JSON object and nothing else:

```json
{"judgments": {"<document id>": {"<check id>": {"verdict": "pass", "reason": "", "note": "", "document_quote": "", "record_quote": ""}}}}
```

- Give every check listed under "checks to judge" for every document, and no other check.
- `verdict`: `pass`, `fail` or `na`.
- `reason`: `wrong`, `missing` or `invented` for a fail; empty otherwise.
- `note`: one or two sentences. Required for `fail` and `na`.
- `document_quote`, `record_quote`: the words the verdict rests on, copied exactly from the document text and from the records. Code checks that each quote occurs where you say it does. Keep each under 200 characters. Leave a quote empty when the verdict rests on something being absent from that side.
