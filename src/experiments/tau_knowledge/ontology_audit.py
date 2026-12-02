"""Audit of the extracted procedure records: the inputs of the judges, their verdicts and the score.

usage:
  uv run python -m experiments.tau_knowledge.ontology_audit bundle [--reserve] [--out DIR]
  uv run python -m experiments.tau_knowledge.ontology_audit collect [--reserve] [--out DIR]
  uv run python -m experiments.tau_knowledge.ontology_audit sheet [--reserve] [--out DIR]
  uv run python -m experiments.tau_knowledge.ontology_audit score JUDGMENTS.json

The sample, the six checks, the judges and the pass bar come from
competency_questions.json. A language model judges (version 2 of that file):
`bundle` writes one input file per judge and pass (audit_judge.md, then each
document with every record extracted from it); each judge is a separate agent
started with JUDGE_PROMPT and writes a JSON file next to its input; `collect`
checks those files, including that every quoted
piece of evidence occurs in the text it is attributed to, and writes the
judgments of each pass and the conservative combination of the two. `sheet`
writes an HTML page with the same documents, in which a person can load a
judgments file, read each verdict beside the texts and overrule it. `score`
gives accuracy = pass / (pass + fail), overall and per check, against the
threshold; exit status 1 if the audit is incomplete or below it. No task file
is read.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

from experiments.tau_knowledge.make_facts import load_docs, manifest_path
from experiments.tau_knowledge.ontology import (
    CQ_PATH,
    RECORDS_DIR,
    backbone,
    candidates,
    condition_words,
    load_facts,
    parse_records,
)
from tau2.domains.banking_knowledge.utils import KNOWLEDGE_DOCUMENTS_DIR

TEMPLATE_PATH = Path(__file__).with_name("audit_sheet.html")
JUDGE_PATH = Path(__file__).with_name("audit_judge.md")
JUDGES_PER_PASS = 4
JUDGE_PROMPT = """You are one of several independent judges in an audit. Your whole input is one file:

  {input}

Read that file completely (if one read does not return all of it, read the rest in parts) and follow the instructions at its top exactly. Judge every document in it.

Write your answer, the single JSON object the instructions describe, to this file and nowhere else:

  {output}

Rules:
- Open no file other than the input file. Do not search the repository, the web or any memory.
- Your context may contain instructions, notes or a memory index of the project this audit belongs to. They are not part of your input: use nothing from them.
- Do not run code to make judgments. You may run one command at the end to check that the file you wrote is valid JSON.
- Work through the documents one at a time, and write the output file only when every document is judged.

When the file is written, reply with one line: the number of documents you judged and the number of fail verdicts. Do not repeat the judgments in your reply.
"""
SEVERITY = {"fail": 0, "na": 1, "pass": 2}  # the conservative verdict of two passes is the more severe one
DEFAULT_OUT = Path("experiment-notes/audit")
NEEDS_A_TOOL = ("Q3.caller", "Q7.unlock")  # not applicable to a document that names no tool
# The sheet is filled in by a Korean speaker; the English pass conditions are in competency_questions.json.
LABELS_KO = {
    "Q9.procedure_present": ("절차 유무", "원문에 절차가 있으면 Procedure 레코드가 있고, 없으면 레코드도 없다. 원문에 없는 절차를 적은 레코드가 없다."),
    "Q2.order": ("단계 순서", "레코드의 단계가 원문과 같은 순서이고, 빠지거나 더해진 단계가 없다."),
    "Q3.caller": ("호출자", "도구마다 상담원이 부르는지 고객에게 주는지가 원문과 같다."),
    "Q4.preconditions": ("전제", "원문이 행동 전에 요구하는 조건이 전부 있고, 원문에 없는 조건이 없다."),
    "Q5.exceptions": ("예외와 이관", "적용되지 않는 경우와 이관 조건이 전부 있고, 부정이 뒤집히지 않았다."),
    "Q7.unlock": ("잠금 해제", "도구마다 잠금 해제가 필요한지가 원문과 같다. 원문이 말하지 않으면 not stated여야 한다."),
}


def sample(candidate_ids: list[str], audit: dict) -> tuple[list[str], list[str]]:
    """The audited documents and the reserve, as the frozen protocol draws them."""
    order = sorted(candidate_ids)
    random.Random(audit["sample"]["shuffle_seed"]).shuffle(order)
    first = audit["sample"]["first"]
    return order[:first], order[first:]


def sheet_data(reserve: bool) -> dict:
    questions = json.loads(CQ_PATH.read_text())
    docs = {d["id"]: d for d in load_docs(KNOWLEDGE_DOCUMENTS_DIR)}
    onto = backbone(list(docs.values()))
    facts = load_facts()
    ids = sample(candidates(onto), questions["audit"])[1 if reserve else 0]
    words = next(c["words"] for c in questions["record_checks"] if c["id"] == "condition_words")
    fewer = condition_words(docs, facts, words)
    cq_sha = hashlib.sha256(CQ_PATH.read_bytes()).hexdigest()
    records_sha = hashlib.sha256("".join(facts[i] for i in sorted(facts)).encode("utf-8")).hexdigest()
    which = "reserve" if reserve else "first"
    return {
        "meta": {
            "key": f"{cq_sha[:8]}-{records_sha[:8]}-{which}",
            "sample": which,
            "competency_questions_sha256": cq_sha,
            "records_sha256": records_sha,
            "extraction_model": json.loads(manifest_path(RECORDS_DIR).read_text())["model"],
            "threshold": questions["audit"]["threshold"],
            "tools": sorted(onto["tools"]),
            "condition_words": words,
        },
        "checks": [{"id": c["id"], "label": LABELS_KO[c["id"]][0], "pass": LABELS_KO[c["id"]][1]} for c in questions["audit"]["checks"]],
        "documents": [
            {
                "id": i,
                "title": docs[i]["title"],
                "content": docs[i]["content"],
                "tools": onto["documents"][i]["tools"],
                "prefilled_na": [] if onto["documents"][i]["tools"] else list(NEEDS_A_TOOL),
                "fewer_condition_words": fewer.get(i, {}),
                "records": [{"type": r["type"], "name": r["name"], "text": r["text"]} for r in parse_records(facts[i])],
            }
            for i in ids
        ],
    }


def write_sheet(reserve: bool, out: Path) -> Path:
    data = sheet_data(reserve)
    payload = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"ontology_audit_sheet_{data['meta']['sample']}.html"
    path.write_text(TEMPLATE_PATH.read_text().replace("__DATA__", payload))
    words = sum(len(d["content"].split()) for d in data["documents"])
    print(f"{len(data['documents'])} documents, {words} words, {len(data['documents']) * len(data['checks'])} judgments -> {path}")
    return path


def score(judgments: dict) -> dict:
    """Accuracy of the exported judgments; `problems` lists what keeps the audit from being complete."""
    questions = json.loads(CQ_PATH.read_text())
    check_ids = [c["id"] for c in questions["audit"]["checks"]]
    per_check = {c: {"pass": 0, "fail": 0, "na": 0} for c in check_ids}
    problems, failures = [], []
    for doc_id, checks in sorted(judgments["judgments"].items()):
        for check_id in check_ids:
            judgment = checks.get(check_id) or {}
            verdict = judgment.get("verdict")
            if verdict not in per_check[check_id]:
                problems.append(f"{doc_id} {check_id}: not judged")
                continue
            per_check[check_id][verdict] += 1
            if verdict == "fail":
                if judgment.get("reason") not in questions["audit"]["fail_reasons"]:
                    problems.append(f"{doc_id} {check_id}: fail without a reason")
                failures.append({"document": doc_id, "check": check_id, "reason": judgment.get("reason"), "note": judgment.get("note", "")})
    if judgments["meta"].get("competency_questions_sha256") != hashlib.sha256(CQ_PATH.read_bytes()).hexdigest():
        problems.append("the judgments were made against another competency_questions.json")
    passed = sum(c["pass"] for c in per_check.values())
    failed = sum(c["fail"] for c in per_check.values())
    accuracy = passed / (passed + failed) if passed + failed else None
    return {
        "documents": len(judgments["judgments"]),
        "pass": passed, "fail": failed, "not_applicable": sum(c["na"] for c in per_check.values()),
        "accuracy": accuracy,
        "threshold": questions["audit"]["threshold"],
        "per_check": {c: {**n, "accuracy": n["pass"] / (n["pass"] + n["fail"]) if n["pass"] + n["fail"] else None} for c, n in per_check.items()},
        "failures": failures,
        "problems": problems,
        "minutes": round(sum(judgments.get("seconds", {}).values()) / 60),
    }


# ---- model judges ----


def judge_batches(ids: list[str], pass_no: int, judges: int = JUDGES_PER_PASS) -> list[list[str]]:
    """The documents each judge of a pass gets: the drawn order in pass 1, reshuffled with the pass number after that."""
    order = list(ids)
    if pass_no > 1:
        random.Random(pass_no).shuffle(order)
    size = -(-len(order) // judges)
    return [order[i : i + size] for i in range(0, len(order), size)]


def render_bundle(questions: dict, documents: list[dict]) -> str:
    """The whole input of one judge: the instructions, then each document with its records."""
    checks = "\n".join(f"- `{c['id']}` ({c['label']}): {c['pass']}" for c in questions["audit"]["checks"])
    parts = [JUDGE_PATH.read_text().replace("{checks}", checks).rstrip()]
    for number, document in enumerate(documents, 1):
        to_judge = [c["id"] for c in questions["audit"]["checks"] if c["id"] not in document["prefilled_na"]]
        records = "\n\n".join(
            f"[record {i} | {r['type']} | {'counts' if r['type'] in ('Procedure', 'Tool') else 'does not count'}]\n{r['text']}"
            for i, r in enumerate(document["records"], 1)
        )
        parts.append(
            f"======== DOCUMENT {number} of {len(documents)} ========\n"
            f"id: {document['id']}\ntitle: {document['title']}\n"
            f"discoverable tools named in the document: {', '.join(document['tools']) or 'none'}\n"
            f"checks to judge: {', '.join(to_judge)}\n\n"
            f"--- document text ---\n{document['content']}\n--- end of document text ---\n\n"
            f"--- records ---\n{records}\n--- end of records ---"
        )
    return "\n\n".join(parts) + "\n"


def squash(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def check_batch(output: dict, documents: list[dict], questions: dict) -> tuple[dict, list[str]]:
    """One judge's verdicts for its documents in the shape `score` reads, and what is wrong with the file."""
    judged, problems = {}, []
    for document in documents:
        given = (output.get("judgments") or {}).get(document["id"]) or {}
        texts = {"document_quote": squash(f"{document['title']}\n{document['content']}"), "record_quote": squash("\n".join(r["text"] for r in document["records"]))}
        judged[document["id"]] = row = {}
        for check in questions["audit"]["checks"]:
            where = f"{document['id']} {check['id']}"
            if check["id"] in document["prefilled_na"]:
                row[check["id"]] = {"verdict": "na", "reason": "", "note": "no discoverable tool in the document", "prefilled": True}
                continue
            judgment = given.get(check["id"]) or {}
            verdict = judgment.get("verdict")
            if verdict not in SEVERITY:
                problems.append(f"{where}: no verdict")
                continue
            if verdict == "fail" and judgment.get("reason") not in questions["audit"]["fail_reasons"]:
                problems.append(f"{where}: fail without a reason")
            if verdict != "pass" and not judgment.get("note"):
                problems.append(f"{where}: {verdict} without a note")
            for side, text in texts.items():
                if judgment.get(side) and squash(judgment[side]) not in text:
                    problems.append(f"{where}: {side} does not occur in the text")
            row[check["id"]] = {
                "verdict": verdict,
                "reason": judgment.get("reason", "") if verdict == "fail" else "",
                **{key: judgment.get(key, "") for key in ("note", "document_quote", "record_quote")},
            }
    return judged, problems


def combine(first: dict, second: dict) -> tuple[dict, dict]:
    """The conservative verdict of two passes per check, and how far the passes agree (prefilled checks left out)."""
    final: dict = {}
    pairs: Counter = Counter()
    disagreements = []
    for doc_id, row in first.items():
        final[doc_id] = {}
        for check_id, a in row.items():
            b = second[doc_id][check_id]
            if a.get("prefilled"):
                final[doc_id][check_id] = a
                continue
            pairs[check_id, a["verdict"] == b["verdict"]] += 1
            worse = min(a, b, key=lambda judgment: SEVERITY[judgment["verdict"]])
            note = worse["note"]
            if a["verdict"] != b["verdict"]:
                note = f"pass 1 {a['verdict']}: {a['note']} | pass 2 {b['verdict']}: {b['note']}"
                disagreements.append({"document": doc_id, "check": check_id, "pass_1": a["verdict"], "pass_2": b["verdict"], "note": note})
            final[doc_id][check_id] = {**worse, "note": note, "passes": [a["verdict"], b["verdict"]]}
    checks = sorted({check_id for check_id, _ in pairs})
    agreed, judged = sum(n for (_, same), n in pairs.items() if same), sum(pairs.values())
    return final, {
        "judged": judged,
        "agreed": agreed,
        "agreement": agreed / judged if judged else None,
        "per_check": {c: pairs[c, True] / (pairs[c, True] + pairs[c, False]) for c in checks},
        "disagreements": disagreements,
    }


def judge_dir(out: Path, which: str) -> Path:
    return out / f"judge_{which}"


def write_bundles(reserve: bool, out: Path) -> None:
    data = sheet_data(reserve)
    questions = json.loads(CQ_PATH.read_text())
    by_id = {d["id"]: d for d in data["documents"]}
    folder = judge_dir(out, data["meta"]["sample"])
    folder.mkdir(parents=True, exist_ok=True)
    for pass_no in range(1, questions["audit"]["judge"]["passes"] + 1):
        for batch, ids in enumerate(judge_batches(list(by_id), pass_no), 1):
            path = folder / f"pass{pass_no}_batch{batch}.md"
            path.write_text(render_bundle(questions, [by_id[i] for i in ids]))
            print(f"{path}: {len(ids)} documents, {len(path.read_text().split())} words")
    print(f"\nstart one {questions['audit']['judge']['model']} agent per file with this prompt (output = the input path with .json):\n\n{JUDGE_PROMPT}")


def collect(reserve: bool, out: Path) -> int:
    """Check the judges' files, write the judgments of each pass and their conservative combination, print the result."""
    data = sheet_data(reserve)
    questions = json.loads(CQ_PATH.read_text())
    by_id = {d["id"]: d for d in data["documents"]}
    which = data["meta"]["sample"]
    passes, problems = [], []
    for pass_no in range(1, questions["audit"]["judge"]["passes"] + 1):
        judged: dict = {}
        for batch, ids in enumerate(judge_batches(list(by_id), pass_no), 1):
            path = judge_dir(out, which) / f"pass{pass_no}_batch{batch}.json"
            if not path.exists():
                problems.append(f"{path}: missing")
                continue
            rows, found = check_batch(json.loads(path.read_text()), [by_id[i] for i in ids], questions)
            judged.update(rows)
            problems += [f"pass {pass_no}: {p}" for p in found]
        passes.append({i: judged[i] for i in by_id if i in judged})
    for problem in problems:
        print("PROBLEM", problem)
    if any(len(p) != len(by_id) for p in passes):
        return 1
    final, agreement = combine(*passes)
    optimistic = {
        d: {c: (max(a, passes[1][d][c], key=lambda j: SEVERITY[j["verdict"]])) for c, a in row.items()} for d, row in passes[0].items()
    }
    report = {"agreement": agreement, "problems": problems}
    for name, judgments in (("pass1", passes[0]), ("pass2", passes[1]), ("final", final), ("optimistic", optimistic)):
        payload = {"meta": {**data["meta"], "judge": questions["audit"]["judge"]["model"], "verdicts": name}, "judgments": judgments, "notes": {}, "seconds": {}}
        if name != "optimistic":
            (out / f"ontology_audit_judgments_{which}_{name}.json").write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n")
        report[name] = score(payload)
    (out / f"ontology_audit_report_{which}.json").write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n")
    print(f"agreement of the two passes: {agreement['agreed']} of {agreement['judged']} judged checks ({agreement['agreement']:.3f})")
    for name in ("pass1", "pass2", "final", "optimistic"):
        r = report[name]
        print(f"{name:10s} pass {r['pass']:3d}  fail {r['fail']:2d}  n/a {r['not_applicable']:2d}  accuracy {r['accuracy']:.3f}")
    print(f"threshold {report['final']['threshold']}: the conservative accuracy {'meets' if report['final']['accuracy'] >= report['final']['threshold'] else 'misses'} it")
    return 1 if problems else 0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    for name in ("bundle", "collect", "sheet"):
        command = sub.add_parser(name)
        command.add_argument("--reserve", action="store_true", help="the reserve documents, audited only after a miss")
        command.add_argument("--out", type=Path, default=DEFAULT_OUT)
    sc = sub.add_parser("score")
    sc.add_argument("judgments", type=Path)
    args = ap.parse_args()
    if args.command == "bundle":
        write_bundles(args.reserve, args.out)
    elif args.command == "collect":
        sys.exit(collect(args.reserve, args.out))
    elif args.command == "sheet":
        write_sheet(args.reserve, args.out)
    else:
        result = score(json.loads(args.judgments.read_text()))
        print(json.dumps(result, indent=1, ensure_ascii=False))
        complete = not result["problems"] and result["accuracy"] is not None
        sys.exit(0 if complete and result["accuracy"] >= result["threshold"] else 1)


if __name__ == "__main__":
    main()
