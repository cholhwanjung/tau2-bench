"""Human audit of the extracted procedure records: the sheet a person fills in, and its score.

usage:
  uv run python -m experiments.tau_knowledge.ontology_audit sheet [--reserve] [--out PATH]
  uv run python -m experiments.tau_knowledge.ontology_audit score JUDGMENTS.json

The sample, the six checks and the pass bar come from competency_questions.json.
`sheet` writes one HTML page with, per sampled document, the original text, every
record extracted from it and the six judgments; the page exports the judgments
as JSON. `score` reads that file: accuracy = pass / (pass + fail), overall and
per check, against the threshold. Exit status 1 if the audit is incomplete or
below the threshold. No task file is read and no language model judges.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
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


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    sh = sub.add_parser("sheet")
    sh.add_argument("--reserve", action="store_true", help="the reserve documents, audited only after a miss")
    sh.add_argument("--out", type=Path, default=DEFAULT_OUT)
    sc = sub.add_parser("score")
    sc.add_argument("judgments", type=Path)
    args = ap.parse_args()
    if args.command == "sheet":
        write_sheet(args.reserve, args.out)
        return
    result = score(json.loads(args.judgments.read_text()))
    print(json.dumps(result, indent=1, ensure_ascii=False))
    complete = not result["problems"] and result["accuracy"] is not None
    sys.exit(0 if complete and result["accuracy"] >= result["threshold"] else 1)


if __name__ == "__main__":
    main()
