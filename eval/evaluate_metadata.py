"""Score retrieval with company metadata inferred from each question.

This combines the two result files written by eval.score_retrieval:
- questions whose company is found in the question use the company-filter row
- questions naming no company use the open-corpus row

That is exact for this method because docs_for_question returns the same
company PDFs as the company-filter setting, or None for open search. The
script fails loudly if that ever stops being true, instead of quietly
copying a row that was built from the question's gold doc.

Usage:
    python -m eval.evaluate_metadata --variant c1
    python -m eval.evaluate_metadata --variant c2
"""

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from metadata import company_from_question, docs_for_question  # noqa: E402
from methods.common import DOCS, company_of  # noqa: E402

FILES = {
    "c1": "C1_pixelrag.jsonl",
    "c2": "C2_pixelrag_lora.jsonl",
}


def load_jsonl(path):
    return {
        row["id"]: row
        for row in (
            json.loads(line)
            for line in Path(path).read_text().splitlines()
            if line.strip()
        )
    }


def is_hit(row, k):
    gold = {(doc, page) for doc, page in row["gold"]}
    return any((hit["doc"], hit["page"]) in gold for hit in row["hits"][:k])


def is_doc_hit(row, k=5):
    gold_docs = {doc for doc, _page in row["gold"]}
    return any(hit["doc"] in gold_docs for hit in row["hits"][:k])


def score(rows):
    n = len(rows)
    return {
        "n": n,
        "hit1": sum(is_hit(row, 1) for row in rows),
        "hit5": sum(is_hit(row, 5) for row in rows),
        "doc_hit5": sum(is_doc_hit(row, 5) for row in rows),
    }


def show(name, rows):
    result = score(rows)
    n = result["n"]
    print(
        f"{name}: hit@1 {result['hit1']}/{n} ({result['hit1'] / n:.1%}), "
        f"hit@5 {result['hit5']}/{n} ({result['hit5'] / n:.1%}), "
        f"doc hit@5 {result['doc_hit5']}/{n} ({result['doc_hit5'] / n:.1%})"
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=sorted(FILES), required=True)
    args = parser.parse_args()
    label = args.variant.upper()
    filename = FILES[args.variant]

    questions_data = json.loads((ROOT / "data/questions.json").read_text())
    questions = (
        questions_data["questions"]
        if isinstance(questions_data, dict)
        else questions_data
    )
    open_rows = load_jsonl(ROOT / "results/retrieval" / filename)
    company_rows = load_jsonl(
        ROOT / "results/retrieval/company_filter" / filename
    )

    assert len(questions) == 60, len(questions)
    assert len(open_rows) == 60, len(open_rows)
    assert len(company_rows) == 60, len(company_rows)

    extraction = Counter()
    metadata_rows = []
    by_type = defaultdict(list)
    fallback = []

    for question in questions:
        qid = question["id"]
        expected = company_of(question["doc"])
        found = company_from_question(question["question"])
        docs = docs_for_question(question["question"])

        assert found in (None, expected), (
            f"{qid}: extracted {found}, expected {expected}; "
            "refusing to score a wrong-company filter"
        )
        if found is None:
            extraction["none"] += 1
        else:
            extraction["correct"] += 1

        if docs is None:
            chosen = dict(open_rows[qid])
            chosen["searched_docs"] = DOCS
            fallback.append(
                (
                    qid,
                    question["type"],
                    is_hit(open_rows[qid], 5),
                    is_hit(company_rows[qid], 5),
                )
            )
        else:
            searched = company_rows[qid].get("searched_docs", [])
            assert set(docs) == set(searched), (
                f"{qid}: metadata docs {docs} != company-filter docs "
                f"{searched}; refusing to copy the company-filter row"
            )
            chosen = dict(company_rows[qid])

        chosen["setting"] = "metadata"
        chosen["expected_company"] = expected
        chosen["metadata_company"] = found
        metadata_rows.append(chosen)
        by_type[question["type"]].append(chosen)

    print(
        "company extraction:",
        f"correct {extraction['correct']}/60,",
        f"wrong {extraction['wrong']}/60,",
        f"none {extraction['none']}/60",
    )
    show(f"{label} open", list(open_rows.values()))
    show(f"{label} company filter", list(company_rows.values()))
    show(f"{label} metadata", metadata_rows)

    for question_type in ("text", "table", "chart"):
        show(f"{label} metadata {question_type}", by_type[question_type])

    wrong_top = sum(
        company_of(row["hits"][0]["doc"]) != row["expected_company"]
        for row in metadata_rows
    )
    print(f"{label} metadata top page from another company: {wrong_top} of 60")
    print("fallback questions (id, type, open hit@5, company hit@5):", fallback)

    out = ROOT / "results/retrieval/metadata" / filename
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        "".join(json.dumps(row) + "\n" for row in metadata_rows)
    )
    print(f"wrote {len(metadata_rows)} results to {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
