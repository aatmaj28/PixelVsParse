"""Verify metadata retrieval live against the combined result rows.

Usage:
    python -m eval.verify_metadata_live --variant c1
    python -m eval.verify_metadata_live --variant c2
"""

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from metadata import docs_for_question  # noqa: E402
from methods.pixelrag.pixelrag_c import retrieve  # noqa: E402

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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=sorted(FILES), required=True)
    args = parser.parse_args()

    questions_data = json.loads((ROOT / "data/questions.json").read_text())
    questions = (
        questions_data["questions"]
        if isinstance(questions_data, dict)
        else questions_data
    )
    expected_rows = load_jsonl(
        ROOT / "results/retrieval/metadata" / FILES[args.variant]
    )

    exact = 0
    hit1 = 0
    hit5 = 0
    mismatches = []
    started = time.time()

    for index, question in enumerate(questions, start=1):
        docs = docs_for_question(question["question"])
        hits = retrieve(
            question["question"], k=5, variant=args.variant, docs=docs
        )
        live = [(hit["doc"], hit["page"]) for hit in hits]
        expected = [
            (hit["doc"], hit["page"])
            for hit in expected_rows[question["id"]]["hits"][:5]
        ]
        gold = {
            (doc, page)
            for doc, page in expected_rows[question["id"]]["gold"]
        }

        if live == expected:
            exact += 1
        else:
            mismatches.append((question["id"], live, expected))

        hit1 += bool(live and live[0] in gold)
        hit5 += any(item in gold for item in live)

        if index % 10 == 0:
            print(f"{index}/60 done")

    elapsed = time.time() - started
    print(f"live metadata: hit@1 {hit1}/60 ({hit1 / 60:.1%})")
    print(f"live metadata: hit@5 {hit5}/60 ({hit5 / 60:.1%})")
    print(f"exact top-5 matches with combined rows: {exact}/60")
    print(f"elapsed seconds: {elapsed:.1f}")
    if mismatches:
        print("mismatches:")
        for qid, live, expected in mismatches:
            print(qid, "live", live, "expected", expected)


if __name__ == "__main__":
    main()
