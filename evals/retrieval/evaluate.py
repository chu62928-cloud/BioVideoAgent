"""Compare five passage rankings on the same fixed documents and relevance labels."""
from pathlib import Path
import argparse
import json
import re
import sys

SRC = Path(__file__).resolve().parents[2] / "src"
sys.path.insert(0, str(SRC))
from biology_expert.retrieval.passage_search import rank

CASES = [
    ("What moves down when air is drawn into the chest?", "inhale"),
    ("When does the thoracic cavity become smaller as air leaves?", "exhale"),
    ("Where do the finest branches of the airway end?", "airways"),
    ("Why does the inside of a nerve cell become more positive?", "sodium"),
    ("Which ions leave during the descending part of a nerve impulse?", "potassium"),
    ("Why does a vacuole lose fluid in a concentrated external solution?", "turgor"),
    ("Which structure pulls away from a rigid wall after prolonged water loss?", "separation"),
    ("What happens to water during recovery of turgor?", "recovery"),
    ("Does the diaphragm relax or contract on breathing out?", "exhale"),
    ("Which channels open later to reverse depolarization?", "potassium"),
    ("When alveoli inflate, which way does the diaphragm move?", "inhale"),
    ("Which structure detaches in persistent plasmolysis?", "separation"),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lexical-only", action="store_true", help="Compare overlap and BM25 entirely offline")
    args = parser.parse_args()
    rows = json.loads((SRC / "biology_expert/data/teaching_sources.json").read_text(encoding="utf-8"))
    docs = [row["text"] for row in rows]
    report = {}
    modes = ["overlap", "bm25"]
    if not args.lexical_only:
        modes.extend(["dense", "fusion", "rerank"])
    for mode in modes:
        ranks = []
        for query, answer in CASES:
            if mode == "overlap":
                words = lambda s: set(re.findall("[a-z]{4,}", s.lower()))
                order = sorted(range(len(docs)), key=lambda i: -len(words(query) & words(docs[i])))
            else:
                order = rank(query, docs, len(docs), mode=mode)
            ranks.append([rows[i]["id"] for i in order].index(answer) + 1)
        report[mode] = {"top1": ranks.count(1), "top3": sum(r <= 3 for r in ranks),
                        "mrr": round(sum(1 / r for r in ranks) / len(ranks), 3), "ranks": ranks}
    print(json.dumps({"questions": len(CASES), "passages": len(rows), "result": report}, indent=2))


if __name__ == "__main__":
    main()
