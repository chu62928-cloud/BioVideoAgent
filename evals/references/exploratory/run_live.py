"""Retrieve pinned publisher pages and evaluate per-state image selection on fresh outputs."""
import argparse
import json
from pathlib import Path

from biology_expert.science.contract_builder import ScientificEvidenceRetriever
from biology_expert.retrieval.textbook_figures import extract_figures, select_scene_figures

CASES = [
    ("monarch-instars", "https://monarchjointventure.org/monarch-biology/life-cycle",
     [("1st instar", "Monarch caterpillar at first instar", "1st instar"),
      ("3rd instar", "Monarch caterpillar at third instar", "3rd"),
      ("5th instar", "Monarch caterpillar at fifth instar", "5th")]),
    ("ovarian-cycle", "https://openstax.org/books/biology-2e/pages/43-4-hormonal-control-of-human-reproduction",
     [("mature egg follicle", "Micrograph of an egg follicle on the surface of tissue", "43.16"),
      ("hormone levels", "Graph of changing hormone levels during the follicular and luteal phases", "43.15")]),
]


def run(output):
    results = []
    for topic, page, states in CASES:
        root = output / topic
        retriever = ScientificEvidenceRetriever(root / "research")
        response = retriever.get(page)
        figures = extract_figures(response.text, page, topic)
        scene = {"scene_id": topic, "states": [
            {"state_id": str(i), "condition_label": label, "visual_state": description}
            for i, (label, description, _) in enumerate(states, 1)]}
        selected = select_scene_figures(root, scene, {"textbook_figures": figures}, retriever)
        for row, (_, _, expected) in zip(selected["selections"], states):
            row["expected_caption_substring"] = expected
            row["matched_expected"] = expected in row.get("caption", "")
        results.append(selected | {"source_page": page, "candidate_count": len(figures)})
    (output / "result.json").write_text(json.dumps(results, ensure_ascii=False, indent=2))
    print([(r["scene_id"], [(i["state_id"], i["matched_expected"]) for i in r["selections"]]) for r in results])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output)
