"""Check gap retrieval against live observations using pre-specified names and stages."""
import argparse
from pathlib import Path

from biology_expert.state import digest
from biology_expert.retrieval.textbook_figures import select_scene_figures
from biology_expert.workflows.artifacts import save


CASES = [
    ("American bullfrog", "Lithobates catesbeianus", "Adult"),
    ("seven-spotted lady beetle", "Coccinella septempunctata", "Larva"),
    ("painted lady", "Vanessa cardui", "Pupa"),
    ("mallard", "Anas platyrhynchos", "Adult"),
]


def run(output):
    output.mkdir(parents=True, exist_ok=False)
    for name, species, stage in CASES:
        root = output / species.replace(" ", "_")
        source = {"evidence_id": "fixture", "url": "https://example.org/fixture",
                  "passages": [{"text": f"{name} ({species})"}]}
        save(root / "evidence.json", [source])
        save(root / "research_rounds.json", [{"filters": [{"accepted": True, "evidence_id": "fixture"}]}])
        scene = {"scene_id": "life", "title": name, "states": [
            {"state_id": "one", "condition_label": stage, "visual_state": f"{name} {stage}"}]}
        result = select_scene_figures(root, scene, {})
        save(root / "result.json", result)
        row = result["selections"][0]
        assert row["status"] == "selected" and species in row["caption"] and stage in row["caption"], row
        assert row.get("license") in {"cc0", "cc-by", "cc-by-sa"} and digest(root / row["path"]) == row["sha256"]
        assert result == select_scene_figures(root, scene, {})
        print(name, stage, row["source_url"], row["license"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output)
