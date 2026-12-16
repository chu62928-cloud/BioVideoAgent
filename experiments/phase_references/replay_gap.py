"""Replay a frozen task in a fresh directory, retaining original image hash bindings."""
import argparse
import json
import shutil
from pathlib import Path

from biology_expert.retrieval.textbook_figures import select_scene_figures, source_figures
from biology_expert.workflows.artifacts import save


def run(task, previous, output):
    output.mkdir(parents=True, exist_ok=False)
    for file in ("evidence.json", "research_rounds.json"):
        shutil.copyfile(task / file, output / file)
    history = json.loads((output / "research_rounds.json").read_text())
    accepted = {f["evidence_id"] for r in history for f in r["filters"] if f.get("accepted")}
    sources = json.loads((output / "evidence.json").read_text())
    pool = [f for s in sources if s["evidence_id"] in accepted for f in source_figures(s)]
    before = json.loads((previous / "result.json").read_text())
    rows = before["result"]["selections"]
    known = [r for r in rows if r["status"] == "selected"]
    for row in known:
        dest = output / row["path"]
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(previous / row["path"], dest)
    scene = {"scene_id": before["result"]["scene_id"], "states": [
        {"state_id": r["state_id"], "condition_label": r["state_id"], "visual_state": r["state"]} for r in rows]}
    report = {"textbook_figures": pool, "downloaded_figures": known}
    after = select_scene_figures(output, scene, report)
    assert after == select_scene_figures(output, scene, report)
    old = {r["state_id"]: r["sha256"] for r in known}
    assert all(r.get("sha256") == old[r["state_id"]] for r in after["selections"] if r["state_id"] in old)
    save(output / "comparison.json", {"before": [{"state_id": r["state_id"], "status": r["status"]} for r in rows],
         "preserved": old, "after": after})
    print([(r["state_id"], r["status"], r.get("source_url")) for r in after["selections"]], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("task", "previous", "output"):
        parser.add_argument(key, type=Path)
    run(**vars(parser.parse_args()))
