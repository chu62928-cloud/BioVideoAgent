"""Audit frozen change questions against their own quotes before comparing retrieval runs."""
import argparse
from pathlib import Path

from biology_expert.retrieval.passage_media import cited_media
from biology_expert.models.gateway import PhaseModels
from biology_expert.workflows.artifacts import load, save

PROMPT = """For every input ID examine the quoted source and the proposed visual question.
Return rows:[{id,decision,excerpt,reason,query}]. Use keep if the specific direction or ordered
change is supported and visually observable, revise if a related observable event is supported
but the query adds detail, text_only if the property needs a measurement, or unsupported if
the quote does not support the proposed event. Cite a short verbatim excerpt from that item's
support. Use a short English replacement search query for keep/revise, empty otherwise.
Never infer a precise starting position, direction, or interior event from the final state."""


def run(board, sources, output, ask):
    items = {}
    for shot in board["scenes"]:
        for i, need in enumerate(shot["evidence_checklist"]["items"]):
            if need["role"] == "change":
                items[f'{shot["scene_id"]}/{i}'] = need
    requests = [{"id": key, "kind": n["kind"], "slots": n["slots"], "support": n["source"]["support"]}
                for key, n in items.items()]
    reply = ask("audit_event_sources", PROMPT, {"questions": requests})
    rows = reply["rows"]
    if len(rows) != len(items) or {r["id"] for r in rows} != set(items):
        raise ValueError("Incomplete event audit")
    for row in rows:
        need = items[row["id"]]
        if (row["decision"] not in {"keep", "revise", "text_only", "unsupported"} or
                not row.get("excerpt") or row["excerpt"] not in need["source"]["support"]):
            raise ValueError(f'Invalid decision or quote for {row["id"]}')
        row["claim_id"] = need["claim_id"]
        row["media_candidates"] = cited_media(need, sources)
    save(output / "event_audit.json", rows)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("board", "sources", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    run(load(args.board), load(args.sources), args.output, PhaseModels(args.output, 3).ask)
