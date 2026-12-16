import pytest

from biology_expert.retrieval.event_references import attach_events, bind_event, verified_events
from biology_expert.planning.style import scene_context
from biology_expert.state import digest
from biology_expert.retrieval.textbook_figures import scoped_references
from biology_expert.workflows.artifacts import save


def test_frozen_event_integrity_and_shot_scope(tmp_path):
    root, audit = tmp_path / "task", tmp_path / "audit"
    facts = {"verified": True, "claims": [{"id": "C1"}, {"id": "C2"}]}
    save(root / "fact_sheet.json", facts)
    video = tmp_path / "video"
    video.write_bytes(b"source")
    (audit / "fine").mkdir(parents=True)
    evidence = []
    for i in range(1, 4):
        f = audit / "fine" / f"frame-{i}.jpg"
        f.write_bytes(bytes([i]))
        evidence.append({"seek_seconds": i, "frame": i, "sha256": digest(f)})
    result = {"event": "opening", "source": "test", "video_sha256": digest(video), "status": "located",
              "evidence": evidence, "passes": [{"stage": stage, "identity": {"confirmed": True},
                                                "match": evidence} for stage in ("coarse", "fine")]}
    save(audit / "result.json", result)
    folder = bind_event(root, audit, "C1", video)
    assert bind_event(root, audit, "C1", video) == folder
    refs = verified_events(root, facts)
    assert verified_events(root, {"claims": [{"id": "C1", "text": "changed"}]}) == []
    other = {"observable_contract": {"claim_ids": ["C2"]}}
    assert attach_events(other, refs) == other
    shot = attach_events({"observable_contract": {"claim_ids": ["C1"]}}, refs)
    assert scene_context(shot, facts)["scene"]["verified_events"] == refs
    paths = scoped_references(shot, {}, root)
    assert [r["image"] for r in paths.assignments if "image" in r] == [2, 3, 4]
    assert list(paths) == [folder / f"{i}.jpg" for i in range(3)]
    (folder / "1.jpg").write_bytes(b"changed")
    with pytest.raises(ValueError, match="frame changed"):
        bind_event(root, audit, "C1", video)
    with pytest.raises(ValueError, match="frame changed"):
        verified_events(root, facts)
