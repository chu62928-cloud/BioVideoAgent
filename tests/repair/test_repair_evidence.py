import json
import subprocess

from PIL import Image

from biovideoagent.agents.reviewer import l0_feedback, sample_sheet
from biovideoagent.retrieval.sources import _complete_fact_review


def test_tail_window_uses_real_video_frame(tmp_path):
    video = tmp_path / "v.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=80x60:r=10:d=1",
                    "-threads", "1", str(video)], check=True)
    board = sample_sheet(video, {"duration": 1, "scene_id": "s"}, tmp_path / "sheet.jpg", [.6, 1])
    times = [tile["time_s"] for tile in json.loads(board.with_suffix(".tiles.json").read_text())]
    assert times[-1] == .9
    assert all(round(t * 10) == t * 10 for t in times)
    with Image.open(board) as img:
        img.verify()


def test_particle_and_leader_feedback_matches_observed_geometry():
    issues = [
        {"type": "particle_border_overlap", "objects": ["Dot", "Outer"], "time_s": 1.4,
         "boxes": [[1, -1.5, 1.2, -1.3], [-2, -1.5, 2, 1.5]]},
        {"type": "dangling_leader_line", "objects": ["Label", "Line"], "time_s": 0,
         "target_endpoint": [-2.6, 1.85], "actionable_fix": "Attach the target endpoint."},
    ]
    message = l0_feedback({"checks": {"in_canvas_layout": False}, "metrics": {}, "in_canvas": {"issues": issues}})
    assert "Move the label above" not in message
    assert "resting" in message and "0.02" in message
    assert "[-2.6, 1.85]" in message and "endpoint" in message


def test_review_reasks_only_disputed_or_missing_items():
    claims = [{"id": k, "statement": k, "support": "A shape opens."} for k in ("a","b","c","d")]
    def supported(k):
        return {"id": k, "status": "supported", "quote": "opens"}
    raw = {"decision": "PASS", "passed_ids": [r["id"] for r in claims], "claim_checks": [supported("a")]}
    calls = []
    def ask(stage, prompt, ctx):
        ids = [r["id"] for r in ctx["facts"]["claims"]]
        calls.append(ids)
        if len(ids) > 1:
            return {"decision": "PASS", "passed_ids": ["b","c"], "claim_checks": [supported("b"),
                {"id": "c", "status": "contradicted", "reason": "The qualifier is unbound."}]}
        if ids == ["c"]:
            return {"decision": "REVISE", "passed_ids": [], "claim_checks": [
                {"id": "c", "status": "insufficient", "reason": "Remove the unbound qualifier."}],
                "research_gap": {"missing_mechanisms": [], "evidence_sufficient_for_repair": True,
                                 "suggested_action": "Remove the unbound qualifier."}}
        return {"decision": "pass", "passed_ids": ids, "claim_checks": [{"id": ids[0], "status": "Supported", "verbatim_quote": "opens"}]}
    result = _complete_fact_review(raw, {"claims": claims}, {}, ask, lambda *args: None, 0)
    assert calls == [["b","c","d"], ["c"], ["d"]]
    assert result["passed_ids"] == ["a","b","d"] and result["decision"] == "REVISE"
    assert result["research_gap"]["evidence_sufficient_for_repair"] is True
    assert result["research_gap"]["missing_mechanisms"] == []


def test_visual_review_schema_requests_located_observation(tmp_path):
    from types import SimpleNamespace
    from biovideoagent.agents.reviewer import critic

    plate = tmp_path / "plate.jpg"
    plate.write_bytes(b"fixture")
    plate.with_suffix(".tiles.json").write_text('[{"id":"FULL 1","time_s":0.1,"view":"full"}]')
    scene = {"scene_id": "s", "observable_contract": {"claim_ids": []}}
    def vision(stage, prompt, *args, system_prompt, diagram):
        schema = system_prompt.split("no renamed or prefixed keys:", 1)[1].split("EVIDENCE is reserved", 1)[0]
        assert "visual_finding" in schema and "tile_id" in schema
        return {"verdict": "PASS", "morphology_pass": True, "mechanism_pass": True,
                "no_embedded_text_pass": True}
    assert critic(SimpleNamespace(vision=vision), scene, {"claims": []}, plate, plate)["verdict"] == "PASS"


def test_plain_text_evidence_gap_remains_a_rejection():
    claim = {"id": "a", "statement": "The aperture widens.", "support": "A spot is visible."}
    raw = {"decision": "PASS", "passed_ids": [], "research_gap": []}
    def ask(*args):
        return {"decision":"REVISE", "passed_ids": [], "claim_checks":[
            {"id":"a","status":"insufficient","reason":"No support for widening."}],
            "research_gap":"A different passage is needed."}
    result = _complete_fact_review(raw, {"claims":[claim]}, {}, ask, lambda *args: None, 0)
    assert result["decision"] == "REVISE"
    assert result["research_gap"]["missing_mechanisms"] == [claim["statement"]]


def test_label_only_repair_preserves_candidate_and_enforces_length():
    from biovideoagent.planning.validation import _apply_label_repairs, _label_repair_targets
    scene = {"states":[{"condition_label": "Long label " * 5, "visual_state":"Open."}]}
    proposal = {"scenes":[scene]}
    targets = _label_repair_targets(proposal, [{"scene_id":"scene_01","field":"states[0].condition_label"}])
    assert targets[0]["current"] == "Long label " * 5
    assert _apply_label_repairs(proposal, targets, {"labels":["x"*49]}) == proposal
    heading = _apply_label_repairs(proposal, targets, {"labels":["At rest: " + "detailed state " * 5]})
    assert heading["scenes"][0]["states"][0] == {"condition_label":"At rest","visual_state":"Open."}
    fixed = _apply_label_repairs(proposal, targets, {"labels":["Open"]})
    assert fixed["scenes"][0]["states"] == [{"condition_label":"Open", "visual_state":"Open."}]
    assert proposal["scenes"][0]["states"][0]["condition_label"] == "Long label " * 5
