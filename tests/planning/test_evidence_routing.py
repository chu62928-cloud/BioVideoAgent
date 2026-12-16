import json
import os
from pathlib import Path

import pytest

from biology_expert.rendering.diagram_ir import diagram_presentation
from biology_expert.rendering.diagram_renderer import preflight_diagram_contract
from biology_expert.agents.reviewer import evidence_conflict
from biology_expert.retrieval.sources import _complete_fact_review


def test_incomplete_review_checks_only_missing_claim():
    claims = [{"id": k, "statement": k, "support": "The opening widens under load."} for k in ("a", "b")]
    def ask(stage, prompt, ctx):
        assert ctx["review_scope"] == "omitted_claims"
        assert ctx["facts"]["claims"] == claims[1:]
        return {"decision": "PASS", "claim_checks": [{"id": "b", "status": "supported",
                                                      "quote": "widens under load"}]}
    result = _complete_fact_review({"decision": "PASS", "passed_ids": ["a"]}, {"claims": claims}, {}, ask,
                                   lambda *args: None, 0)
    assert result["decision"] == "PASS" and result["passed_ids"] == ["a", "b"]


@pytest.mark.parametrize("status,quote,expected", [("supported", "invented", "BLOCKED"),
                         ("contradicted", "", "REVISE"), ("insufficient", "", "REVISE")])
def test_incomplete_review_retains_precise_gap(status, quote, expected):
    claim = {"id": "a", "statement": "The pore widens.", "support": "An aperture is visible."}
    def ask(*args):
        return {"decision": "REVISE", "claim_checks": [
            {"id": "a", "status": status, "reason": "Widening lacks support", "quote": quote}]}
    result = _complete_fact_review({"decision": "PASS", "passed_ids": []}, {"claims": [claim]}, {},
                                   ask, lambda *args: None, 0)
    assert result["decision"] == expected and not result["passed_ids"]
    if expected == "REVISE":
        assert result["research_gap"]["missing_mechanisms"] == [claim["statement"]]


def test_full_frame_and_coordinate_counterexamples():
    tiles = [{"id": "FULL 4", "time_s": 2., "view": "full"},
             {"id": "CROP AFTER", "time_s": 2., "view": "crop"}]
    measured = {"safe_box": [-7,-4,7,4], "samples": [{"time_s": 2., "reference_y": {"level_1": 2.8},
                      "label_boxes": {"tip": [-8,1,1,2], "base": [-3,1,1,2]}}]}
    def check(**kwargs):
        finding = dict(tile_id="FULL 4", time_s=2., object="tip", kind="frame_edge") | kwargs
        return evidence_conflict({"verdict": "REVISE", "visual_finding": finding}, tiles, measured)
    assert not check()
    assert check(tile_id="CROP AFTER") and check(time_s=1.) and check(object="base")
    assert check(kind="reference_timing", reference_id="level_1", reference_y=3.1)
    assert not check(kind="reference_timing", reference_id="level_1", reference_y=2.8)


def test_panel_routing_and_spanning_contract():
    contract = {"end_state": "Three independent panels remain visible."}
    assert diagram_presentation({"observable_contract": contract})[0]["renderer"] == "freeform"
    contract["presentation"] = {"simultaneous_panels": 1}
    assert diagram_presentation({"observable_contract": contract})[1]
    ir = {"archetype": "nested_compartments", "compartments": [
        {"id": "shell", "label": "Envelope", "layer_order": 1, "shape": "rounded_rect",
         "color": "#A2C8EF", "mechanical_mode": "rigid"}]}
    with pytest.raises(ValueError, match="missing divider-spanning channels"):
        preflight_diagram_contract(ir, {"observable_contract": {"presentation": {"spanning_entities": ["Pore"]}}})


def test_replay_previous_review_and_presentation():
    root = Path(os.environ.get("BIOVIDEO_V648_REPLAY_BASE",
        Path(__file__).resolve().parents[1] / "fixtures/fact_review"))
    old = json.loads((root/"D02/run/fact_sheet_round_0.json").read_text())
    selected = []
    def incomplete(stage, prompt, ctx):
        selected.extend(row["id"] for row in ctx["facts"]["claims"])
        return {}
    result = _complete_fact_review(old["raw_review"], old["facts"], {}, incomplete, lambda *args: None, 0)
    assert selected == ["c5", "c5"] and result["decision"] == "BLOCKED"
    storyboard = json.loads((root/"D03/run/storyboard.json").read_text())
    assert diagram_presentation(storyboard["scenes"][-1])[0]["simultaneous_panels"] == 3
