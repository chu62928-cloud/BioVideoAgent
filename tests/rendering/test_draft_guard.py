from copy import deepcopy
from pathlib import Path
import re

import pytest

from biovideoagent.agents import planner as planning

TASK = {"request": "Explain selective tracer uptake in a diatom.", "duration": 18, "backend": "auto"}
FACTS = {"claims": [{"id": "C1", "statement": "A tracer follows its concentration gradient."}]}


def proposal():
    guide = [
        {"entity": name, "geometry": geometry, "color": color, "layer_order": index}
        for index, (name, geometry, color) in enumerate([
            ("Silica shell", "Oval, centered, width 4 and height 2", "#F8CF70"),
            ("Flexible interface", "Thin closed contour inside shell", "#8677E2"),
            ("Interior matrix", "Broad inner fill", "#9CE5BC"),
            ("Storage inclusion", "Rounded interior region", "#E686AA"),
        ])
    ]
    scenes = []
    for index in range(3):
        opening = ("Silica shell contains the flexible interface, interior matrix and storage inclusion."
                   if index == 0 else "Storage inclusion rests inside its compartment.")
        scenes.append({
            "title": f"Uptake phase {index + 1}", "design": "Show sustained movement of tracer.",
            "archetype": "unsupported", "unsupported_reason": "Fixture requires custom geometry", "modality_route": planning.DIAGRAM, "visual_scale": planning.MICRO, "duration": 6,
            "observable_contract": {"claim_ids": ["C1"], "initial_state": opening,
                                    "visible_action": "The tracer crosses the interface.",
                                    "end_state": "Storage inclusion holds more tracer.",
                                    "forbidden_errors": ["Inverted gradient"]},
            "states": [{"state_id": "start", "start": 0, "end": 6, "visual_state": opening,
                        "condition_label": "Uptake"}],
            "captions": [{"text": "The tracer concentration changes."}],
        })
    return {"entity_style_guide": guide, "scenes": scenes}


def test_plan_review_prompt_distinguishes_carryover_state_from_premature_outcome_and_demotes_render_microdetails():
    draft = proposal()
    for shot in draft["scenes"]:
        shot["archetype"] = "spatial_gradient"
    draft["scenes"][1]["observable_contract"]["initial_state"] = draft["scenes"][0]["observable_contract"]["end_state"]

    def ask(stage, prompt, context):
        if stage == "lesson_archetype":
            return {"archetype": "spatial_gradient"}
        if stage == "scene_plan":
            return draft
        rule = " ".join(prompt.split())
        assert "A matching inherited opening pose is never a premature state" in rule
        assert "A new outcome of the current shot appearing before its own driving transition is a premature state" in rule
        assert "gradient direction scientifically opposite to the net flow specified by the facts is a hard blocker" in rule
        assert "Put rendering implementation details in minor_notes, never blocker_issues" in rule
        assert "0.4–0.8 s onset window" in rule and "stationary baseline particles remaining on the source side" in rule
        assert context["current_proposal"]["scenes"][1]["continuity_from_scene_id"] is None
        return {"decision": "REVISE", "blocker_issues": [], "minor_notes": ["Allow a brief introductory hold."]}

    assert planning.plan(TASK, FACTS, ask)["review"]["decision"] == "PASS"


def test_plan_preserves_last_valid_proposal_on_empty_reply_and_separates_structure_retries():
    initial = proposal()
    for shot in initial["scenes"]:
        shot["archetype"] = "spatial_gradient"
    revised = deepcopy(initial)
    revised["scenes"][0]["title"] = "Corrected tracer entry"
    calls = []
    events = []

    def ask(stage, _, context):
        if stage == "lesson_archetype":
            return {"archetype": "spatial_gradient"}
        calls.append(stage)
        call = len(calls)
        if call == 1:
            return initial
        if call == 2:
            return {"decision": "REVISE", "blocker_issues": ["Clarify tracer entry."]}
        if call in {3, 4}:
            baseline = context["previous_proposal"]
            assert baseline["scenes"][0]["title"] == initial["scenes"][0]["title"]
            assert baseline["entity_style_guide"][0]["layer_order"] == 1
            if call == 3:
                return {}
            assert context["feedback"]["kind"] == "structure"
            assert context["feedback"]["prior_semantic_feedback"]["issues"] == ["Clarify tracer entry."]
            return revised
        return {"decision": "PASS", "blocker_issues": []}

    board = planning.plan(TASK, FACTS, ask, lambda *row: events.append(row))
    assert calls == ["scene_plan", "scene_plan_review", "scene_plan", "scene_plan", "scene_plan_review"]
    assert board["scenes"][0]["title"] == "Corrected tracer entry"
    assert [payload["semantic_review_round"] for stage, _, payload in events
            if stage == "scene_plan_review"] == [1, 2]

    attempts = []

    def reject(stage, _, __):
        if stage == "lesson_archetype":
            return {"archetype": "spatial_gradient"}
        attempts.append(stage)
        if stage == "scene_plan_review":
            return {"decision": "REVISE", "blocker_issues": ["Clarify tracer entry."]}
        return {} if len(attempts) == 3 else initial

    with pytest.raises(ValueError, match="Independent storyboard audit"):
        planning.plan(TASK, FACTS, reject)
    assert len(attempts) == 7


def test_normalize_shifts_zero_based_layer_order_and_scopes_full_layered_entities_to_all_micro_diagrams():
    authored = proposal()
    authored["entity_style_guide"].reverse()
    authored["scenes"][1].pop("visual_scale")
    board = planning.validate_plan(authored, FACTS, 18)
    expected = sorted(board["entity_style_guide"], key=lambda row: row["layer_order"])
    assert [row["layer_order"] for row in expected] == [1, 2, 3, 4]
    assert [row["layer_order"] for row in authored["entity_style_guide"]] == [3, 2, 1, 0]
    assert sum(row["reason"] == "zero_based_layer_order" for row in board["normalizations"]) == 4
    for shot in board["scenes"]:
        assert shot["entity_style_guide"] == expected
        assert planning.scene_context(shot, FACTS)["entity_style_guide"] == expected
    authored["entity_style_guide"][0]["layer_order"] = 0
    with pytest.raises(planning.PlanStructureError, match="unique positive outer-to-inner layer position"):
        planning.validate_plan(authored, FACTS, 18)


def test_no_topic_hardcoding_in_prompts_and_code():
    root = Path(__file__).resolve().parents[2]
    sources = list((root / "src/biovideoagent").rglob("*.py"))
    banned = re.compile(r"\b(?:plant cells?|vacuoles?|cell walls?|turgor|plasmolysis|wilting|diatoms?)\b"
                        r"|植物细胞|质壁分离|萎蔫|液泡|细胞壁|膨压", re.I)
    assert not [path for path in sources if banned.search(path.read_text(encoding="utf-8"))]
