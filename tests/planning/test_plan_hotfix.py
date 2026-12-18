import copy
import re
from pathlib import Path

import pytest

from biovideoagent.planning.guidance import DIAGRAM, GENERATIVE
from biovideoagent.agents.planner import plan
from biovideoagent.planning.validation import validate_plan, validate_states

FACTS = {"claims": [{"id": "fact"}]}
TASK = {"request": "Explain the mechanism.", "duration": 18, "backend": "auto"}


def proposal():
    scene = {
        "title": "Movement", "design": "A moving subject", "archetype": "unsupported", "unsupported_reason": "Fixture requires custom geometry", "modality_route": DIAGRAM, "duration": 6,
        "observable_contract": {"claim_ids": ["fact"], "initial_state": "An object rests on the left.",
                                "visible_action": "It moves right.", "end_state": "It rests on the right.",
                                "forbidden_errors": ["Wrong direction"]},
        "states": [{"state_id": "a", "start": 0, "end": 3, "condition_label": "Start",
                    "visual_state": "The stationary subject is on the left side."},
                   {"state_id": "b", "start": 3, "end": 6, "condition_label": "End",
                    "visual_state": "The subject rests on the right side."}],
        "captions": [{"text": "Starting position", "state_id": "a"}],
    }
    return {"entity_style_guide": [{"entity": "Subject", "geometry": "oval", "color": "#FFFFFF"}],
            "scenes": [copy.deepcopy(scene) for _ in range(3)]}


def test_validate_states_accepts_synonymous_opening_description():
    data = proposal()
    scene = data["scenes"][1]
    assert validate_states(scene, 6) == scene["states"]
    assert validate_plan(data, FACTS, 18)["scenes"][1]["states"] == scene["states"]
    for field, update in [
        ("states", lambda s: s.update(states=[])),
        ("states[1].start", lambda s: s["states"][1].update(start=4)),
        ("observable_contract.initial_state", lambda s: s["observable_contract"].update(initial_state=" ")),
        ("captions[0].state_id", lambda s: s["captions"][0].update(state_id="missing")),
        ("captions[0].end", lambda s: s["captions"][0].update(start=0, end=4)),
    ]:
        subject = proposal()
        update(subject["scenes"][1])
        with pytest.raises(ValueError, match=re.escape(f"scene_02.{field}:")):
            validate_plan(subject, FACTS, 18)


def test_plan_decouples_structural_and_semantic_retries():
    valid = proposal()
    contradictory = proposal()
    contradictory["scenes"][0]["states"][0]["visual_state"] = "The subject already rests on the right."
    invalid = proposal()
    for draft in (invalid, contradictory, valid):
        for shot in draft["scenes"]:
            shot["archetype"] = "flow_chain"
            shot.pop("unsupported_reason")
    invalid["scenes"][0]["states"][1]["start"] = 4
    for num_invalid, audits in [
        (1, [{"decision": "REVISE", "issues": ["scene_01 begins in the result pose."]}, {"decision": "PASS"}]),
        # Three malformed proposals still leave room for two audits under the seven-call cap.
        (3, [{"decision": "REVISE", "issues": ["scene_01 begins in the result pose."]}, {"decision": "PASS"}]),
    ]:
        planners = iter([invalid] * num_invalid + [contradictory] * (len(audits) - 1) + [valid])
        count = {"scene_plan": 0, "scene_plan_review": 0}
        replies = iter(audits)

        def ask(stage, prompt, context):
            if stage == "lesson_archetype":
                return {"archetype": "flow_chain"}
            patch = stage == "scene_plan_structure_repair"
            if patch:
                stage = "scene_plan"
            count[stage] += 1
            if stage == "scene_plan_review":
                return next(replies)
            if count[stage] == 2:
                assert context["feedback"]["scene_id"] == "scene_01"
                assert context["feedback"]["field"] == "states[1].start"
            if count[stage] == num_invalid + 2:
                assert context["feedback"]["kind"] == "semantic"
                assert context["feedback"]["issues"] == audits[0]["issues"]
            draft = next(planners)
            if patch:
                from copy import deepcopy
                states = deepcopy(draft["scenes"][0]["states"])
                if states[1]["start"] == 4:
                    states[1]["start"] += count[stage]
                return {"edits": [{"scene_id": "scene_01", "field": "states", "value": states}]}
            return draft

        assert plan(TASK, FACTS, ask)["review"]["decision"] == "PASS"
        assert count == {"scene_plan": num_invalid + len(audits), "scene_plan_review": len(audits)}


def test_plan_revision_preserves_generative_macro_modality():
    data = proposal()
    for shot in data["scenes"]:
        shot["archetype"] = "flow_chain"
        shot.pop("unsupported_reason")
    data["scenes"][0]["archetype"] = "natural_motion"
    data["scenes"][1]["observable_contract"]["transition"] = {"kind": "view_change", "allowed_change": "Change scale", "cue": "Switch the view"}
    data["scenes"][0]["modality_route"] = GENERATIVE
    audit_count = 0

    def ask(stage, prompt, context):
        nonlocal audit_count
        for text in ("Preserve GENERATIVE_VISUAL", "one dominant physical change",
                     "Never downgrade the macro action to PROGRAMMATIC_DIAGRAM"):
            assert text in " ".join(prompt.split())
        source = Path(__file__).resolve().parents[2] / "src/biovideoagent/agents/planner.py"
        assert not re.search(r"anucleat|erythrocyte|red blood cell|plant cell|plasmolysis",
                             "\n".join(p.read_text(encoding="utf-8") for p in [source, *(source.parents[1] / "planning").glob("*.py")]), re.I)
        if audit_count and stage == "scene_plan":
            assert context["previous_proposal"]["scenes"][0]["modality_route"] == GENERATIVE
        if stage == "scene_plan_review":
            assert "previous_proposal" not in context
        if stage == "scene_plan":
            return data
        audit_count += 1
        if audit_count == 1:
            return {"decision": "REVISE", "issues": ["scene_01 has two opposed actions."]}
        return {"decision": "PASS"}

    assert plan(TASK | {"require_mixed": True}, FACTS, ask)["scenes"][0]["modality_route"] == GENERATIVE
    assert audit_count == 2
