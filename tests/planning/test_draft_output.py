from copy import deepcopy

import pytest
from pydantic import create_model

from biovideoagent.agents.planner import plan
from biovideoagent.planning.constraints import PlanStructureError
from biovideoagent.planning.guidance import PLAN_OUTPUT, PLUGIN_PLAN_PROMPT
from biovideoagent.planning.output import StoryboardDraft, draft_errors, field_outline
from biovideoagent.planning.validation import validate_plan
from tests.planning.test_plan_hotfix import FACTS, TASK, proposal


def test_outline_follows_model_and_preserves_plugin_extensions():
    extended = create_model("Extended", __base__=StoryboardDraft, focus=(str, ...))
    assert "focus" in field_outline(extended)
    assert "focus" not in field_outline()
    assert PLUGIN_PLAN_PROMPT.count(field_outline()) == 1
    draft = proposal()
    draft["scenes"][0]["observable_contract"]["extra_geometry"] = {"kind": "line"}
    before = deepcopy(draft)
    assert not list(draft_errors(draft))
    assert draft == before
    assert StoryboardDraft.model_validate(draft).model_dump(exclude_unset=True) == before


def test_static_errors_and_runtime_errors_share_repair_scope():
    draft = proposal()
    del draft["scenes"][0]["title"]
    draft["scenes"][1]["observable_contract"]["forbidden_errors"] = [" "]
    draft["scenes"][2]["duration"] = 7
    with pytest.raises(PlanStructureError) as caught:
        validate_plan(draft, FACTS, 18)
    errors = {(e["scene_id"], e["field"]): e for e in caught.value.errors}
    assert errors["scene_01", "title"]["code"] == "missing"
    assert errors["scene_02", "observable_contract.forbidden_errors[0]"]["code"] == "string_pattern_mismatch"
    assert ("storyboard", "scenes[*].duration") in errors


def test_optional_timing_data_is_not_required_and_numbers_are_strict():
    draft = proposal()
    shot = draft["scenes"][0]
    shot["events"] = None
    assert not list(draft_errors(draft))
    shot["duration"] = True
    assert [e["field"] for e in draft_errors(draft)] == ["duration"]


def test_revision_has_only_one_output_instruction():
    draft = proposal()
    for shot in draft["scenes"]:
        shot["archetype"] = "flow_chain"
        del shot["unsupported_reason"]
    seen = []

    def ask(stage, prompt, context):
        seen.append(stage)
        if stage == "lesson_archetype":
            return {"archetype": "flow_chain"}
        if stage == "scene_plan":
            assert PLAN_OUTPUT in prompt
            invalid = deepcopy(draft)
            invalid["scenes"][0]["states"][1]["start"] = 4
            return invalid
        if stage == "scene_plan_structure_repair":
            assert PLAN_OUTPUT not in prompt and "replan_reason" in prompt
            return {"edits": [{"scene_id": "scene_01", "field": "states", "value": draft["scenes"][0]["states"]}]}
        assert stage == "scene_plan_review"
        return {"decision": "PASS", "blocker_issues": []}

    plan(TASK, FACTS, ask)
    assert seen.count("scene_plan_structure_repair") == 1
