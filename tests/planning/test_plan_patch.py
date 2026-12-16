from copy import deepcopy

import pytest

from biology_expert.workflows.plan_patch import apply_plan_patch, repair_scope
from biology_expert.agents.planner import scope_entity_style_guide


def test_caption_revision_preserves_neighbor_and_frozen_claim_ids():
    raw = {"scenes": [{"captions": ["扩大"]}, {"captions": ["再次变大"], "observable_contract": {"claim_ids": ["c2"]}}]}
    before = deepcopy(raw)
    board = {"scenes": [{"scene_id": "scene_01"}, {"scene_id": "scene_02"}]}
    review = {"blocker_issues": ["opening already expanded"], "repair_targets": [
        {"issue": 1, "scene_id": "scene_02", "field": "captions"}]}
    scope = repair_scope(review, board)
    edit = {"scene_id": "scene_02", "field": "captions", "value": ["保持扩大"]}
    patched = apply_plan_patch(raw, board, scope, {"edits": [edit]})
    assert raw == before and patched["scenes"][0] == before["scenes"][0]
    assert patched["scenes"][1] == before["scenes"][1] | {"captions": ["保持扩大"]}
    with pytest.raises(ValueError):
        apply_plan_patch(raw, board, scope, {"edits": [edit, edit | {"scene_id": "scene_01"}]})
    assert repair_scope(review | {"blocker_issues": ["one", "two"]}, board) == []


def test_visible_machine_id_scopes_style_across_languages():
    guide = [{"entity": "panel_a"}, {"entity": "panel_b"}]
    scene = {"title": "观察变化", "observable_contract": {"entity_states": {
        "panel_a": {"visible": True}, "panel_b": {"visible": False}}}}
    assert scope_entity_style_guide(scene, guide) == guide[:1]


def test_explicit_subject_matches_two_localized_shots_without_state_transitions():
    guide = [{"entity": "specimen"}, {"entity": "unrelated"}]
    for title in ("开始观察", "观察结束"):
        scene = {"title": title, "observable_contract": {"subject_ids": ["specimen"]}}
        assert scope_entity_style_guide(scene, guide) == guide[:1]


def test_structure_scope_requires_all_findings_to_have_editable_fields():
    from biology_expert.workflows.plan_patch import structure_scope

    proposal = {"scenes": [{"observable_contract": {}}]}
    findings = [{"scene_id": "scene_01", "field": path} for path in
                ("states[0].visual_state", "observable_contract.entity_states.valve.end")]
    assert structure_scope(findings, proposal) == [
        ("scene_01", "observable_contract.entity_states"), ("scene_01", "states")]
    assert not structure_scope(findings + [{"scene_id": "storyboard", "field": "duration"}], proposal)


def test_misplaced_pixel_measurement_can_be_repaired_in_one_patch():
    from biology_expert.review.scene_relations import validate_scene_relations
    from biology_expert.workflows.plan_patch import structure_scope
    scene = {"scene_id": "scene_01", "observable_contract": {"relations": [
        {"type": "terminal_inside", "source_entity": "particle", "target_entity": "air"}]}}
    findings = validate_scene_relations([scene], set())
    fields = dict.fromkeys(field for _, field in structure_scope(findings, {"scenes": [scene]}))
    assert {"observable_contract.relations", "observable_contract.visible_relations",
            "observable_contract.entity_states", "observable_contract.visible_action"} == fields.keys()


def test_panel_revision_can_reconcile_the_whole_shot_from_either_review():
    from biology_expert.workflows.plan_patch import structure_scope

    board = {"scenes": [{"scene_id": "scene_01", "observable_contract": {}}]}
    target = {"scene_id": "scene_01", "field": "observable_contract.presentation"}
    review = {"blocker_issues": ["conflicting layout"], "repair_targets": [target | {"issue": 1}]}
    scope = repair_scope(review, board)
    assert scope == structure_scope([target], board)
    assert {field for _, field in scope} == {"design", "captions", "states", target["field"],
        "observable_contract.initial_state", "observable_contract.visible_action", "observable_contract.end_state"}
