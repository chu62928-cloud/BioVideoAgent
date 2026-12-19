from copy import deepcopy

import pytest

from biovideoagent.models.structured import OutputError
from biovideoagent.planning.evidence_loop import _patch
from biovideoagent.review.evidence_review import _units, sources_for
from biovideoagent.review.temporal import review_context

FACTS = {"claims": [dict(id="a", support="First source.", source_url="url")]}
ISSUES = [dict(unit_id="a/s2", reason="missing support")]


def board():
    def shot(sid, first, last):
        return dict(scene_id=sid, title="Motion", design="Side view",
                    observable_contract=dict(visible_action="Moves", claim_ids=["a"],
                                             initial_state=first, end_state=last),
                    states=[dict(state_id=f"s{i}", start=i-1, end=i, condition_label="Pose",
                                 visual_state=text) for i, text in enumerate([first, last], 1)],
                    captions=[dict(state_id="s2", text="Motion")])
    return dict(entity_style_guide=[], scenes=[shot("a", "Left", "Center"), shot("b", "Center", "Right")])


def test_shot_action_has_a_single_scope_and_explicit_cut():
    b = board()
    units = _units(b, sources_for(FACTS), "storyboard")
    ctx = review_context(b, units)
    assert ctx["shots"][0]["overall_action"] == "Moves"
    assert all("action" not in row for row in ctx["units"])
    assert ctx["units"][2]["previous_unit"] == "a/s2"
    b["scenes"][1]["observable_contract"]["transition"] = {"kind": "time_jump"}
    assert review_context(b, units)["units"][2]["previous_unit"] is None


def test_corrected_endpoint_propagates_once_without_changing_source():
    b = board()
    result = _patch(b, ISSUES, {"edits": [dict(unit_id="a/s2", field="visual_state", value="Near center")]})
    assert b == board()
    left, right = result["scenes"]
    assert left["observable_contract"]["end_state"] == right["states"][0]["visual_state"] == "Near center"


@pytest.mark.parametrize("uid,field,value", [
    ("b/s2", "caption", "Other"), ("a/s2", "claim_ids", "x"), ("a/s2", "caption", "Motion"),
    ("a/s1", "caption", "New"), ("a/s3", "visual_state", "New"), ("a/s2", "design", "Short")])
def test_reject_out_of_scope_or_empty_edits(uid, field, value):
    with pytest.raises(OutputError):
        _patch(board(), ISSUES, {"edits": [dict(unit_id=uid, field=field, value=value)]})


def test_label_repair_propagates_only_across_a_continuous_cut():
    b = board()
    reply = {"edits": [dict(unit_id="a/s2", field="condition_label", value="At center")]}
    assert _patch(b, ISSUES, reply)["scenes"][1]["states"][0]["condition_label"] == "At center"
    b["scenes"][1]["observable_contract"]["transition"] = {"kind": "view_change"}
    assert _patch(b, ISSUES, reply)["scenes"][1]["states"][0]["condition_label"] == "Pose"


def run_planner(root, calls, *, mode="fix"):
    from biovideoagent.agents.planner import Planner
    from biovideoagent.workflows.task import DEFAULTS
    from tests.planning.test_sequence import draft

    def ask(purpose, instruction, context):
        calls.append(purpose)
        if purpose == "lesson_archetype":
            return dict(archetype="flow_chain", required_capabilities=[], explicit_external_macro_observation=False)
        if purpose == "scene_plan":
            src = draft()
            assert context["visual_morphology_reference"] == ["guide"]
            assert list(context["slots"]) == ["scene_01", "scene_02"]
            reply = dict(entity_style_guide=src["entity_style_guide"], opening=src["scenes"][0]["beats"][0])
            for key, shot in zip(context["slots"], src["scenes"], strict=True):
                reply[key] = shot | dict(claim_ids=["a"], beats=shot["beats"][1:])
            return reply
        if purpose == "scene_plan_review":
            assert context["visual_morphology_reference"] == ["guide"]
            assert context["focus"] == "motion"
            if mode == "semantic" and calls.count(purpose) > 1:
                return dict(decision="REVISE", blocker_issues=["Wrong movement"])
            return dict(decision="PASS", blocker_issues=[])
        if purpose == "scene_evidence_questions":
            needs = [dict(claim_id="a", role="structure", kind="appearance", slots={"subject":"object"}),
                     dict(claim_id="a", role="change", kind="direction",
                          slots=dict(subject="object", origin="left", destination="right"))]
            return dict(scenes=[dict(scene_id=shot["scene_id"], states=[
                dict(state_id=row["state_id"], evidence_needs=needs) for row in shot["states"]])
                for shot in context["scenes"]])
        if purpose == "science_storyboard":
            if mode == "format":
                return {"checks": []}
            assert "shots" in context
            checks = [dict(unit_id=u["unit_id"], subject="object", condition="visible",
                           visual_test="look for motion", simplification="diagram", reason="supported",
                           scope="SUPPORTED", timing="NOT_ASSERTED", direction="NOT_ASSERTED",
                           decision="SUPPORTED", citations=[dict(source_id="a:0", quote="First source.")])
                      for u in context["units"]]
            if mode == "reject" or (mode != "pass" and calls.count(purpose) == 1):
                checks[1].update(decision="REVIEW", reason="Unsupported extra detail")
            elif mode == "fix":
                assert context["shots"][0]["design"] == "Straight path from left to right"
            return {"checks": checks}
        if purpose == "scene_plan_local_repair":
            assert context["issues"][0]["unit_id"] == "scene_01/s2"
            return {"edits": [dict(unit_id="scene_01/s2", field="design", value="Straight path from left to right")]}
        pytest.fail(purpose)

    return Planner(ask, lambda *args: None).run(
        root, DEFAULTS | dict(request="Show movement", duration=15), FACTS,
        dict(focus="motion", non_negotiable_visual_events=[]), ["guide"])


@pytest.mark.parametrize("mode,edits", [("pass", 0), ("fix", 1)])
def test_production_plan_rechecks_once_and_resumes_without_calls(tmp_path, mode, edits):
    from types import SimpleNamespace
    from biovideoagent.workflows.production import LessonServices

    calls = []
    saved = run_planner(tmp_path, calls, mode=mode)
    assert saved["visual_intent"]["focus"] == "motion"
    assert calls.count("lesson_archetype") == calls.count("scene_plan") == 1
    assert calls.count("scene_plan_local_repair") == edits
    for purpose in ("scene_plan_review", "scene_evidence_questions", "science_storyboard"):
        assert calls.count(purpose) == 1 + edits
    before = list(calls)
    assert run_planner(tmp_path, calls, mode=mode) == saved
    assert calls == before
    lesson = SimpleNamespace(root=tmp_path, task=dict(request="Show movement"),
                             ask=lambda *a: pytest.fail("Duplicate review"),
                             state=SimpleNamespace(event=lambda *a: None))
    assert LessonServices(lesson, FACTS).check_science(saved)["status"] == "PASS"


@pytest.mark.parametrize("mode,edits", [("format", 0), ("reject", 1), ("semantic", 1)])
def test_no_second_edit_or_unapproved_storyboard(tmp_path, mode, edits):
    from biovideoagent.review.evidence_review import EvidenceHold
    calls = []
    with pytest.raises(ValueError if mode == "semantic" else EvidenceHold) as exc:
        run_planner(tmp_path, calls, mode=mode)
    if mode == "format":
        assert exc.value.report["status"] == "EVIDENCE_FORMAT_REQUIRED"
    assert calls.count("scene_plan_local_repair") == edits
    assert not (tmp_path / "storyboard.json").exists()


def test_updated_design_requires_fresh_verification(tmp_path):
    from biovideoagent.planning.evidence_loop import review_storyboard
    from biovideoagent.review.evidence_review import EvidenceHold

    board = run_planner(tmp_path, [], mode="pass")
    board["scenes"][0]["design"] = "Different motion along a curved path"
    calls = []

    def review(purpose, instruction, context):
        calls.append(purpose)
        assert context["shots"][0]["design"] == board["scenes"][0]["design"]
        return {"checks": []}

    with pytest.raises(EvidenceHold):
        review_storyboard(tmp_path, dict(request="Show movement"), FACTS, board, review, None)
    assert calls and set(calls) == {"science_storyboard"}
