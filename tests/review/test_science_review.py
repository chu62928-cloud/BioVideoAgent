"""Public development counterexamples. No hidden paired evaluation inputs."""
from copy import deepcopy
from types import SimpleNamespace

import pytest

from biology_expert.review.evidence_review import EvidenceHold, require_checklists, verify
from biology_expert.review.time_claims import apply_time_claims
from biology_expert.retrieval.scene_evidence import attach_evidence_questions
from biology_expert.workflows.artifacts import load

QUOTE = "The two threads separate and each acts as a guide."
FACTS = {"claims": [{"id": "x", "support": QUOTE, "statement": "The threads separate.",
                     "source_url": "https://example.org/lesson", "location": "Figure 2"}]}
EVENT = {"event_id": "separation", "subject_or_action": "two threads separate",
         "visual_requirement": "Show the two threads separating."}
CHECK = {"unit_id": "separation", "subject": "two threads", "condition": "paired",
         "visual_test": "look for separation", "simplification": "no scale", "reason": "explicit",
         "scope": "SUPPORTED", "timing": "NOT_ASSERTED", "direction": "NOT_ASSERTED",
         "decision": "SUPPORTED", "citations": [{"source_id": "x:0", "quote": QUOTE}]}
SHOT = {"scene_id": "a", "title": "Separation", "duration": 4, "captions": [],
        "observable_contract": {"claim_ids": ["x"], "visible_action": "separate", "forbidden_errors": []},
        "states": [{"state_id": "one", "condition_label": "opening", "visual_state": "moving apart",
                    "start": 0, "end": 4}]}


def intent(root, ask, event=EVENT, facts=FACTS):
    return verify(root, "Show the threads.", facts,
                  {"non_negotiable_visual_events": [event]}, ask, None, phase="intent")


def test_bound_pass_is_reused_only_for_the_same_source_and_action(tmp_path):
    calls = []
    def ask(*args):
        calls.append(args[0])
        return {"checks": [CHECK]}
    row = intent(tmp_path, ask)
    assert row["status"] == "PASS"
    assert row["checks"][0]["citations"][0]["location"] == "Figure 2"
    assert intent(tmp_path, ask) == row and len(calls) == 1
    intent(tmp_path, ask, EVENT | {"visual_requirement": "Show a different outline."})
    other = deepcopy(FACTS)
    other["claims"][0]["location"] = "Figure 3"
    intent(tmp_path, ask, facts=other)
    assert len(calls) == 3


@pytest.mark.parametrize("change", [
    {"required_capabilities": ["full_span_separation"]},
    {"visual_requirement": "They fully separate before the next action begins."},
    {"visual_requirement": "Only after they move, the other event starts."},
    {"visual_requirement": "先整段分开，完成后再开始下一步。"},
])
def test_added_scope_or_order_cannot_be_passed_by_model(tmp_path, change):
    with pytest.raises(EvidenceHold) as exc:
        intent(tmp_path, lambda *_: pytest.fail("stop before routing"), EVENT | change)
    assert exc.value.report["status"] == "EVIDENCE_REVIEW_REQUIRED"


@pytest.mark.parametrize("invalid", [
    {"citations": [{"source_id": "x:0", "quote": "The threads always move to the right."}]},
    {"citations": [{"source_id": "y:0", "quote": QUOTE}]}, {"citations": []},
    {"unit_id": "not_supplied"}, {"direction": None},
])
def test_invalid_binding_gets_one_correction_and_never_passes(tmp_path, invalid):
    attempts = []
    def ask(*args):
        attempts.append(args)
        return {"checks": [CHECK | invalid]}
    with pytest.raises(EvidenceHold) as exc:
        intent(tmp_path, ask)
    assert exc.value.report["status"] == "EVIDENCE_FORMAT_REQUIRED"
    assert len(attempts) == 2


def test_unsupported_dimension_blocks_even_when_decision_is_supported(tmp_path):
    with pytest.raises(EvidenceHold, match="overstates direction"):
        intent(tmp_path, lambda *_: {"checks": [CHECK | {"direction": "UNSUPPORTED",
                                                        "reason": "overstates direction"}]})


def test_genuine_full_separation_requires_that_part_of_the_citation(tmp_path):
    quote = "The threads separate completely."
    facts = {"claims": [FACTS["claims"][0] | {"support": QUOTE + " " + quote}]}
    event = EVENT | {"required_capabilities": ["full_span_separation"]}
    with pytest.raises(EvidenceHold):
        intent(tmp_path, lambda *_: {"checks": [CHECK]}, event, facts)
    cited = CHECK | {"citations": [{"source_id": "x:0", "quote": quote}]}
    assert intent(tmp_path, lambda *_: {"checks": [cited]}, event, facts)["status"] == "PASS"


def test_checklist_repair_and_opportunistic_figure_gap():
    board = {"scenes": [deepcopy(SHOT)]}
    wrong = {}
    valid = {"scenes": [{"scene_id": "a", "states": [{"state_id": "one", "evidence_needs": [
        {"role": "structure", "claim_id": "x", "kind": "appearance", "slots": {"subject": "threads"}},
        {"role": "change", "claim_id": "x", "kind": "sequence",
         "slots": {"subject": "threads", "before": "paired", "after": "apart"}}]}]}]}
    replies = iter([wrong, valid])
    attach_evidence_questions(board, FACTS, lambda *_: next(replies))
    require_checklists(board, FACTS)
    board["scenes"][0]["evidence_checklist"]["items"][0]["source"]["support"] = "not cited"
    with pytest.raises(EvidenceHold):
        require_checklists(board, FACTS)
    attach_evidence_questions(board, FACTS, lambda *_: wrong)
    with pytest.raises(EvidenceHold) as exc:
        require_checklists(board, FACTS)
    assert exc.value.report["status"] == "EVIDENCE_FORMAT_REQUIRED"


def test_quantity_claims_measure_the_display_interval_and_respect_net_motion():
    ir = {"field_mode": "selective_membrane", "regions": [{"side": "right", "label": "Dialysate"}],
          "species": [{"id": "urea", "label": "Urea"}, {"id": "protein", "label": "Protein"}]}
    rows = [{"id": "urea", "sample_fractions": [0, .25, .5, 1], "total_counts": [24]*4,
             "left_counts": [24, 22, 18, 12], "expected_total": 24}]
    def detect(text):
        shot = {"duration": 4, "states": [{"start": 0, "end": 2, "condition_label": text}]}
        report = {"passed": True, "checks": {}, "metrics": {"registered_motion": {"events": rows}}}
        apply_time_claims(report, shot, ir)
        return report
    result = detect("Steep urea gradient: many urea in blood, none in dialysate")
    assert not result["passed"]
    observed = result["metrics"]["time_claims"][0]["observations"]
    assert observed[-1] == {"time_s": 1, "total": 24, "count": 2, "passed": False}
    assert detect("Initially, no urea in dialysate")["passed"]
    assert detect("No net urea flux")["passed"]
    assert not detect("All urea in dialysate")["passed"]
    assert not detect("Urea already reached the dialysate")["passed"]
    assert not detect("Urea has not yet entered dialysate")["passed"]
    assert not detect("No protein in dialysate")["passed"]  # no detections


def test_production_holds_expanded_intent_before_rendering(tmp_path, monkeypatch):
    from biology_expert.workflows import lesson as lesson_module
    monkeypatch.setattr(lesson_module.Researcher, "run", lambda *_: FACTS)
    run = lesson_module.LessonRun(tmp_path, {"request": "Show two threads", "budget": 5},
                               models=SimpleNamespace(ledger=SimpleNamespace(summary=lambda: {})))
    run.ask = lambda *_: {"non_negotiable_visual_events": [
        EVENT | {"required_capabilities": ["full_span_separation"]}], "omittable_details": []}
    result = run.run()
    assert result["release_status"] == "EVIDENCE_REVIEW_REQUIRED" and not result["release_approved"]
    assert not (tmp_path/"storyboard.json").exists()
    assert load(tmp_path/"result.json") == result


def test_outcome_does_not_imply_whole_span_separation():
    from biology_expert.review.evidence_review import assertions
    assert assertions({"description": "Pairs held apart. Each contains a full-length copy."}) == []
    assert assertions({"captions": ["The iris relaxes."], "labels": ["Iris"]}) == ["effector:iris:relax"]
    assert assertions({"captions": ["A ring contracts."], "labels": ["Ring"]}) == ["effector:ring:contract"]


def test_actor_action_needs_support_not_just_a_correct_outcome(tmp_path):
    shot = deepcopy(SHOT)
    shot["diagram_labels"] = ["Iris", "Pupil"]
    shot["captions"] = [{"state_id": "one", "text": "The iris relaxes and the pupil dilates."}]
    facts = {"claims": [FACTS["claims"][0] | {"support": "The iris dilates the pupil in dim light."}]}
    with pytest.raises(EvidenceHold, match="effector:iris:relax"):
        verify(tmp_path, "Show a response.", facts, {"scenes": [shot]},
               lambda *_: pytest.fail("unverified action"), None, phase="storyboard")


def test_semantic_interruption_can_resume_without_a_false_rejection(tmp_path):
    def offline(*args):
        raise TimeoutError()
    with pytest.raises(EvidenceHold) as exc:
        intent(tmp_path, offline)
    assert exc.value.report["status"] == "EVIDENCE_UNMEASURED"
    assert intent(tmp_path, lambda *_: {"checks": [CHECK]})["status"] == "PASS"


def test_repair_keeps_claim_identity_and_never_uses_an_unrelated_source():
    from biology_expert.retrieval.scene_evidence import _repair_questions
    shot = deepcopy(SHOT)
    facts = {"claims": FACTS["claims"] + [FACTS["claims"][0] | {"id": "y"}]}
    base = {"role": "structure", "kind": "appearance", "claim_id": "y", "slots": {"subject": "threads"}}
    group, edits = _repair_questions(shot, [base], facts)
    assert group[0]["claim_id"] == "x" and edits[0]["old"] == "y" and base["claim_id"] == "y"
    assert not _repair_questions(shot, [base | {"claim_id": "unknown"}], facts)[1]
    assert not _repair_questions(shot, [base | {"slots": {"subject": "ball"}}], facts)[1]
    change = {"role": "change", "kind": "sequence", "claim_id": "x",
              "slots": {"subject": "threads", "before": "paired", "after": "apart"}}
    derived, _ = _repair_questions(shot, [change], facts)
    assert derived[1]["role"] == "structure" and derived[1]["claim_id"] == "x"


def test_publication_needs_both_review_stages(tmp_path):
    from biology_expert.review.blind_fidelity import bound_pass
    old = {"verdict": "PASS", "failure_types": [], "video_sha256": "a"*64}
    assert bound_pass(old, "a"*64, allow_legacy=True)
    assert not bound_pass(old, "a"*64)
