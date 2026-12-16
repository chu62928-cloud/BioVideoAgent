import pytest

from biology_expert.review.scene_relations import apply_relation_repair, relation_targets
from biology_expert.retrieval.sources import _complete_fact_review, _editable_claim_ids


def test_scalar_local_edit_preserves_events():
    state = {"opening": "small", "end": "large", "events": [{"to_state": "growing"}]}
    scene = {"observable_contract": {"entity_states": {"shape": state}}}
    proposal = {"scenes": [scene]}
    issue = {"scene_id": "scene_01", "entity_id": "shape", "field": "entity_states.shape.end"}
    targets = relation_targets([issue], proposal)
    row = {"scene_id": "scene_01", "entity_id": "shape", "state": "growing"}
    result = apply_relation_repair(proposal, targets, {"repairs": [row]})
    assert result["scenes"][0]["observable_contract"]["entity_states"]["shape"] == state | {"end": "growing"}
    with pytest.raises(ValueError, match="state object"):
        apply_relation_repair(proposal, relation_targets([issue | {"field": "entity_states.shape.events"}], proposal),
                              {"repairs": [row]})


def test_scoped_coverage_edit_keeps_other_supported_claims_locked():
    claims = [{"id": key} for key in ("a1", "a2", "a11")]
    review = {"passed_ids": [c["id"] for c in claims], "decision": "REVISE",
              "research_gap": {"evidence_sufficient_for_repair": True, "suggested_action": "Combine a1/a2."}}
    assert _editable_claim_ids(claims, review) == ["a1", "a2"]
    review["research_gap"]["repair_claim_ids"] = ["a2"]
    assert _editable_claim_ids(claims, review) == ["a2"]


def test_keyed_check_still_requires_verbatim_quote():
    draft = {"claims": [{"id": "x", "support": "supported passage"}]}
    raw = {"decision": "PASS", "passed_ids": ["x"], "claim_checks": {"x": {"status": "supported", "quote": "passage"}}}
    assert _complete_fact_review(raw, draft, {}, None, None, 0)["decision"] == "PASS"
    raw["claim_checks"]["x"]["quote"] = "unknown"
    result = _complete_fact_review(raw, draft, {}, lambda *_: raw, lambda *_: None, 0)
    assert result["unresolved_review_ids"] == ["x"]


def test_indexed_evidence_keeps_full_intervening_source_text():
    draft = {"claims": [{"id": "x", "support": "First. Middle. Last."}]}
    raw = {"decision": "PASS", "passed_ids": ["x"], "claim_checks": []}
    def ask(_, prompt, context):
        assert len(context["numbered_evidence"]["x"]) == 3
        return raw | {"claim_checks": [{"id": "x", "status": "supported", "sentence_span": [1, 3]}]}
    review = _complete_fact_review(raw, draft, {}, ask, lambda *_: None, 0)
    assert review["decision"] == "PASS"
    assert review["claim_checks"][0]["quote"] == draft["claims"][0]["support"]


def test_repeated_state_is_a_hold_and_cannot_certify_a_transition():
    from biology_expert.review.scene_relations import validate_scene_relations
    def check(end):
        scene = {"scene_id": "scene_01", "observable_contract": {"claim_ids": ["a"],
                 "entity_states": {"item": {"opening": "held", "end": end,
                 "events": [{"at_frac": .3, "to_state": "held", "claim_id": "a"}]}}}}
        errors = validate_scene_relations([scene], {"a"})
        assert scene["observable_contract"]["entity_states"]["item"]["events"] == []
        return errors
    assert not check("held")
    assert check("released")[0]["field"].endswith(".end")
