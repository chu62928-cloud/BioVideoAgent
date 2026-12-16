from biology_expert.retrieval.sources import freeze_facts
from biology_expert.workflows.artifacts import load


def test_partial_fact_repair_executes_when_evidence_sufficient_and_mismatch_reason_present(tmp_path):
    class Retriever:
        def textbook_candidates(self, queries, *, excluded):
            assert not excluded, "Partial repair should reuse the accepted evidence"
            return [{"id": "s", "canonical_url": "https://example.org/source"}], []

        def fetch(self, url, topic_id):
            return {"evidence_id": "s", "url": url, "title": "Source", "passages": [
                {"location": "body", "text": "An external force can change a structure's shape. "
                 "The direction of the force affects the direction of the change. "
                 "The extent of deformation depends on the material."}]}

    original = [
        {"id": "c1", "statement": "A force can change a structure's shape.", "passage_id": "1"},
        {"id": "c2", "statement": "The force direction affects the direction of change.", "passage_id": "1"},
        {"id": "c3", "statement": "Deformation depends on the material and is always reversible.", "passage_id": "1"},
    ]
    corrected = original[:2] + [original[2] | {"statement": "Deformation depends on the material."}]
    gap = {"missing_mechanisms": [], "source_mismatch_reason": "The passage does not establish reversibility.",
           "evidence_sufficient_for_repair": True, "suggested_action": "Remove the recovery assertion from c3."}

    for replan_action in ("partial_fact_repair", "escalate_human"):
        root = tmp_path / replan_action
        stages, events = [], []

        def ask(stage, _prompt, context):
            stages.append(stage)
            if stage == "research_plan":
                return {"search_queries": ["structure deformation"]}
            if stage == "textbook_select":
                return {"candidate_ids": ["s"]}
            if stage == "source_relevance":
                return {"sources": [{"id": "s", "accepted": True}]}
            if stage == "fact_sheet":
                return {"claims": original}
            if stage == "research_replan":
                assert context["research_gap"] == gap
                return {"action": replan_action, "source_route": "TEXTBOOK"}
            if stage == "fact_sheet_in_place_repair":
                assert context["research_gap"] == gap
                assert context["previous_facts"]["claims"][2]["statement"] == original[2]["statement"]
                assert context["passed_ids"] == ["c1", "c2"]
                return {"claims": corrected}
            assert stage == "fact_review"
            assert not (root / "fact_sheet.json").exists()
            claims = context["facts"]["claims"]
            if claims[2]["statement"] == original[2]["statement"]:
                return {"decision": "REVISE", "passed_ids": ["c1", "c2"], "research_gap": gap}
            assert claims[2]["statement"] == corrected[2]["statement"]
            return {"decision": "PASS", "passed_ids": ["c1", "c2", "c3"]}

        facts = freeze_facts(root, {"request": "Explain how a force deforms a structure."}, ask,
                             lambda *row: events.append(row), Retriever())
        rounds = load(root / "research_rounds.json")
        assert stages[-3:] == ["fact_review", "fact_sheet_in_place_repair", "fact_review"]
        assert rounds[1]["action"] == "partial_fact_repair" and rounds[1]["reviewed"]
        assert rounds[1]["attempts"] == []
        assert facts["verified"] and facts["review"]["passed_ids"] == ["c1", "c2", "c3"]
        assert facts["claims"][:2] == load(root / "fact_sheet_round_0.json")["facts"]["claims"][:2]
        assert "research_replan" not in stages
        assert any(event[:2] == ("fact_sheet_in_place_repair", "SELECTED") for event in events)


def test_exhausted_search_can_redraft_to_request_and_must_pass_review(tmp_path):
    from biology_expert.workflows.artifacts import save

    source = {"evidence_id": "s", "url": "https://example.org/s", "title": "Structure",
              "passages": [{"location": "body", "text": "Both structures have smooth surfaces."}]}
    gap = {"missing_mechanisms": ["cause of surface smoothness"], "evidence_sufficient_for_repair": False}
    for verdict in ("PASS", "REVISE"):
        root = tmp_path / verdict
        root.mkdir()
        save(root / "evidence.json", [source])
        save(root / "research_rounds.json", [{"action": "rewrite_query", "source_route": "EUROPE_PMC",
             "filters": [{"accepted": True, "evidence_id": "s"}], "research_gap": gap}] * 3)
        save(root / "fact_sheet_round_2.json", {"facts": {"claims": [{"id": "old"}]},
             "passages": {"7": {"evidence_id": "s", "passage": source["passages"][0]}}})
        stages = []

        def ask(stage, prompt, ctx):
            stages.append(stage)
            if stage == "fact_sheet":
                assert list(ctx["passages"]) == ["7"]
                return {"claims": [{"id": "c1", "statement": "Both surfaces are smooth.", "passage_id": "7"}]}
            assert stage == "fact_review"
            return {"decision": verdict, "passed_ids": ["c1"] if verdict == "PASS" else [],
                    "research_gap": gap}

        import pytest
        if verdict == "PASS":
            assert freeze_facts(root, {"request": "Compare the surfaces."}, ask, lambda *args: None)["verified"]
        else:
            with pytest.raises(ValueError, match="No independently verified"):
                freeze_facts(root, {"request": "Compare the surfaces."}, ask, lambda *args: None)
            assert not (root / "fact_sheet.json").exists()
        assert stages == ["fact_sheet", "fact_review"]


def test_coverage_can_use_semantics_only_with_a_bound_quote():
    from biology_expert.retrieval.sources import _check_request_coverage

    draft = {"learning_objectives": ["Compare appearance"], "claims": [
        {"id": "c", "statement": "The coat turns white.", "support": "The coat turns white in winter."}]}
    for quote, expected in [("coat turns white", "PASS"), ("coat turns green", "REVISE")]:
        def ask(stage, prompt, context):
            assert stage == "coverage_review" and context["terms"] == ["appearance"]
            return {"supported": [{"term": "appearance", "claim_id": "c", "quote": quote}]}
        assert _check_request_coverage({"decision": "PASS"}, draft, "Compare appearance",
                                       lambda *args: None, 0, ask)["decision"] == expected


def test_transient_search_timeout_is_distinct_from_empty_results():
    from biology_expert.retrieval.sources import _timed_out_search

    timeouts = [{"error": "ReadTimeout"}, {"error": "TimeoutError", "reason": "time budget exhausted"}]
    assert _timed_out_search(timeouts)
    assert not _timed_out_search([])
    assert not _timed_out_search(timeouts + [{"reason": "no relevant passages"}])
