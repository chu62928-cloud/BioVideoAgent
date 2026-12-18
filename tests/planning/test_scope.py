import re
from pathlib import Path

import pytest

from biovideoagent.planning.guidance import DIAGRAM
from biovideoagent.planning.constraints import PlanStructureError
from biovideoagent.agents.planner import plan
from biovideoagent.retrieval.textbook_figures import rank_figures
from biovideoagent.retrieval.sources import freeze_facts
from biovideoagent.workflows.artifacts import load


def test_plan_accepts_request_duration_range_and_normalizes_overlong_scene_with_states():
    request = "Explain kinesin stepping (18–24 seconds)."
    for authored, expected in [
        ([5, 5, 6, 6], [5, 5, 6, 6]),
        ([5, 6, 6, 6], [5, 6, 6, 6]),
        ([5, 5, 6, 8], [5, 5, 6, 6]),
        ([3, 3, 3, 8], [4, 4, 4, 6]),
        ([6, 6], None),
    ]:
        def ask(stage, prompt, context):
            if stage == "lesson_archetype":
                return {"archetype": "flow_chain"}
            if stage == "scene_plan":
                return {"entity_style_guide": [{"entity": "Motor", "color": "#AABBCC", "geometry": "Two lobes"}],
                        "scenes": [{"title": "Stepping", "design": "A two-headed motor advances along a track.",
                                    "duration": duration, "archetype": "flow_chain", "modality_route": DIAGRAM,
                                    "observable_contract": {"claim_ids": ["c1"], "initial_state": "Track-bound motor",
                                        "visible_action": "A head advances", "end_state": "Both heads attach",
                                        "forbidden_errors": ["Floating motor"]},
                                    "states": [{"state_id": "s1", "start": 0, "end": duration / 2,
                                                "condition_label": "Bound", "visual_state": "Track-bound motor"},
                                               {"state_id": "s2", "start": duration / 2, "end": duration,
                                                "condition_label": "Advanced", "visual_state": "Both heads attach"}],
                                    "captions": [{"state_id": "s2", "text": "Motor advances", "start": duration / 2,
                                                  "end": duration}]}
                                   for duration in authored]}
            assert stage == "scene_plan_review"
            return {"decision": "PASS", "blocker_issues": []}

        task = {"request": request, "duration": 24, "backend": "auto", "scene_max_duration": 6}
        if expected is None:
            with pytest.raises(PlanStructureError, match=r"at most 12.*18"):
                plan(task, {"claims": [{"id": "c1"}]}, ask)
            continue
        board = plan(task, {"claims": [{"id": "c1"}]}, ask)
        assert [scene["duration"] for scene in board["scenes"]] == expected
        for scene in board["scenes"]:
            first, second = scene["states"]
            assert first["start"] == 0 and first["end"] == second["start"] == scene["duration"] / 2
            assert second["end"] == scene["captions"][0]["end"] == scene["duration"]
            assert scene["captions"][0]["start"] == second["start"]
        assert any(item["field"] == "duration" for item in board["normalizations"]) == (authored != expected)


def test_fact_review_deterministic_gate_catches_ungrounded_requested_mechanism(tmp_path):
    class Retriever:
        def textbook_candidates(self, queries, *, excluded):
            return [{"id": str(i), "canonical_url": f"https://example.org/{i}"}
                    for i in range(3) if f"https://example.org/{i}" not in excluded], []

        def fetch(self, url, _):
            passage = ("Membrane carriers mediate reuptake and return the released signal to its original compartment."
                       if not url.endswith("/2") else
                       "An exocytotic event releases the signal by membrane fusion. Excess stress can lyse the carrier.")
            return {"evidence_id": url, "url": url, "title": "Mechanisms", "passages": [
                {"location": "body", "text": passage}]}

    def ask(stage, prompt, context):
        if stage == "research_plan":
            return {"search_queries": ["membrane mechanisms"]}
        if stage == "textbook_select":
            return {"candidate_ids": ["0", "1", "2"][:2] if not context["research_gap"] else ["2"]}
        if stage == "source_relevance":
            return {"sources": [{"id": key, "accepted": True} for key in context["sources"]]}
        if stage == "research_replan":
            assert context["research_gap"]["missing_mechanisms"] == ["exocytosis", "lysis"]
            assert context["research_gap"]["evidence_sufficient_for_repair"] is False
            return {"action": "rewrite_query", "source_route": "TEXTBOOK", "search_queries": ["membrane fusion"]}
        if stage == "fact_sheet":
            support = next((key for key, row in context["passages"].items()
                            if "exocytotic" in row["text"]), "1")
            return {"claims": [{"id": f"c{i}", "statement": "The signal moves.", "passage_id": support if i == 3 else "1"}
                               for i in range(1, 4)],
                    "learning_objectives": ["Describe exocytosis, reuptake and lysis."]}
        if stage == "coverage_review":
            return {"supported": [{"term": term, "claim_id": row["id"], "quote": row["support"]}
                    for term in context["terms"] for row in context["claims"]
                    if ("exocytotic" if term == "exocytosis" else "lyse") in row["support"]]}
        assert stage == "fact_review"
        return {"decision": "PASS", "passed_ids": ["c1", "c2", "c3"]}

    facts = freeze_facts(tmp_path, {"request": "Explain exocytosis, reuptake and lysis."},
                         ask, lambda *row: None, Retriever())
    rounds = load(tmp_path / "research_rounds.json")
    assert rounds[0]["review"]["decision"] == "REVISE"
    assert rounds[1]["action"] == "rewrite_query" and facts["verified"]


def test_textbook_figure_ranking_penalizes_optional_background_and_forbidden_figures():
    request = "Explain epithelial reabsorption and relate it to the whole organ."
    facts = {"claims": [{"statement": "Epithelial reabsorption returns filtered nutrients."}],
             "allowed_simplifications": ["Optional background: hormonal regulation and endocrine feedback."],
             "forbidden_outcomes": ["Inflammation and scarring"]}
    captions = ["Microscopic cell anatomy during epithelial reabsorption of filtered nutrients",
                "Microscopic epithelial hormonal regulation and endocrine feedback",
                "Whole organ anatomy shows the region of nutrient reabsorption",
                "Whole organ inflammation and scarring"]
    figures = [{"figure_id": str(i), "caption": caption, "alt_text": caption}
               for i, caption in enumerate(captions)]
    assert rank_figures(figures, request, facts) == [figures[0], figures[2]]
    assert rank_figures(figures[1:], request, facts) == [figures[2]]


def test_no_topic_hardcoding_in_prompts_and_code():
    source = Path(__file__).resolve().parents[2] / "src/biovideoagent"
    banned = re.compile(r"\b(?:plant cells?|osmosis|plasmolysis|wilting|transpiration|xylem|conifers?|"
                        r"erythrocytes?|kinesin stepping|exocytosis|epithelial reabsorption)\b", re.I)
    assert not [path for path in source.rglob("*.py") if banned.search(path.read_text(encoding="utf-8"))]
