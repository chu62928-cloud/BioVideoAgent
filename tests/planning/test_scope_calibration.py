import pytest

from biovideoagent.planning.guidance import DIAGRAM
from biovideoagent.agents.planner import plan
from biovideoagent.planning.validation import validate_plan
from biovideoagent.retrieval.textbook_discovery import rank_chapters
from biovideoagent.retrieval.sources import freeze_facts


TASK = {"request": "Show how a stimulus triggers contraction.", "duration": 18, "backend": "auto"}
FACTS = {"claims": [{"id": "c"}]}


def proposal():
    return {"entity_style_guide": [{"entity": "Fiber", "geometry": "Line", "color": "#FFFFFF"}],
            "scenes": [dict(title="Contraction", design="Fiber shortens", archetype="unsupported", unsupported_reason="Fixture requires custom geometry", modality_route=DIAGRAM,
                            duration=6, states=[dict(state_id="s", start=0, end=6, condition_label="Stimulus")],
                            captions=[dict(text="Shortens", state_id="s")],
                            observable_contract=dict(claim_ids=["c"], initial_state="Long fiber",
                                                     visible_action="Shortens", end_state="Short fiber",
                                                     forbidden_errors=["Reversed direction"]))
                       for _ in range(3)]}


def test_fact_sheet_prompt_anchors_scope_to_task_request(tmp_path):
    purposes = []
    class Retriever:
        def textbook_candidates(self, *args, **kwargs):
            return [{"id": "source", "canonical_url": "https://example.org/source"}], []
        def fetch(self, url, _):
            return {"evidence_id": "source", "url": url, "title": "Mechanism",
                    "passages": [{"location": "p1", "text":
                                  "A stimulus triggers contraction, and the same source also describes the optional reverse process in a separate section."}]}

    def ask(purpose, prompt, context):
        purposes.append(purpose)
        if purpose == "research_plan":
            return {"search_queries": ["stimulus contraction"]}
        if purpose == "textbook_select":
            return {"candidate_ids": ["source"]}
        if purpose == "source_relevance":
            return {"sources": [{"id": "source", "accepted": True}]}
        assert purpose in {"fact_sheet", "fact_review"}
        for phrase in ("task.request", "reverse process", "learning_objectives", "claims"):
            assert phrase in prompt
        assert context["task"]["request"] == TASK["request"]
        if purpose == "fact_sheet":
            return {"claims": [{"id": str(i), "statement": f"Claim {i}", "passage_id": "1"} for i in range(3)]}
        return {"decision": "PASS", "passed_ids": ["0", "1", "2"]}

    assert freeze_facts(tmp_path, TASK, ask, lambda *_: None, Retriever())["verified"]
    assert purposes[-2:] == ["fact_sheet", "fact_review"]


def test_scene_plan_review_blocker_vs_minor_grading():
    audits = iter([
        {"decision": "PASS", "blocker_issues": ["Incorrect direction"], "minor_notes": ["Optional transition"]},
        {"decision": "REVISE", "issues": ["Premature result"]},
        {"decision": "REVISE", "blocker_issues": [], "minor_notes": ["Acceptable simplification"]},
    ])
    feedback, events = [], []
    def ask(purpose, prompt, context):
        if purpose == "lesson_archetype":
            return {"archetype": None}
        if purpose == "scene_plan":
            feedback.append(context["feedback"])
            assert "Optional transition" not in str(context)
            draft = proposal()
            for shot in draft["scenes"]:
                shot["archetype"] = "flow_chain"
                shot.pop("unsupported_reason")
            return draft
        assert set(context) == {"selected_route", "required_capabilities", "mixed_observation", "capability_manifest", "task", "fact_sheet", "current_proposal", "current_generative_scenes",
                                "max_generative_scenes", "remaining_generative_slots", "visual_limits"}
        assert isinstance(context["visual_limits"], dict)
        assert context["remaining_generative_slots"] == (
            context["max_generative_scenes"] - context["current_generative_scenes"])
        return next(audits)

    result = plan(TASK, FACTS, ask, lambda *row: events.append(row))
    assert [item["issues"] for item in feedback[1:]] == [["Incorrect direction"], ["Premature result"]]
    assert result["review"]["decision"] == "PASS"
    assert result["review"]["minor_notes"] == ["Acceptable simplification"]
    assert any(row[1] == "PASS" and row[2]["minor_notes"] for row in events)


@pytest.mark.parametrize("explicit", [False, True])
def test_validate_plan_splits_multi_captions_within_single_state(explicit):
    draft = proposal()
    for scene in draft["scenes"]:
        scene["captions"] = [{"text": text, "state_id": "s"} for text in ("Cause", "Effect")]
        if explicit:
            for caption in scene["captions"]:
                caption.update(start=0, end=6)
    checked = validate_plan(draft, FACTS, 18)
    for scene in checked["scenes"]:
        assert [(cue["text"], cue["start"], cue["end"]) for cue in scene["captions"]] == [
            ("Cause", 0, 3), ("Effect", 3, 6)]


@pytest.mark.parametrize("phrase, collision", [("cell wall", "abdominal wall"),
                                                  ("action potential", "potential energy")])
def test_openstax_toc_bigram_phrase_outranks_single_word_collision(phrase, collision):
    phrases = [collision, phrase] + [phrase.split()[0] + " overview"] * 10
    rows = [dict(chapter_title=title, canonical_url=f"https://example.org/x{i:02}") for i, title in enumerate(phrases)]
    assert rank_chapters(rows, [phrase])[0] == rows[1]
    rows[0]["chapter_title"] = f"{phrase.split()[1]} {phrase.split()[0]}"
    assert rank_chapters(rows, [phrase])[0] == rows[1]


def test_storyboard_preserves_optional_diagram_label_timing():
    board = proposal()
    board["scenes"][0].update(diagram_labels=["Product"],
                              events=[{"kind":"label","text":"Product","state_id":"s"}])
    validated = validate_plan(board, FACTS, 18, "auto")
    assert validated["scenes"][0]["events"] == board["scenes"][0]["events"]
    board["scenes"][0]["events"][0]["state_id"] = "missing"
    with pytest.raises(ValueError, match=r"events\[0\]\.state_id"):
        validate_plan(board, FACTS, 18, "auto")
