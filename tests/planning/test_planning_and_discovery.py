import json

from biovideoagent.planning.guidance import DIAGRAM, GENERATIVE
from biovideoagent.agents.planner import plan
from biovideoagent.planning.validation import validate_plan
from biovideoagent.retrieval.textbook_discovery import OpenStaxCatalog, rank_chapters
from biovideoagent.retrieval.sources import freeze_facts


TASK = {"request": "Explain filament sliding and show natural limb flexion.", "duration": 24,
        "backend": "auto", "scene_max_duration": 6, "require_mixed": True}
FACTS = {"claims": [{"id": "C", "statement": "Filament sliding shortens fibers and bends the limb."}]}


def proposal(marker, durations=(6, 6, 6, 6)):
    return {"entity_style_guide": [{"entity": "Fiber", "geometry": "Parallel lines", "color": "#E2E8F0"}],
            "scenes": [{"title": marker, "design": "One visible change", "duration": seconds,
                        "archetype": "natural_motion" if index == len(durations)-1 else "flow_chain", "modality_route": GENERATIVE if index == len(durations)-1 else DIAGRAM,
                        "observable_contract": {"claim_ids": ["C"], "initial_state": "At rest",
                                                **({"transition": {"kind": "view_change", "allowed_change": "Change scale", "cue": "Switch the view"}} if index == len(durations)-1 else {}),
                                                "visible_action": "Shortens", "end_state": "Shortened",
                                                "forbidden_errors": ["Reverse motion"]},
                        "states": [{"state_id": "s", "start": 0, "end": seconds, "condition_label": "Contraction"}],
                        "captions": [{"text": "Contraction", "state_id": "s"}]}
                       for index, seconds in enumerate(durations)]}


def test_scene_plan_review_is_stateless_across_revisions():
    reviews = []
    markers = ["Draft A", "Draft B", "Draft C"]

    def ask(purpose, prompt, context):
        index = len(reviews)
        if purpose == "scene_plan":
            if index:
                assert context["previous_proposal"]["scenes"][0]["title"] == markers[index-1]
                assert context["feedback"]["issues"] == [f"Fix {markers[index-1]}"]
            if index == 2:
                assert "Draft A" not in json.dumps(context)
            return proposal(markers[index])
        assert context["mixed_observation"] is False
        assert set(context) == {"selected_route", "required_capabilities", "mixed_observation", "capability_manifest", "task", "fact_sheet", "current_proposal", "current_generative_scenes",
                                "max_generative_scenes", "remaining_generative_slots", "visual_limits"}
        assert set(context["visual_limits"]) == {"flow_chain", "natural_motion"}
        assert context["remaining_generative_slots"] == (
            context["max_generative_scenes"] - context["current_generative_scenes"])
        assert context["current_proposal"]["scenes"][0]["title"] == markers[index]
        assert all(marker not in json.dumps(context) for marker in markers[:index])
        reviews.append(len(prompt) + len(json.dumps(context)))
        return {"decision": "PASS" if index == 2 else "REVISE", "issues": [f"Fix {markers[index]}"]}

    assert plan(TASK, FACTS, ask)["review"]["decision"] == "PASS"
    assert len(set(reviews)) == 1


def test_scene_plan_flexible_slots_and_no_deferred_shot_evasion():
    for durations in [(6, 6, 6, 6), (4, 5, 5, 5, 5)]:
        result = validate_plan(proposal("Motion", durations), FACTS, 24, scene_max_duration=6)
        assert [s["duration"] for s in result["scenes"]] == list(durations)
    reviews = []
    def ask(purpose, prompt, context):
        assert "reserved for a separate shot" in prompt
        if purpose == "scene_plan":
            assert "merge neighboring microscopic" in prompt
            assert context["timing"]["allowed_scene_counts"] == [4, 5]
            draft = proposal("Motion", (4, 5, 5, 5, 5) if context["feedback"] else (6, 6, 6, 6))
            if not context["feedback"]:
                draft["scenes"][-1].update(design="reserved for a separate shot", modality_route=DIAGRAM, archetype="unsupported")
            else:
                assert context["feedback"]["kind"] == "structure"
            return draft
        reviews.append(context["current_proposal"])
        if reviews[-1]["scenes"][-1]["modality_route"] == DIAGRAM:
            return {"decision": "REVISE", "issues": ["Allocate the macro action within this storyboard."]}
        return {"decision": "PASS"}
    assert len(plan(TASK, FACTS, ask)["scenes"]) == 5


def test_openstax_toc_parent_chapter_and_stopword_ranking(tmp_path, monkeypatch):
    monkeypatch.setenv("BIOVIDEO_TOC_CACHE", str(tmp_path / "toc.json"))
    topics = ["Passive Transport", "Enzyme Catalysis", "Synaptic Transmission", "Cellular Respiration"]
    units = [{"title": "Mechanisms", "contents": [
        {"title": topic, "contents": [{"title": "Mechanism overview", "slug": f"core-{i}"}]}
        for i, topic in enumerate(topics)]}]
    units.extend({"title": "How Causes Build Movement", "slug": f"unrelated-{i}"} for i in range(8))
    payload = {"content": {"book": {"tree": {"title": "Book", "contents": units}}}}
    from types import SimpleNamespace
    catalog = OpenStaxCatalog(tmp_path, lambda _: SimpleNamespace(
        text="<script>" + json.dumps(payload) + "</script>"), books={"test": "Book"})
    rows, errors = catalog.discover()
    assert not errors
    for index, topic in enumerate(topics):
        query = f"Explain how {topic} causes movement and builds a response in high school biology"
        ranked = rank_chapters(rows, [query], limit=5)
        assert ranked[0]["canonical_url"].endswith(f"/core-{index}")
        assert ranked[0]["parent_chapter_title"] == topic
        assert "Mechanisms" in ranked[0]["toc_ancestors"]


def test_research_skips_unreachable_private_network_tier_without_burning_replan(tmp_path):
    calls, events = [], []
    class Retriever:
        def textbook_candidates(self, *_args, **_kwargs):
            return [], [{"reason": "No matching chapter"}]

        def encyclopedia_candidates(self, queries):
            calls.append("wiki")
            return [], [{"reason": "ValueError: Private network source rejected"} for _ in queries]

        def retrieve(self, *_args, **_kwargs):
            calls.append("literature")
            if calls.count("literature") == 1:
                return {"evidence": [], "failures": [{"reason": "No results"}]}
            return {"evidence": [{"evidence_id": "E", "url": "https://example.org/article", "title": "Mechanism",
                                  "passages": [{"location": "body", "text": "This source describes the biological process and explains the cause of each visible structural change."}]}],
                    "failures": []}

    def ask(purpose, prompt, context):
        if purpose == "research_plan":
            return {"search_queries": ["biological process"]}
        if purpose == "research_replan":
            calls.append(purpose)
            if calls.count(purpose) == 1:
                return {"action": "switch_source_tier", "source_route": "WIKIPEDIA",
                        "search_queries": ["visible structural change"]}
            assert context["unreachable_tiers"] == ["WIKIPEDIA"]
            return {"action": "rewrite_query", "source_route": "EUROPE_PMC",
                    "search_queries": ["structural change mechanism"]}
        if purpose == "source_relevance":
            return {"sources": [{"id": "E", "accepted": True, "reason": "Relevant"}]}
        if purpose == "fact_sheet":
            return {"claims": [{"id": str(i), "statement": f"Claim {i}", "passage_id": "1"} for i in range(3)]}
        return {"decision": "PASS", "passed_ids": ["0", "1", "2"]}

    assert freeze_facts(tmp_path, {"request": "Explain a biological process"}, ask,
                        lambda *row: events.append(row), Retriever(), enable_wikipedia=True)["verified"]
    assert calls == ["research_replan", "wiki", "literature", "research_replan", "literature"]
    blocked, = [row[2] for row in events if row[1] == "UNREACHABLE_TIER"]
    assert blocked["round"] == 1 and blocked["tier"] == "WIKIPEDIA"
    rounds = json.loads((tmp_path / "research_rounds.json").read_text())
    assert rounds[1]["source_route"] == "EUROPE_PMC"
    assert rounds[1]["unreachable_tiers"] == ["WIKIPEDIA"]
