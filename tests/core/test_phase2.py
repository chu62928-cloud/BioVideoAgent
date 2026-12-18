"""Phase 2 checks use fake model/retriever responses and real layout timing."""
from pathlib import Path

import pytest

from biovideoagent.rendering.diagram_renderer import diagram_prompt, render_error, unwrap_code_fence, validate_manim
from biovideoagent.rendering.overlay_composer import measure_layout
from biovideoagent.planning.guidance import DIAGRAM_CLARITY
from biovideoagent.agents.planner import plan
from biovideoagent.planning.validation import validate_plan
from biovideoagent.retrieval.sources import freeze_facts
from biovideoagent.models.gateway import decode_diagram_response
from biovideoagent.workflows.artifacts import load
from biovideoagent.planning.visual_spec import PREFLIGHT_TEMPLATES, VisualSpecCompiler

STYLE = [{"entity": "shape", "geometry": "circle", "color": "#FFFFFF"}]
FACTS = {"claims": [{"id": "C1", "statement": "An entity moves during the process."}]}
SCENE = {"scene_id": "scene_01", "duration": 6, "title": "State transition",
         "design": "Show the direction of transfer.",
         "archetype": "unsupported", "unsupported_reason": "Fixture requires custom geometry", "modality_route": "PROGRAMMATIC_DIAGRAM", "route_reason": "Clear explicit stages",
         "observable_contract": {"claim_ids": ["C1"], "initial_state": "Initial entity position",
             "visible_action": "The entity moves from left to right", "end_state": "Entity is on the right",
             "forbidden_errors": ["Incorrect direction"]},
         "states": [
             {"state_id": "a", "start": 0, "end": 3, "condition_label": "Condition A", "visual_state": "Initial entity position"},
             {"state_id": "b", "start": 3, "end": 6, "condition_label": "Condition B", "visual_state": "Entity is on the right"},
         ],
         "captions": [{"text": "Before change", "start": 0, "end": 3, "state_id": "a"},
                      {"text": "After change", "start": 3, "end": 6, "state_id": "b"}]}


def test_motion_preflight_uses_only_the_motion_audit(tmp_path):
    def ask(purpose, prompt, context):
        if purpose == "visual_spec":
            return {"entity_morphology": "A stable shape", "single_motion_action": "Travel right to rest.",
                    "camera_and_lighting": "Fixed camera", "negative_constraints": ["stale labels"],
                    "no_text_constraint": True}
        assert prompt.startswith(PREFLIGHT_TEMPLATES["motion"])
        assert "MOTION SEQUENCE REVIEW" in prompt
        assert "Ignore motion" not in prompt
        assert "Movement and the final state are" in prompt
        assert "Travel right to rest" in context["actual_positive_prompt"]
        return {"decision": "PASS"}
    VisualSpecCompiler(ask).compile(tmp_path, SCENE, FACTS, phase="motion")
    assert load(tmp_path / "visual_spec_1.json")["passed"] is True


def test_shared_diagram_rules_and_no_seed_path():
    prompt = diagram_prompt()
    assert DIAGRAM_CLARITY in prompt
    assert all(phrase in prompt for phrase in ("Causal bridge", "one exact color", "Avoid ambiguous",
                                               "frame zero", "never show stale state labels"))
    from biovideoagent.workflows import lesson as lesson_module
    source = "\n".join(Path(m.__file__).read_text() for m in (lesson_module, lesson_module.diagrams, lesson_module.scene_review))
    assert "polish_seed" not in source and "diagram_template.py" not in source
    assert '"diagram_code"' in source


def test_state_interval_switch_is_exclusive_and_no_overlap():
    report = measure_layout(SCENE)
    assert report["overlap_count"] == report["out_of_bounds_count"] == 0
    assert not report["unplaced"]
    active = lambda at: [cue["text"] for cue in report["elements"]
                         if cue["zone"] == "condition" and cue["start"] <= at < cue["end"]]
    assert active(2.99) == ["Condition A"]
    assert active(3) == ["Condition B"]
    assert active(6) == []
    invalid = SCENE | {"captions": [{"text": "stale", "start": 0, "end": 4, "state_id": "a"}]}
    with pytest.raises(ValueError, match="beyond"):
        validate_plan({"entity_style_guide": STYLE, "scenes": [invalid, SCENE, SCENE]}, FACTS, 18, scene_max_duration=6)


def source(id, url, title, text, tier):
    return {"evidence_id": id, "url": url, "title": title, "content_sha256": id,
            "evidence_level": tier, "passages": [{"location": "paragraph_1", "text": text}]}


BOOK_URL = "https://openstax.org/books/biology-2e/pages/5-2-passive-transport"
BOOK = source("book", BOOK_URL, "Passive transport",
              "A textbook chapter presents osmosis across a selectively permeable membrane and explains the direction of water movement under different solute conditions.",
              "TEXTBOOK")
GRASS = source("grass", "https://europepmc.org/article/MED/11111111", "A drought transcriptome in turfgrass",
               "This study sequences transcripts from several grass varieties following irrigation withdrawal and records correlated gene expression patterns for breeding.",
               "ABSTRACT")
TASK = {"request": "Explain osmosis and the direction of water movement in high-school biology"}


def test_relevance_blocks_irrelevant_abstract_and_agent_switches_back(tmp_path):
    entries, calls = [], []
    class Retriever:
        def textbook_candidates(self, queries, *, excluded=()):
            if "selective membrane osmosis" in queries:
                return [{"id": "book", "canonical_url": BOOK_URL}], []
            return [], [{"reason": "No matching chapter"}]
        def fetch(self, url, _):
            assert url == BOOK_URL
            return BOOK
        def retrieve(self, _, proposal, *, excluded=()):
            assert len(proposal["search_queries"]) == 1
            assert proposal["search_queries"][0].startswith("osmosis drought ")
            return {"evidence": [GRASS], "failures": []}

    def ask(stage, _, ctx):
        calls.append(stage)
        if stage == "research_plan":
            return {"candidate_urls": [], "search_queries": ["osmosis"]}
        if stage == "research_replan":
            if ctx["source_route"] == "TEXTBOOK":
                assert ctx["research_gap"]["missing_mechanisms"]
                return {"action": "switch_source_tier", "source_route": "EUROPE_PMC",
                        "search_queries": ["osmosis drought"]}
            assert "transcriptome" in ctx["research_gap"]["source_mismatch_reason"].casefold()
            return {"action": "switch_source_tier", "source_route": "TEXTBOOK",
                    "candidate_urls": [BOOK_URL], "search_queries": ["selective membrane osmosis"]}
        if stage == "textbook_select":
            return {"candidate_ids": ["book"]}
        if stage == "source_relevance":
            return {"sources": [{"id": key, "accepted": row["evidence_id"] == "book",
                "reason": "Mechanism in textbook" if row["evidence_id"] == "book" else "Transcriptome only"}
                for key, row in ctx["sources"].items()]}
        if stage == "fact_sheet":
            assert all(passage["source_url"] == BOOK_URL for passage in ctx["passages"].values())
            return {"claims": [{"id": str(i), "statement": f"supported statement {i}", "passage_id": "1"}
                               for i in range(3)]}
        assert stage == "fact_review" and ctx["facts"]["claims"]
        return {"decision": "PASS", "passed_ids": ["0", "1", "2"]}

    facts = freeze_facts(tmp_path, TASK, ask, lambda *row: entries.append(row), Retriever())
    history = load(tmp_path / "research_rounds.json")
    assert facts["verified"] and [row["source_route"] for row in history] == [
        "TEXTBOOK", "EUROPE_PMC", "TEXTBOOK"]
    assert history[1]["filters"][0]["accepted"] is False
    assert history[1]["research_gap"]["missing_mechanisms"]
    assert calls.count("fact_sheet") == calls.count("fact_review") == 1
    assert calls.count("research_replan") == 2
    assert any(row[:2] == ("research_replan", "SELECTED") for row in entries)

def test_planner_contract_names_validation_limits():
    def ask(purpose, prompt, context):
        if purpose == "lesson_archetype":
            return {"archetype": "flow_chain"}
        if purpose == "scene_plan_review":
            return {"decision": "PASS"}
        assert "never produce more than three" in prompt
        assert "2–4 short diagram_labels" in prompt
        assert "condition_label of 1–48 characters" in prompt
        assert context["timing"]["allowed_scene_counts"] == [4, 5]
        return {"entity_style_guide": STYLE, "scenes": [SCENE | {"archetype": "flow_chain"}] * 4}
    result = plan({"request": "Show a state change.", "duration": 24, "scene_max_duration": 6, "backend": "auto"}, FACTS, ask)
    assert len(result["scenes"]) == 4

def test_code_transport_fence_does_not_change_python():
    code = "from manim import *\nclass Test(Scene):\n    def construct(self):\n        self.wait(1)\n"
    fences = chr(96) * 3
    repaired = unwrap_code_fence(fences + "python\n" + code + fences)
    assert repaired == code
    assert validate_manim(repaired) == "Test"
    assert unwrap_code_fence(code + fences) == code


def test_renderer_names_exact_label_error_in_feedback():
    code = "from manim import *\nclass Test(Scene):\n    def construct(self):\n        self.add(Text('Wrong'))\n"
    with pytest.raises(ValueError, match="Wrong.*Correct"):
        validate_manim(code, ["Correct"])
    assert "TEXT ALLOWLIST for this scene: ['Correct']" in diagram_prompt(["Correct"])

def test_diagram_response_recovers_only_transport_closers():
    raw = '{"code": "import math"}'
    assert decode_diagram_response(raw + "'}")["code"] == "import math"
    assert decode_diagram_response(raw + "</s>")["code"] == "import math"
    with pytest.raises(ValueError, match="trailing"):
        decode_diagram_response(raw + '{"code":"untrusted extra object"}')
    with pytest.raises(ValueError, match="complete"):
        decode_diagram_response('{"code":"truncated')

def test_renderer_preserves_specific_runtime_error():
    stderr = "header lower priority\n    │ call previous methods │\n\x1b[31mValueError: mismatched vectors\x1b[0m\n"
    assert render_error(stderr) == "ValueError: mismatched vectors"
