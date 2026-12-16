import json
import shutil

import pytest
from PIL import Image

from biology_expert.rendering.media import probe
from biology_expert.rendering.diagram_renderer import validate_manim
from biology_expert.rendering.overlay_composer import (OverlayComposer, animated_keyframe, encode_args,
                                             ffmpeg, layout_report, measure_layout)
from biology_expert.workflows.lesson import LessonRun, repair_route
from biology_expert.agents.reviewer import l0_check, media_metrics, sample_sheet
from biology_expert.planning.guidance import DIAGRAM, GENERATIVE
from biology_expert.planning.validation import validate_plan
from biology_expert.models.gateway import BudgetExhausted, CallLedger
from biology_expert.retrieval.sources import freeze_facts
from biology_expert.workflows.artifacts import RunState, advance_working, load, save
from biology_expert.planning.visual_spec import CLEAN_VISUAL, VisualSpecCompiler, visual_prompt
from biology_expert.renderers.wan_visual_engine import WanVisualEngine


def scene(route=GENERATIVE, claim="C1"):
    return {"scene_id": "scene_01", "duration": 6, "title": "A short lesson",
            "captions": [{"text": "First", "start": 0, "end": 3},
                         {"text": "Second", "start": 3, "end": 6}],
            "design": "Geometry changes", "archetype": ("unsupported" if (route) == "PROGRAMMATIC_DIAGRAM" else None), "unsupported_reason": "Fixture requires custom geometry", "modality_route": route,
            "states": [{"state_id": "s1", "start": 0, "end": 6,
                        "condition_label": "Initial appearance", "visual_state": "before"}],
            "observable_contract": {"claim_ids": [claim], "initial_state": "before",
                                   "visible_action": "shape changes", "end_state": "after",
                                   "forbidden_errors": ["different object"]}}


def test_claim_bound_multiscene_plan():
    facts = {"claims": [{"id": "C1"}, {"id": "C2"}]}
    scenes = [scene(), scene(DIAGRAM, "C2"), scene()]
    guide = [{"entity": "shape", "geometry": "circle", "color": "#FFFFFF"}]
    plan = validate_plan({"entity_style_guide": guide, "scenes": scenes}, facts, 18)
    assert [(s["scene_id"], s["start"], s["end"]) for s in plan["scenes"]] == [
        ("scene_01", 0, 6), ("scene_02", 6, 12), ("scene_03", 12, 18)]
    with pytest.raises(ValueError, match="Manim backend"):
        validate_plan({"entity_style_guide": guide, "scenes": scenes}, facts, 18, "manim")
    with pytest.raises(ValueError, match="unknown claims"):
        validate_plan({"entity_style_guide": guide, "scenes": [scene(claim="C0"), *scenes[1:]]}, facts, 18)


def test_working_candidate_can_advance_before_release(tmp_path):
    before = {"checks": {"A": True, "B": False, "C": False}}
    after = {"checks": {"A": True, "B": True, "C": False}}
    assert advance_working(before, after, "B")
    assert not advance_working(before, {"checks": {"B": True}}, "B")
    state = RunState(tmp_path)
    state.commit("scene_01", before)
    state.commit("scene_01", after)
    assert load(tmp_path / "checkpoint.json")["scenes"]["scene_01"] == after
    timeline = (tmp_path / "trajectory.jsonl").read_text().splitlines()
    assert len(timeline) == 2
    assert all(json.loads(row)["scene_id"] == "scene_01" for row in timeline)


def test_vis_spec_is_revised_before_any_visual_requests(tmp_path):
    calls = []
    def ask(purpose, _, context):
        calls.append(purpose)
        if purpose == "visual_spec":
            return {"entity_morphology": "one revised shape" if "previous_attempt" in context else "one shape",
                    "single_motion_action": "one stretch",
                    "camera_and_lighting": "locked", "negative_constraints": ["no duplicates"],
                    "no_text_constraint": True}
        return {"decision": "PASS" if "previous_attempt" in context else "REVISE"}
    spec = VisualSpecCompiler(ask).compile(tmp_path, scene(), {"claims": [{"id": "C1"}]})
    assert calls == ["visual_spec", "visual_preflight", "visual_spec", "visual_preflight"]
    assert CLEAN_VISUAL in visual_prompt(spec, True)
    assert "one stretch" not in visual_prompt(spec, False)
    VisualSpecCompiler(ask).compile(tmp_path, scene(), {"claims": [{"id": "C1"}]})
    assert len(calls) == 4


def test_textbook_gap_needs_new_passages(tmp_path):
    def evidence(id):
        return {"url": f"https://openstax.org/{id}", "title": id, "evidence_id": id,
                "content_sha256": id, "passages": [{"location": "p1",
                "text": f"{id} source describes the complete material for the visual task and each distinct biological observation."}]}
    first, second = evidence("first"), evidence("second")
    class Retriever:
        def textbook_candidates(self, queries, *, excluded=()):
            row = second if excluded else first
            return [{"id": row["evidence_id"], "canonical_url": row["url"]}], []
        def fetch(self, url, _):
            return first if url.endswith("first") else second
        def retrieve(self, *_, excluded=()):
            return {"evidence": [first], "failures": []}
    calls = []
    def ask(kind, _, ctx):
        calls.append(kind)
        if kind == "research_plan":
            return {"candidate_urls": [first["url"]],
                    "search_queries": ["visual task"]}
        if kind == "research_replan":
            route = "EUROPE_PMC" if ctx["source_route"] == "TEXTBOOK" else "TEXTBOOK"
            return {"action": "switch_source_tier", "source_route": route,
                    "candidate_urls": [second["url"]], "search_queries": ["visual task"]}
        if kind == "textbook_select":
            return {"candidate_ids": [row["id"] for row in ctx["candidates"]]}
        if kind == "source_relevance":
            return {"sources": [{"id": key, "accepted": True, "reason": "Relevant body"}
                                for key in ctx["sources"]]}
        if kind == "fact_sheet":
            return {"claims": [{"id": str(i), "statement": f"claim {i}", "passage_id": "1"}
                               for i in range(3)]}
        return {"decision": "PASS" if calls.count("fact_review") == 2 else "REVISE",
                "passed_ids": ["0", "1", "2"], "blocking_reason": "missing support"}
    facts = freeze_facts(tmp_path, {"request": "visual task"}, ask, lambda *_: None, Retriever())
    assert facts["verified"] and calls.count("fact_review") == 2
    assert [row["source_route"] for row in load(tmp_path / "research_rounds.json")] == [
        "TEXTBOOK", "EUROPE_PMC", "TEXTBOOK"]
    rounds = load(tmp_path / "research_rounds.json")
    assert [row["reviewed"] for row in rounds] == [True, False, True]
    assert rounds[0]["passages_sha256"] != rounds[2]["passages_sha256"]


def test_budget_persists_per_scene_and_per_task(tmp_path):
    def send(_):
        return {}, None, {}
    ledger = CallLedger(tmp_path)
    for _ in range(2):
        ledger.call("wan_i2v", "submit", "scene_01", {}, send)
    ledger = CallLedger(tmp_path)
    with pytest.raises(BudgetExhausted):
        ledger.call("wan_i2v", "submit", "scene_01", {}, send)
    ledger.call("wan_i2v", "submit", "scene_02", {}, send)
    ledger.call("wan_i2v", "submit", "scene_03", {}, send)
    with pytest.raises(BudgetExhausted):
        ledger.call("wan_i2v", "submit", "scene_04", {}, send)
    assert ledger.summary()["wan_i2v"]["calls"] == 4


def test_wan_requires_a_bound_approved_frame(tmp_path):
    path = tmp_path / "keyframe.png"
    path.write_bytes(b"offline fixture")
    engine = WanVisualEngine(CallLedger(tmp_path))
    with pytest.raises(ValueError, match="approved keyframe"):
        engine.motion(scene(), {}, path, {"passed": True, "keyframe_sha256": "other"}, tmp_path)
    assert engine.ledger.rows == []


def test_routes_and_manim_gate():
    assert repair_route("LAYOUT", scene()) == "overlay"
    assert repair_route("MOTION", scene()) == "visual_spec"
    assert repair_route("MOTION", scene(DIAGRAM)) == "manim"
    assert repair_route("EVIDENCE", scene()) == "research"
    code = "from manim import *\nclass Diagram(Scene):\n def construct(self):\n"
    assert validate_manim(code + "  self.play(Create(Circle()))") == "Diagram"
    with pytest.raises(ValueError, match="Unsupported Manim"):
        validate_manim(code + "  self.camera.background_color = " + repr("#101820"))
    with pytest.raises(ValueError, match="Unsupported Manim"):
        validate_manim(code + "  Circle().background_color = " + repr("#101820"))
    for bad in ("Polygon().get_area()", "self.add(Flash())", "Text('stray label')"):
        with pytest.raises(ValueError, match="Unsupported Manim"):
            validate_manim(code + "  " + bad)


def test_overlay_geometry_and_label_lifetime():
    placed = measure_layout(scene() | {"states": []})
    assert not placed["unplaced"]
    assert placed["overlap_count"] == placed["out_of_bounds_count"] == 0
    first, second = placed["elements"][1:]
    assert first["box"][1] < second["box"][3] and second["box"][1] < first["box"][3]
    assert layout_report([first, first])["overlap_count"] == 1
    assert layout_report([first | {"box": [0, 0, 100, 100]}])["out_of_bounds_count"] == 1
    assert measure_layout(scene() | {"title": "W" * 1000})["unplaced"]


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg missing")
def test_motion_jump_fallback_and_contact_sheet(tmp_path):
    still = tmp_path / "still.mp4"
    jump = tmp_path / "jump.mp4"
    ffmpeg("-y", "-f", "lavfi", "-i", "color=black:s=1280x720:d=6",
           *encode_args(), still)
    assert media_metrics(still)["motion_score"] == 0
    ffmpeg("-y", "-f", "lavfi", "-i", "color=black:s=1280x720:d=3",
           "-f", "lavfi", "-i", "color=white:s=1280x720:d=3",
           "-filter_complex", "[0:v][1:v]concat", *encode_args(), jump)
    assert media_metrics(jump)["jump_times"]
    frame = tmp_path / "keyframe.png"
    from PIL import ImageDraw
    image = Image.new("RGB", (1280, 720), "#080d15")
    ImageDraw.Draw(image).ellipse((300, 160, 950, 550), fill="#e64540")
    image.save(frame)
    raw = animated_keyframe(frame, tmp_path / "fallback.mp4", 6)
    target, report = OverlayComposer().compose(scene(), raw, 6, tmp_path)
    result = l0_check(target, raw, 6, report)
    assert result["passed"], result
    assert probe(target)["duration"] == 6
    with Image.open(sample_sheet(target, scene(), tmp_path / "sheet.jpg")) as sheet:
        assert sheet.size == (960, 604)


def test_resume_does_not_return_old_failed_result(tmp_path, monkeypatch):
    save(tmp_path / "result.json", {"task_state": "RESUMABLE", "failure": "old"})
    def observed(*args):
        raise ValueError("fresh attempt reached")
    monkeypatch.setattr("biology_expert.workflows.lesson.Researcher.run", observed)
    result = LessonRun(tmp_path, {"budget": 30}).run()
    assert result["task_state"] == "RESUMABLE"
    assert result["failure"]["reason"] == "fresh attempt reached"

