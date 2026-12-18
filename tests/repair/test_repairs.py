from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from biovideoagent.rendering.diagram_compiler import compile_diagram_ir_to_manim
from biovideoagent.rendering.diagram_ir import validate_diagram_ir
from biovideoagent.rendering.diagram_renderer import render_diagram
from biovideoagent.agents.reviewer import l0_check
from biovideoagent.retrieval.sources import _check_request_coverage, freeze_facts
from biovideoagent.workflows.artifacts import load


def render_and_check(ir):
    code = compile_diagram_ir_to_manim(ir, None, 4)
    output = Path(__file__).resolve().parents[2] / "outputs"
    output.mkdir(exist_ok=True)
    with TemporaryDirectory(prefix="ir-repair-", dir=output) as name:
        root = Path(name)
        root.chmod(0o755)
        movie = render_diagram(code, root, labels=[item["text"] for item in ir.get("callouts", [])],
                               scene={"duration": 4, "states": []})
        canvas = load(root / "render_canvas_l0.json")
        assert load(root / "probe_canvas_l0.json")["pass"]
        report = l0_check(movie, movie, 4, {"elements": []}, canvas)
        assert report["passed"], report


def transport():
    return {"archetype": "nested_compartments", "orientation": "vertical",
            "compartments": [{"id": f"layer_{n}", "label": label, "layer_order": n*3, "color": color,
                              "shape": "rounded_rect", "mechanical_mode": mode}
                             for n,label,color,mode in [(2,"Periplasm","#568BCC","scalable"),
                                                        (1,"Envelope","#99CBFC","rigid"),
                                                        (4,"Inner pool","#F18ED4","scalable"),
                                                        (3,"Inner boundary","#95F0AD","deformable")]],
            "particle_populations": [{"id": "m", "label": "Tracer", "count": 9, "host_id": "exterior",
                                      "shape": "circle", "color": "#FFE787", "permeant": False,
                                      "bound_to_host": False}],
            "events": [{"id": "transfer", "type": "flux", "species_id": "m", "from_host": "exterior",
                        "to_host": "layer_4", "count": 7, "start_frac": .08, "end_frac": .92}]}


def test_ir_normalizer_allows_multilayer_flux_and_repairs_harmless_schema_slips():
    ir = transport()
    clean = validate_diagram_ir(ir)
    assert "orientation" not in clean
    assert [row["layer_order"] for row in clean["compartments"]] == [1, 2, 3, 4]
    assert clean["events"][0]["cross_barrier"] == "layer_1"
    assert clean["particle_populations"][0]["permeant"] is True
    ir["events"][0]["end_frac"] = .07
    clean = validate_diagram_ir(ir)
    assert clean["events"][0]["end_frac"] == pytest.approx(.20)
    ir["events"][0]["end_frac"] = .92
    render_and_check(ir)
    ir["events"].append({"id": "bend", "type": "compartment_transform", "target_id": "layer_1",
                         "to_state": "shrunk", "start_frac": .4, "end_frac": .8})
    with pytest.raises(ValueError, match="rigid"):
        validate_diagram_ir(ir)


def test_compiler_handles_multi_callout_same_target_and_late_appear_frac_without_empty_interval():
    ir = transport()
    ir["callouts"] = [{"target_id": "layer_1", "text": "Outer envelope"},
                      {"target_id": "layer_1", "text": "Capsule", "appear_frac": .7},
                      {"target_id": "layer_4", "text": "Inner pool", "appear_frac": .95}]
    render_and_check(ir)


def test_research_coverage_accepts_plain_language_directional_synonyms():
    draft = {"learning_objectives": ["Explain calcium efflux"], "claims": [
        {"statement": "Calcium ions move out of the membrane compartment.",
         "support": "Calcium ions leave the cell through an open channel."}]}
    review = {"decision": "PASS"}
    assert _check_request_coverage(review, draft, "Explain calcium efflux", lambda *_: None, 0) == review
    draft["claims"][0]["support"] = "Calcium ions enter the compartment."
    assert _check_request_coverage(review, draft, "Explain calcium efflux", lambda *_: None, 0)["decision"] == "REVISE"


def test_research_performs_in_place_fact_repair_when_evidence_sufficient_before_switching_tier(tmp_path):
    class Retriever:
        def textbook_candidates(self, _, *, excluded):
            assert not excluded
            return [{"id": "s", "canonical_url": "https://example.org/transport"}], []

        def fetch(self, url, topic_id):
            return {"evidence_id": "s", "url": url, "title": "Transport",
                    "passages": [{"location": "body", "text": "The collecting duct reabsorbs water. "
                                  "Water moves into surrounding tissue. Channels permit water movement "
                                  "in response to the relevant gradient."}]}

    claims = [{"id": f"C{i}", "statement": text, "passage_id": "1"} for i, text in enumerate(
        ["The duct reabsorbs water.", "Water enters surrounding tissue.", "Channels permit water movement.",
         "A gradient influences water transport.", "Water transport always ceases instantly."], 1)]
    fixed = claims[:-1] + [claims[-1] | {"statement": "Channels permit movement in response to a gradient."}]
    calls, reviews = [], []
    def ask(stage, _, context):
        calls.append(stage)
        if stage == "research_plan":
            return {"search_queries": ["collecting duct water transport"]}
        if stage == "textbook_select":
            return {"candidate_ids": ["s"]}
        if stage == "source_relevance":
            return {"sources": [{"id": "s", "accepted": True}]}
        if stage == "fact_sheet":
            return {"claims": claims}
        if stage == "fact_sheet_in_place_repair":
            assert context["failed_ids"] == ["C5"]
            assert context["blocking_reason"]
            return {"claims": fixed}
        assert stage == "fact_review"
        reviews.append(context)
        if len(reviews) == 1:
            return {"decision": "REVISE", "passed_ids": ["C1","C2","C3","C4"],
                    "blocking_reason": "No support for instant cessation",
                    "research_gap": {"missing_mechanisms": [], "evidence_sufficient_for_repair": True}}
        return {"decision": "PASS", "passed_ids": [row["id"] for row in fixed]}

    result = freeze_facts(tmp_path, {"request": "Explain collecting duct water transport"}, ask,
                          lambda *_: None, Retriever())
    assert result["verified"] and calls[-3:] == ["fact_review", "fact_sheet_in_place_repair", "fact_review"]
    assert "research_replan" not in calls
    assert [row["source_route"] for row in load(tmp_path / "research_rounds.json")] == ["TEXTBOOK", "TEXTBOOK"]


def test_diagram_repair_falls_back_to_freeform_when_ir_layout_rejected_and_no_working_video(tmp_path, monkeypatch):
    from biovideoagent.workflows import lesson as lesson_module
    from biovideoagent.rendering.diagram_compiler import DiagramLayoutError

    run = lesson_module.LessonRun(tmp_path, {"budget": 45})
    scene = {"scene_id": "scene_01", "title": "Periplasm tracer", "duration": 4,
             "modality_route": "PROGRAMMATIC_DIAGRAM", "observable_contract": {"claim_ids": []}}
    rendered = []
    calls = []

    def ask(purpose, _, context):
        calls.append(purpose)
        return transport() if purpose.startswith("bio_diagram_ir") else {"code": "freeform fixture"}

    def reject(*_, **__):
        raise DiagramLayoutError("No feasible tracer layout")

    def render(code, folder, **_):
        rendered.append((code, folder.name))
        raise RuntimeError("Fixture stops after dispatching the renderer")

    monkeypatch.setattr(run, "ask", ask)
    monkeypatch.setattr("biovideoagent.workflows.diagrams.compile_diagram_ir_to_manim", reject)
    monkeypatch.setattr("biovideoagent.workflows.scene_review.render_diagram", render)
    sid = tmp_path / "scenes" / "scene_01"
    baseline = {"attempt": "scenes/scene_01/initial", "actionable_fix": "Clarify tracer transport"}
    for stage, video_sha in (("repair_1", None), ("diagram_followup", None), ("kept", "working-video-hash")):
        folder = sid / ("diagram_followup" if stage == "kept" else stage)
        if stage == "kept":
            folder = sid / "preserved" / "diagram_followup"
        calls.clear()
        result = run.evaluate(scene, {"claims": []}, folder, baseline | {"video_sha256": video_sha}, "manim")
        assert calls[:2] == ["bio_diagram_ir_repair"] * 2
        if video_sha is None:
            assert calls == ["bio_diagram_ir_repair"] * 2 + ["diagram_repair"]
            assert result["diagram_pipeline"] == "fallback_freeform"
            assert load(folder / "diagram_pipeline.json")["reasons"] == ["No feasible tracer layout"] * 2
        else:
            assert len(calls) == 2 and "No feasible tracer layout" in result["actionable_fix"]
            assert not (folder / "diagram_pipeline.json").exists()
    assert rendered == [("freeform fixture", "repair_1"), ("freeform fixture", "diagram_followup")]
