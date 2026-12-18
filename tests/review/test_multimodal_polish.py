import importlib
from pathlib import Path
import re

from biovideoagent.workflows import lesson as lesson_module
from biovideoagent.agents import planner as scene_plan
from biovideoagent.canvas_geometry import inspect_frame
from biovideoagent.rendering.diagram_renderer import validate_manim
from biovideoagent.retrieval.textbook_figures import rank_figures, terms
from biovideoagent.retrieval.sources import _check_request_coverage


def test_diagram_repair_followup_executes_every_selected_scene_and_retries_incomplete_code(tmp_path, monkeypatch):
    run = lesson_module.LessonRun(tmp_path, {"budget":45})
    low, high = "scene_01", "scene_02"
    for sid, passed in [(low, False), (high, True)]:
        run.state.data["scenes"][sid] = {
            "attempt": f"scenes/{sid}/initial", "passed": False,
            "defect_category": "MORPHOLOGY" if passed else "LAYOUT",
            "checks": {"in_canvas_layout": passed, "morphology_pass": False}, "l0": {"passed": passed},
        }
    phases, evaluated = [], []
    monkeypatch.setattr(run.state, "event", lambda name, status, data, sid: phases.append((name,status,sid)))
    def review(scene, facts, folder, working, route):
        evaluated.append((scene["scene_id"], route, folder.name))
        return {"passed": False, "checks": working["checks"]}
    monkeypatch.setattr(run, "evaluate", review)
    run.dispatch_diagram_followups([{"scene_id": sid, "modality_route": scene_plan.DIAGRAM,
                                    "title": "Synaptic vesicle"} for sid in (high,low)], {}, [])
    assert evaluated == [(low,"manim","diagram_followup"), (high,"manim","diagram_followup")]
    assert [sid for name, status, sid in phases if name == "diagram_repair_followup" and status == "SELECTED"] == [low,high]
    calls = []
    source = "from manim import *\nclass Lesson(Scene):\n    def construct(self):\n        self.add(Dot(radius=pow(.3, 2)))"
    def ask(purpose, prompt, context):
        calls.append(context)
        if len(calls) == 1:
            raise ValueError("No complete diagram code object in provider response")
        assert "class Lesson(Scene):" in prompt and "fenced Python" in prompt
        return {"code": source}
    monkeypatch.setattr(run, "ask", ask)
    for purpose in ("diagram_code","diagram_repair"):
        calls.clear()
        assert validate_manim(run.ask_diagram_code(purpose, "Render a vesicle", {}, low, {"used":False})) == "Lesson"
        assert len(calls) == 2 and calls[1]["format_retry"]


def test_planner_routes_micro_organic_deformation_to_programmatic_and_strips_macro_from_diagrams():
    micro, macro = scene_plan.MICRO, scene_plan.MACRO
    guide = [{"entity":"Synaptic vesicle", "geometry":"Round membrane", "color":"#AABBCC"},
             {"entity":"Upper limb", "geometry":"Whole organ bending", "color":"#DDCCAA"}]
    scenes = []
    for title, route, scale in [("Synaptic vesicle ion gradient with upper limb icon",scene_plan.DIAGRAM,None),
                                ("Synaptic vesicle budding",scene_plan.DIAGRAM,micro),
                                ("Upper limb posture",scene_plan.GENERATIVE,macro)]:
        scenes.append({"title":title, "design":title, "duration":6,"archetype": ("unsupported" if (route) == "PROGRAMMATIC_DIAGRAM" else None), "unsupported_reason": "Fixture requires custom geometry", "modality_route":route,"visual_scale":scale,
                       "observable_contract":{"claim_ids":["c1"],"initial_state":"At rest",
                       "visible_action":"Transitions","end_state":"Stable shape","forbidden_errors":["No reset"]},
                       "states":[{"state_id":"s1","start":0,"end":6,"condition_label":"Visible","visual_state":"At rest"}],
                       "captions":[{"text":"Transition", "start":0,"end":6}]})
    for shot in scenes:
        shot["archetype"] = "natural_motion" if shot["modality_route"] == "GENERATIVE_VISUAL" else "spatial_gradient"
        shot.pop("unsupported_reason", None)
    scenes[-1]["observable_contract"]["transition"] = {
        "kind": "view_change", "allowed_change": "Switch from diagram to external view", "cue": "View the whole limb"}
    def ask(stage,prompt,context):
        assert "micro_cellular" in prompt and "whole organisms or whole organs" in prompt
        if stage == "scene_plan":
            return {"entity_style_guide":guide, "scenes":scenes}
        assert "Never require their reassignment to generation" in prompt and "REVISE" in prompt
        return {"decision":"PASS","blocker_issues":[]}
    board = scene_plan.plan({"request":"Explain synaptic vesicle budding and limb posture", "duration":18, "backend":"auto", "require_mixed": True},
                           {"claims":[{"id":"c1"}]}, ask)
    assert [scene.get("visual_scale") for scene in board["scenes"]] == [None,micro,macro]
    assert [scene["entity_style_guide"] for scene in board["scenes"]] == [[guide[0]],[guide[0]],[guide[1]]]


def test_l0_catches_static_particle_on_outer_container_border_and_allows_transit():
    container = {"name":"Synaptic boundary","kind":"shape","box":[-4,-2,4,2],
                 "outline_segments":[([-4,-2],[-4,2])]}
    particle = {"name":"Tracer","kind":"shape","box":[-4.08,-.08,-3.92,.08],"small_particle":True}
    issues = inspect_frame([container,particle],[-7,-4,7,4],1)
    assert issues[0]["type"] == "particle_border_overlap" and issues[0]["particle_box"] == particle["box"]
    assert not inspect_frame([container, particle | {"active_transit":True}],[-7,-4,7,4],1)


def test_fact_coverage_gate_handles_inflections_and_generic_verbs_without_false_replan():
    draft = {"claims":[{"statement":"Secretory cells secrete as fibers contract.", "support":"Material can enter."}],
             "learning_objectives":["Secreting, uptake, contracting and exocytosis."]}
    args = (lambda *args:None, 0)
    assert _check_request_coverage({"decision":"PASS"}, draft, "Secreting uptake and contracting", *args)["decision"] == "PASS"
    result = _check_request_coverage({"decision":"PASS"}, draft, "Secreting and exocytosis", *args)
    assert result["research_gap"]["missing_mechanisms"] == ["exocytosis"]


def test_textbook_figure_filter_excludes_common_english_stopwords():
    common = "out called shown inside through where from over under using also only"
    assert not (terms(common) & {"out", "called", "shown", "through", "where"})
    rows = [{"caption":common + " synaptic vesicle", "alt_text":"", "figure_id":"a"}]
    ranked = rank_figures(rows,"synaptic vesicle " + common, {"claims":[], "allowed_simplifications":["Optional: " + common]})
    assert ranked and ranked[0]["figure_id"] == "a"
    root = Path(__file__).resolve().parents[2] / "src/biovideoagent"
    banned = re.compile(r"\b(?:plant cells?|plasmolysis|wilting|vacuoles?|turgor|xylem|phloem|potted)\b",re.I)
    assert not [f for f in root.rglob("*.py") if banned.search(f.read_text(encoding="utf-8"))]
