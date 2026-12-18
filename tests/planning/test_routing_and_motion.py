import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from biovideoagent.workflows import lesson as lesson_module
from biovideoagent.agents import reviewer as scene_critic
from biovideoagent.rendering.diagram_renderer import diagram_prompt, render_diagram, validate_manim
from biovideoagent.planning.guidance import DIAGRAM, GENERATIVE
from biovideoagent.agents.planner import plan


STATIC = """from manim import *
class Lesson(Scene):
    def construct(self):
        self.add(Dot())
        self.wait(5)
"""
MOVING = STATIC.replace("self.add(Dot())", "dot = Dot(radius=.035, color=WHITE).shift(LEFT)\n"
                        "        self.add(Line(DOWN, UP), dot)\n"
                        "        self.play(dot.animate.shift(RIGHT * 2), run_time=4)").replace(
                            "self.wait(5)", "self.wait(1)")
SCENE = {"scene_id": "scene_01", "archetype": "unsupported", "unsupported_reason": "Fixture requires custom geometry", "modality_route": DIAGRAM, "duration": 5}
FACTS = {"claims": [{"id": "C", "statement": "Filament sliding shortens fibers and bends the limb."}]}


def test_l0_motion_readable_feedback_and_duplicate_code_guard(tmp_path, monkeypatch):
    monkeypatch.setattr(scene_critic, "probe", lambda _: dict(duration=5, width=1280, height=720, fps="30/1"))
    monkeypatch.setattr(scene_critic, "media_metrics", lambda _: dict(motion_score=.00001, jump_times=[]))
    job = lesson_module.LessonRun(tmp_path, {"budget": 3})
    movie = tmp_path / "movie.mp4"
    movie.write_bytes(b"fixture")
    monkeypatch.setattr("biovideoagent.workflows.scene_review.scene_context", lambda *_: {})
    monkeypatch.setattr("biovideoagent.workflows.scene_review.probe", lambda _: {"duration": 5})
    monkeypatch.setattr(job.overlay, "compose", lambda *_: (movie, {"elements": []}))
    monkeypatch.setattr("biovideoagent.workflows.scene_review.sample_sheet", lambda *args: movie)
    renders = []
    prompts = []
    replies = iter([STATIC, STATIC.replace("self.add(Dot())", "self.add(Dot( )) # unchanged"), MOVING])

    def ask(purpose, prompt, inputs):
        prompts.append((purpose, inputs.copy()))
        if purpose == "annotation_action":
            return {"tool": "revise_diagram", "reason": "Change the trajectory."}
        return {"code": next(replies)}

    def render(code, folder, **_):
        (tmp_path / "render_canvas_l0.json").write_text('{"pass":true,"sampling_times":[0,4.9],"issues":[]}')
        renders.append(code)
        (folder / "lesson.py").write_text(code)
        return movie

    monkeypatch.setattr(job, "generate_diagram_ir", lambda *_: None)
    monkeypatch.setattr(job, "ask", ask)
    monkeypatch.setattr("biovideoagent.workflows.scene_review.render_diagram", render)
    monkeypatch.setattr("biovideoagent.workflows.scene_review.critic", lambda *args, **kwargs: {"verdict": "PASS", "checks": {}})
    scene = SCENE | {"observable_contract": {"claim_ids": ["C"], "visible_action": "Move the dot right."}}
    initial = job.evaluate(scene, FACTS, tmp_path / "initial")
    assert not initial["l0"]["checks"]["motion"]
    assert all(word in initial["actionable_fix"] for word in ("0.0000100", "0.00065", "stationary references", "Move the dot right."))
    assert "false" not in initial["actionable_fix"]
    assert lesson_module.repair_route("MOTION", SCENE) == "manim"
    job.evaluate(scene, FACTS, tmp_path / "repair_1", initial, "manim")
    assert renders == [STATIC, MOVING]
    assert any("substantive" in inputs.get("repair_feedback", "") for _, inputs in prompts if isinstance(inputs.get("repair_feedback"), str))
    assert "DUPLICATE_CODE_BLOCKED" in (tmp_path / "trajectory.jsonl").read_text()


def test_l0_in_canvas_object_displacement_motion_check():
    output = Path(__file__).resolve().parents[2] / "outputs"
    output.mkdir(exist_ok=True)
    with TemporaryDirectory(prefix="motion-test-", dir=output) as directory:
        # The sandbox renderer uses a separate service UID.
        root = Path(directory)
        root.chmod(0o755)
        for scenario, code in [("moving", MOVING), ("still", MOVING.replace("RIGHT * 2", "RIGHT * .01"))]:
            folder = root / scenario
            raw = render_diagram(code, folder, scene=SCENE)
            canvas = json.loads((folder / "render_canvas_l0.json").read_text())
            report = scene_critic.l0_check(raw, raw, 5, {"elements": []}, canvas)
            assert report["checks"]["in_canvas_layout"]
            assert not report["metrics"]["pixel_motion_pass"], report
            assert report["checks"]["motion"] == (scenario == "moving"), report


def test_manim_ast_whitelist_and_anti_timeout_guard():
    source = """from manim import Scene, Dot, RIGHT, MoveToTarget, AnimationGroup, LaggedStart, Succession
class Lesson(Scene):
    def construct(self):
        dot = Dot()
        dot.generate_target()
        dot.target.shift(RIGHT)
        self.add(dot)
        self.play(Succession(AnimationGroup(LaggedStart(MoveToTarget(dot)))))
"""
    assert validate_manim(source) == "Lesson"
    for api in ("generate_target", "MoveToTarget", "LaggedStart", "AnimationGroup", "Succession",
                "Transform", "ReplacementTransform", "TransformFromCopy", "ValueTracker",
                "Create", "FadeIn", "FadeOut", "GrowArrow", "Indicate", "Circumscribe"):
        assert api in diagram_prompt()
    for name, code in [("ValueTracker", STATIC.replace("Dot()", "ValueTracker(0)")),
                       ("always_redraw", STATIC.replace("Dot()", "always_redraw(Dot)")),
                       ("add_updater", STATIC.replace("Dot()", "Dot().add_updater(Dot)")),
                       ("always_redraw", STATIC.replace("import *", "import Scene, always_redraw as redraw"))]:
        with pytest.raises(ValueError, match=rf"{name}.*deterministic self.play.*AnimationGroup.*LaggedStart"):
            validate_manim(code)


def test_micro_macro_decoupling_in_plan_review():
    import copy

    def scene(title, route):
        return {"title": title, "design": title, "archetype": ("flow_chain" if route == DIAGRAM else "natural_motion"), "modality_route": route, "duration": 6,
                "observable_contract": {"claim_ids": ["C"], "initial_state": "At rest",
                                        "visible_action": title, "end_state": "Shortened",
                                        "forbidden_errors": ["Reverse motion"]},
                "states": [{"state_id": "start", "start": 0, "end": 6, "condition_label": "Contraction",
                            "visual_state": "At rest before the change"}],
                "captions": [{"text": "Contraction", "state_id": "start"}]}

    mixed = scene("Microscopic filament sliding and natural limb flexion", DIAGRAM)
    micro = scene("Microscopic filament sliding", DIAGRAM)
    macro = scene("Natural limb flexion", GENERATIVE)
    comparison = scene("Relative fiber lengths", DIAGRAM)
    style = [{"entity": "Fiber", "geometry": "Parallel lines", "color": "#E2E8F0"}]
    rejected = {"entity_style_guide": style, "scenes": [mixed, copy.deepcopy(macro), comparison]}
    rejected["scenes"][1]["observable_contract"]["transition"] = {"kind": "view_change", "allowed_change": "Change scale", "cue": "Switch the view"}
    corrected = {"entity_style_guide": style, "scenes": [micro, macro, comparison]}
    for shot in (macro, comparison):
        shot["observable_contract"]["transition"] = {"kind": "view_change", "allowed_change": "Change scale", "cue": "Switch the view"}
    issues = ["Separate filament sliding (PROGRAMMATIC_DIAGRAM) and limb flexion (GENERATIVE_VISUAL)."]
    reviews = []

    def ask(purpose, prompt, context):
        assert "Keep microscopic mechanism and natural whole-organism or organ" in prompt
        assert "dedicated GENERATIVE_VISUAL shot with one dominant action" in prompt
        if purpose == "scene_plan":
            if reviews:
                assert context["feedback"]["issues"] == issues
            return corrected if reviews else rejected
        assert purpose == "scene_plan_review"
        assert "mandatory rejection criterion" in prompt
        assert "has no dedicated" in prompt
        assert "return\nREVISE and direct a split" in prompt
        scenes = context["current_proposal"]["scenes"]
        reviews.append([item["modality_route"] for item in scenes])
        if scenes[0]["title"] == mixed["title"]:
            return {"decision": "REVISE", "issues": issues}
        return {"decision": "PASS", "issues": []}

    result = plan({"request": "Explain filament sliding and show how a limb bends.", "duration": 18,
                   "backend": "auto", "require_mixed": True}, FACTS, ask)
    assert reviews == [[DIAGRAM, GENERATIVE, DIAGRAM]] * 2
    assert result["review"]["decision"] == "PASS"
