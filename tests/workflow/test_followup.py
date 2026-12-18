import re
from pathlib import Path

import pytest

from biovideoagent.workflows import lesson as lesson_module
from biovideoagent.agents import planner as scene_plan
from biovideoagent.rendering.diagram_renderer import diagram_prompt, validate_manim
from biovideoagent.workflows.artifacts import save


def diagram(body):
    return "from manim import *\nclass Lesson(Scene):\n    def construct(self):\n" + body


def test_diagram_followup_receives_prior_rolled_back_errors_and_never_replays_failed_script(tmp_path, monkeypatch):
    run = lesson_module.LessonRun(tmp_path, {"budget": 45})
    sid = "scene_01"
    scene = {"scene_id": sid, "title": "Renal tracer uptake", "modality_route": scene_plan.DIAGRAM}
    folder = tmp_path / "scenes" / sid
    initial = {"attempt": f"scenes/{sid}/initial", "passed": False, "defect_category": "MOTION",
               "actionable_fix": "Add outward force indicators", "l0": {"passed": True},
               "l1": {"verdict": "REVISE"}, "checks": {"mechanism_pass": False}}
    issue = {"type": "particle_border_overlap", "time_s": 0.4, "particle_box": [-1, 0, -.8, .2]}
    first_code = diagram("        self.add(Dot())\n")
    failed = diagram("        self.add(Dot(radius=.2))\n")
    fresh = diagram("        self.add(Dot(radius=.3))\n")
    for attempt, source in (("initial", first_code), ("repair_1", failed)):
        work = folder / attempt
        work.mkdir(parents=True)
        (work / "model_lesson.py").write_text(source)
    save(folder / "repair_1/evaluation.json", {"passed": False, "defect_category": "LAYOUT",
         "actionable_fix": "Clear the border", "l0": {"passed": False, "in_canvas": {"issues": [issue]}}})
    save(folder / "repair_1/decision.json", {"status": "ROLLED_BACK"})
    run.state.data["scenes"][sid] = initial
    requests, renders = [], []
    responses = iter((failed + "# comment only\n", fresh))

    def ask(purpose, _, context):
        requests.append((purpose, context))
        return {"code": next(responses)}

    def render(source, *_args, **_kwargs):
        renders.append(source)
        raise RuntimeError("Stop fixture after observing the render input")

    monkeypatch.setattr(run, "ask", ask)
    monkeypatch.setattr("biovideoagent.workflows.scene_review.scene_context", lambda *_: {})
    monkeypatch.setattr("biovideoagent.workflows.scene_review.render_diagram", render)
    run.dispatch_diagram_followups([scene], {}, [])
    assert renders == [fresh]
    assert len(requests) == 2 and all(purpose == "diagram_repair" for purpose, _ in requests)
    for _, context in requests:
        assert context["attempt"].endswith("/diagram_followup")
        assert context["prior_repair_errors_sha256"]
        assert any(row["attempt"] == "repair_1" and issue in row["l0"]["in_canvas"]["issues"]
                   for row in context["prior_repair_errors"])
    assert "DUPLICATE_CODE_BLOCKED" in (tmp_path / "trajectory.jsonl").read_text()


def test_plan_and_diagram_prompts_enforce_neutral_structural_labels_and_clean_anchor_clearance():
    prompts = []
    def ask(stage, prompt, __):
        if stage == "lesson_archetype":
            return {"archetype": None}
        prompts.append(prompt)
        raise RuntimeError("Stop after capturing the initial planning request")

    with pytest.raises(RuntimeError, match="capturing"):
        scene_plan.plan({"request": "Show renal tracer uptake", "duration": 18, "backend": "auto"},
                        {"claims": [{"id": "c1"}]}, ask)
    for text in (prompts[0], scene_plan.PLUGIN_AUDIT_PROMPT):
        assert "neutral structure or substance names" in text
        assert "result-state adjectives" in text
        assert "directional action phrases" in text
    prompt = " ".join(diagram_prompt(["Renal tracer"]).split())
    assert ">= 0.45" in prompt and "horizontal clearance" in prompt
    assert "observable_contract.end_state" in prompt and "every declared terminal visual element" in prompt


def test_manim_ast_allows_pure_nested_helper_and_blocks_always_redraw_or_unsafe_nested_def():
    code = diagram("""        def tracer_point(x):
            return [x, sin(x), 0]
        self.add(Dot().move_to(tracer_point(1)))
""")
    assert validate_manim(code) == "Lesson"
    for bad in (code.replace("sin(x)", "sin(offset)"),
                code.replace("sin(x)", "open('x')"),
                code.replace("return [x", "x[0] = 1\n            return [x"),
                code.replace("self.add(Dot()", "self.add(always_redraw(Dot)"),
                diagram("        for i in range(11):\n            for j in range(11):\n                self.add(Dot())\n"),
                diagram("        pts = [[i, i, 0] for i in range(65)]\n        self.add(VMobject().set_points_smoothly(pts))\n")):
        with pytest.raises(ValueError):
            validate_manim(bad)


def test_no_topic_hardcoding_in_prompts_and_code():
    root = Path(__file__).resolve().parents[2]
    banned = re.compile(r"\b(?:plant cells?|vacuoles?|cell walls?|turgor|plasmolysis|wilting|"
                        r"semipermeable membranes?|renal tracer)\b"
                        r"|植物细胞|质壁分离|萎蔫|液泡|细胞壁|膨压|半透膜", re.I)
    files = list((root / "src/biovideoagent").rglob("*.py"))
    assert not [path for path in files if banned.search(path.read_text(encoding="utf-8"))]
