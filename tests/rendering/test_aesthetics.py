import re
from pathlib import Path

import pytest

from biology_expert.rendering.diagram_renderer import validate_manim
from biology_expert.planning.visual_spec import VisualSpecCompiler, negative_prompt, visual_prompt


def test_manim_ast_allows_paired_target_and_handles_apply_method():
    code = """from manim import Square, Circle, MoveToTarget, ApplyMethod, Scene, RIGHT
class Lesson(Scene):
    def construct(self):
        obj = Square()
        self.add(obj)
        obj.generate_target()
        obj.target.scale(1.2)
        obj.target = Circle()
        self.play(MoveToTarget(obj))
        self.play(ApplyMethod(obj.shift, RIGHT))
"""
    assert validate_manim(code) == "Lesson"
    with pytest.raises(ValueError, match="paired with generate_target"):
        validate_manim(code.replace("        obj.generate_target()\n", ""))
    for statement in ("always_redraw(obj)", "obj.add_updater(obj)", "open('file')", "obj.config = 1"):
        with pytest.raises(ValueError):
            validate_manim(code + "\n        " + statement)
    from manim import ApplyMethod, Square, RIGHT

    obj = Square()
    animation = ApplyMethod(obj.shift, RIGHT)
    animation.begin()
    animation.interpolate(1)
    assert obj.get_x() == pytest.approx(1)


def test_generative_visual_aesthetics_guards_against_fleshy_hollow_artifacts(tmp_path):
    scene = {"scene_id": "scene_01", "title": "Organelle section",
             "observable_contract": {"claim_ids": [], "initial_state": "An organelle section"}}
    spec = {"entity_morphology": "Organelle section with a hollow interior",
            "camera_and_lighting": "Fixed side view", "single_motion_action": "",
            "negative_constraints": [], "no_text_constraint": True}

    def ask(stage, prompt, context):
        assert "matte flat fills" in prompt and "pale interior matrix" in prompt
        if stage == "visual_spec":
            return spec
        return {"decision": "PASS"}

    assert VisualSpecCompiler(ask).compile(tmp_path, scene, {"claims": []}, phase="initial") == spec
    positive = visual_prompt(spec, False, scene)
    assert "2D flat vector" in positive
    assert "pale interior matrix" in positive and "hollow interior" not in positive
    negative = negative_prompt(spec, scene)
    assert "lumpy fleshy texture" in negative and "dark hollow cavern" in negative
    macro = spec | {"entity_morphology": "A whole specimen on a platform"}
    assert "biomedical gel" not in visual_prompt(macro, False, {})
    assert "lumpy fleshy texture" not in negative_prompt(macro, {})


def test_no_topic_hardcoding_in_prompts_and_code():
    root = Path(__file__).resolve().parents[2]
    source = root / "src/biology_expert"
    banned = re.compile(r"\b(?:erythrocyte|red blood cells?|plant cells?|plasmolysis|wilting|turgor)\b", re.I)
    files = [*source.rglob("*.py"), *source.rglob("*.md"), root / "generate_biology_video.py"]
    assert not [path for path in files if banned.search(path.read_text(encoding="utf-8"))]
