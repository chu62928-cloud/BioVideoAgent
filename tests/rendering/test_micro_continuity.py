from pathlib import Path
import re

import pytest

from biovideoagent.rendering.diagram_renderer import diagram_prompt, validate_manim
from biovideoagent.planning.guidance import DIAGRAM
from biovideoagent.planning.style import MICRO
from biovideoagent.agents.planner import plan


ORGANIC_SCRIPT = """from manim import *
from math import atan2, hypot, copysign
from numpy import sign, clip, linspace

def contour(width, height):
    points = []
    steps = 12
    low = 0
    high = 2 * np.pi
    angles = linspace(low, high, steps + 1)
    for angle in angles:
        axis_x = cos(angle)
        axis_y = sin(angle)
        direction = sign(axis_x)
        tilt = atan2(axis_y, axis_x)
        radius = hypot(axis_x, axis_y)
        bend = clip(radius + 0.1 * cos(4 * tilt), 0.8, 1.2)
        delta_x = copysign(abs(axis_x), direction)
        x = width * delta_x * bend
        y = height * axis_y * bend
        point = [x, y, 0]
        points.append(point)
    return points

class Lesson(Scene):
    def construct(self):
        outline = VMobject().set_points_smoothly(contour(2.0, 1.2))
        target = VMobject().set_points_smoothly(contour(1.2, 0.65))
        self.add(outline)
        self.play(Transform(outline, target), run_time=2)
"""


def test_manim_ast_allows_multi_point_organic_contour_helper_and_sign():
    assert validate_manim(ORGANIC_SCRIPT) == "Lesson"
    assert validate_manim(ORGANIC_SCRIPT.replace("sign(axis_x)", "np.sign(axis_x)")) == "Lesson"
    for unsafe in ("open('file')", "getattr(points, 'append')", "np.load('file')", "width.append(1)"):
        with pytest.raises(ValueError):
            validate_manim(ORGANIC_SCRIPT.replace("points.append(point)", unsafe))
    with pytest.raises(ValueError, match=r"contour at line \d+ must return a computed value"):
        validate_manim(ORGANIC_SCRIPT.replace("return points", "return None"))
    with pytest.raises(ValueError, match=r"contour at line \d+ has .*limits are 40 statements and 55 lines"):
        validate_manim(ORGANIC_SCRIPT.replace("    return points", "    width = 2\n" * 40 + "    return points"))
    with pytest.raises(ValueError, match=r"contour at line \d+ has .*lines"):
        validate_manim(ORGANIC_SCRIPT.replace("    return points", "\n" * 55 + "    return points"))


def test_plan_prompts_enforce_internal_organelle_completeness_and_cross_scene_lock():
    guide = [{"entity": name, "geometry": "Smooth closed contour", "color": color, "layer_order": i}
             for i, (name, color) in enumerate(
                 [("Ciliate outline", "#F9CC63"), ("Flexible boundary", "#E985A8"),
                  ("Interior matrix", "#80D6A7"), ("Contractile vesicle", "#5DBCE5")], 1)]
    facts = {"claims": [{"id": "C", "statement": "The contractile vesicle changes volume during fluid handling."}]}
    authored = {"entity_style_guide": guide, "scenes": []}
    for stage in ("Influx", "Expansion", "Emptying"):
        pose = "Ciliate outline surrounds the flexible boundary, interior matrix and contractile vesicle."
        authored["scenes"].append({
            "title": stage, "design": "Show the ciliate outline on axes centered at zero, size 4 by 2. " + pose,
            "duration": 6, "archetype": "spatial_gradient", "modality_route": DIAGRAM, "visual_scale": MICRO,
            "observable_contract": {"claim_ids": ["C"], "initial_state": pose,
                                    "visible_action": "Fluid crosses the boundary continuously.",
                                    "end_state": "The compartment changes size.",
                                    "forbidden_errors": ["Substitution of a different organism"]},
            "states": [{"state_id": "s", "start": 0, "end": 6, "condition_label": stage, "visual_state": pose}],
            "captions": [{"text": "Fluid moves."}],
        })
    called = []

    def ask(purpose, prompt, context):
        if purpose == "lesson_archetype":
            return {"archetype": "spatial_gradient"}
        called.append(purpose)
        normalized = " ".join(prompt.split())
        requirements = (("Missing required anatomy", "shared geometry, ordered layers and topology",
                         "clear observable phase order") if purpose == "scene_plan_review"
                        else ("core internal compartment", "outside-to-inside layer_order",
                     "simpler subject never override the frozen facts",
                     "same baseline rigid outline dimensions and frame center",
                     "Name every structural layer", "clear outward expansion"))
        for item in requirements:
            assert item in normalized
        if purpose == "scene_plan":
            return authored
        assert [shot["entity_style_guide"] for shot in context["current_proposal"]["scenes"]] == [guide] * 3
        return {"decision": "PASS", "blocker_issues": []}

    frozen = plan({"request": "Explain contractile vesicle fluid handling in a ciliate.",
                   "duration": 18, "backend": "auto"}, facts, ask)
    assert called == ["scene_plan", "scene_plan_review"]
    assert all(shot["visual_scale"] == MICRO for shot in frozen["scenes"])


def test_diagram_prompts_enforce_flush_appressed_membrane_and_true_boundary_crossing():
    prompt = " ".join(diagram_prompt(["Mitochondrial inner boundary"]).split())
    for clause in ("zero visible dark gap", "declared detachment or retraction state",
                   "10–14 distinct persistent particles",
                   "particle.animate.move_to(target_inside_or_outside)",
                   "through the actual boundary", "stationary dots",
                   "core internal compartment and its flexible enclosure visibly expand",
                   "short orthogonal outward force arrows", "timeline equal to expected_duration"):
        assert clause in prompt


def test_no_topic_hardcoding_in_prompts_and_code():
    root = Path(__file__).resolve().parents[2]
    sources = list((root / "src/biovideoagent").rglob("*.py"))
    banned = re.compile(r"\b(?:plant cells?|vacuoles?|cell walls?|turgor|plasmolysis|wilting|"
                        r"contractile vesicles?|mitochondrial inner boundary)\b"
                        r"|植物细胞|质壁分离|萎蔫|液泡|细胞壁|膨压", re.I)
    assert not [path for path in sources if banned.search(path.read_text(encoding="utf-8"))]
