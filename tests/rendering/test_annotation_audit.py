import re
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import pytest
from manim import (Circle, Line, Rectangle, RoundedRectangle, Square, Text, Triangle)

from biovideoagent.canvas_geometry import inspect_frame
from biovideoagent.rendering.canvas_probe import drawing_objects
from biovideoagent.rendering.diagram_renderer import diagram_prompt, inspect_annotation_layout, render_diagram
from biovideoagent.agents.reviewer import critic
from biovideoagent.workflows.artifacts import load


SAFE_BOX = [-7, -4, 7, 4]


def inspect(*shapes, leaders=()):
    objects = drawing_objects(SimpleNamespace(mobjects=shapes))
    for item in objects:
        if any(item.get("object") is leader for leader in leaders):
            item["role"] = "leader"
    return inspect_annotation_layout(objects, SAFE_BOX, 1.5, inspect_frame(objects, SAFE_BOX, 1.5))


def test_canvas_l0_catches_triangle_and_polygon_particle_text_overlap_at_final_frame():
    # Exercise the actual appended probe in both sandbox passes.
    code = '''from manim import *
class Lesson(Scene):
    def construct(self):
        label = Text("Tracer uptake", font_size=26).shift(LEFT * 3)
        first = Triangle(fill_opacity=1).scale(.075).move_to([-2, 2, 0])
        second = Square(side_length=.11, fill_opacity=1).move_to([-2, -2, 0])
        self.add(label, first, second)
        self.play(first.animate.move_to(label.get_left() + RIGHT * .02),
                  second.animate.move_to(label.get_right() + LEFT * .02), run_time=.6)
        self.wait(.8)
'''
    output = Path(__file__).resolve().parents[2] / "outputs"
    output.mkdir(exist_ok=True)
    with TemporaryDirectory(prefix="annotation-test-", dir=output) as folder:
        root = Path(folder)
        root.chmod(0o755)
        render_diagram(code, root, labels=["Tracer uptake"], scene={"duration": 1.4, "states": []})
        for phase in ("probe", "render"):
            report = load(root / f"{phase}_canvas_l0.json")
            overlaps = [row for row in report["issues"] if row["type"] == "particle_text_overlap"]
            assert {row["objects"][0].split()[0] for row in overlaps} == {"Triangle", "Square"}
            assert not report["pass"] and all(row["time_s"] > 0 for row in overlaps)


def test_canvas_l0_catches_dangling_and_crosscutting_leader_lines():
    label = Text("Synaptic tracer", font_size=24).move_to([-5, 0, 0])
    start = label.get_right()
    chamber = RoundedRectangle(width=5, height=3)
    empty = Line(start + [.1, 0, 0], [-3, 0, 0])
    assert not inspect(chamber, label, empty)
    issues = inspect(chamber, label, empty, leaders=[empty])
    assert any(row["type"] == "dangling_leader_line" and row["target_endpoint"] == [-3, 0] for row in issues)
    cross = Line(start + [.1, 0, 0], [2.5, 0, 0])
    bead = Circle(radius=.12, fill_opacity=1).move_to([-.8, 0, 0])
    kinds = {row["type"] for row in inspect(chamber, label, cross, bead, leaders=[cross])}
    assert "leader_line_crosscut_container" in kinds and "dangling_leader_line" not in kinds
    another_label = Text("Docking", font_size=22).move_to(cross.point_from_proportion(.35))
    assert any(row["type"] == "leader_line_text_or_cross_overlap"
               for row in inspect(chamber, label, cross, another_label, leaders=[cross]))
    upper = Text("Release", font_size=22).move_to([-5, 1, 0])
    lower = Text("Uptake", font_size=22).move_to([-5, -1, 0])
    one = Line(upper.get_right() + [.1, 0, 0], [-2.5, -1, 0])
    two = Line(lower.get_right() + [.1, 0, 0], [-2.5, 1, 0])
    assert any(row["type"] == "leader_line_text_or_cross_overlap" and len(row["objects"]) == 3
               for row in inspect(chamber, upper, lower, one, two, leaders=[one,two]))


def test_canvas_l0_allows_nested_split_chamber_rectangles_inside_main_container():
    chamber = RoundedRectangle(width=8, height=4.2, corner_radius=.25)
    left, right = [Rectangle(width=3.9, height=4.04, fill_opacity=.35, stroke_width=0).shift([x, 0, 0])
                   for x in (-1.95, 1.95)]
    objects = drawing_objects(SimpleNamespace(mobjects=[chamber, left, right]))
    assert any(row["type"] == "auxiliary_box_border_overlap" for row in inspect_frame(objects, SAFE_BOX, 1.5))
    assert not any(row["type"] == "auxiliary_box_border_overlap" for row in inspect(chamber, left, right))
    left.shift([-.3, 0, 0])
    assert any(row["type"] == "auxiliary_box_border_overlap" for row in inspect(chamber, left, right))


def test_diagram_and_critic_prompts_enforce_bilateral_labels_no_spoiler_and_l1_annotation_checklist(tmp_path):
    prompt = diagram_prompt(["Ligand"])
    for term in ("bilateral nearest-side labels", ">= 0.65", "font_size=22–26", "Never reveal a",
                 "no captures, external state or object calls"):
        assert term in prompt
    scene = {"scene_id": "scene_01", "modality_route": "PROGRAMMATIC_DIAGRAM",
             "observable_contract": {"claim_ids": [], "initial_state": "An open binding site."}}
    received = []
    def vision(_, prompt, *__, system_prompt, diagram):
        assert diagram is True
        received.append(system_prompt)
        return {"morphology_pass": True, "mechanism_pass": True, "visual_clarity_pass": False,
                "verdict": "REVISE", "defect_category": "LAYOUT"}
    plate = tmp_path / "plate"
    plate.write_bytes(b"fixture")
    result = critic(SimpleNamespace(vision=vision), scene, {"claims": []}, plate, plate)
    assert result["verdict"] == "REVISE" and result["defect_category"] == "LAYOUT"
    for term in ("any particle shape or arrow", "dangling leaders", "premature result labels",
                 "visual_clarity_pass: false, verdict: REVISE, defect_category: LAYOUT",
                 "exact label and timestamp"):
        assert term in received[0]


def test_no_topic_hardcoding_in_prompts_and_code():
    root = Path(__file__).resolve().parents[2]
    banned = re.compile(r"\b(?:plant cells?|vacuoles?|cell walls?|turgor|plasmolysis|wilting|"
                        r"semipermeable membrane|synaptic tracer|ligand docking)\b"
                        r"|植物细胞|质壁分离|萎蔫|液泡|细胞壁|膨压|半透膜", re.I)
    files = list((root / "src/biovideoagent").rglob("*.py"))
    assert not [path for path in files if banned.search(path.read_text(encoding="utf-8"))]
