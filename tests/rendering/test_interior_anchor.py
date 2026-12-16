from pathlib import Path
from tempfile import TemporaryDirectory


from biology_expert.rendering.diagram_renderer import diagram_prompt, render_diagram
from biology_expert.workflows.artifacts import load


def test_canvas_l0_accepts_leader_line_anchored_inside_filled_compartment_and_rejects_empty_void():
    # Use both real sandbox render passes, including the weak-fill visibility cutoff.
    code = '''from manim import *
class Lesson(Scene):
    def construct(self):
        segment = Rectangle(width=2.4, height=1.6, fill_color=BLUE,
                            fill_opacity=.40, stroke_width=0).move_to([-1.55, 1.1, 0])
        empty = RoundedRectangle(width=2.4, height=1.6, color=WHITE,
                                 fill_opacity=0).move_to([1.55, 1.1, 0])
        tracer = Circle(radius=.7, fill_color=TEAL, fill_opacity=.12,
                        stroke_width=0).move_to([-1.55, -1.25, 0])
        backdrop = Rectangle(width=14.22, height=8, fill_color=BLACK,
                             fill_opacity=1, stroke_width=0)
        pocket = Annulus(inner_radius=.55, outer_radius=.82, color=BLUE,
                        fill_opacity=.6).move_to([1.55, -1.25, 0])
        pocket_label = Text("Open lumen", font_size=24).move_to([5, -1.25, 0])
        pocket_leader = Line(pocket_label.get_left() + LEFT*.12, [1.55, -1.25, 0])
        fill_label = Text("Tubule lumen", font_size=24).move_to([-5, 1.1, 0])
        void_label = Text("Clear space", font_size=24).move_to([5, 1.1, 0])
        tracer_label = Text("Filtrate", font_size=24).move_to([-5, -1.25, 0])
        fill_leader = Line(fill_label.get_right() + RIGHT*.12, [-1.55, 1.1, 0])
        void_leader = Line(void_label.get_left() + LEFT*.12, [1.55, 1.1, 0])
        tracer_leader = Line(tracer_label.get_right() + RIGHT*.12, [-1.55, -1.25, 0])
        self.add(backdrop, segment, empty, tracer, pocket, fill_label, void_label,
                 tracer_label, pocket_label, fill_leader, void_leader, tracer_leader,
                 pocket_leader)
        self.wait(1)
'''
    output = Path(__file__).resolve().parents[2] / "outputs"
    output.mkdir(exist_ok=True)
    with TemporaryDirectory(prefix="interior-anchor-test-", dir=output) as folder:
        root = Path(folder)
        root.chmod(0o755)
        from biology_expert.rendering.diagram_compiler import CompiledDiagram
        names = ["fill_leader", "void_leader", "tracer_leader", "pocket_leader"]
        code = CompiledDiagram(code, [], audit_targets={name: ("leader",name) for name in names})
        render_diagram(code, root, labels=["Tubule lumen", "Clear space", "Filtrate", "Open lumen"],
                       scene={"duration": 1, "states": []})
        for phase in ("probe", "render"):
            report = load(root / f"{phase}_canvas_l0.json")
            dangling = {row["objects"][0]: row["target_endpoint"] for row in report["issues"]
                        if row["type"] == "dangling_leader_line"}
            assert dangling == {"Clearspace": [1.55, 1.1], "Openlumen": [1.55, -1.25]}


def test_diagram_prompts_enforce_three_zone_coordinate_isolation_and_stationary_anchor_particle():
    prompt = " ".join(diagram_prompt(["Enzyme pocket", "Free substrate"]).split())
    for phrase in ("|x| <= 2.35, |y| <= 1.45", "|x| <= 2.8, |y| <= 1.35",
                   "y in [1.65, 2.35] or [-2.35, -1.65]", "|x| <= 3.1",
                   "|x| <= 3.25", "|x| >= 3.55", "right edge <= -3.85",
                   "left edge >= 3.85", ">= 0.65", "stationary anchor particle",
                   "same shape and color", "all four wall midpoints",
                   "length 0.45–0.65", "stroke_width >= 4"):
        assert phrase in prompt


def test_diagram_prompts_enforce_multiwave_transport_inner_border_clearance_and_no_kwargs_unpack():
    prompt = " ".join(diagram_prompt(["Ion channel"]).split())
    for phrase in ("2–3 staggered waves", "10–14 distinct persistent particles",
                   "0.09–0.12", "0.4 s to expected_duration - 0.6 s",
                   ">= 0.28", "internal dividers", "all internal substructure contours",
                   "**kwargs", "*args", "explicit positional or named arguments"):
        assert phrase in prompt


def test_no_topic_hardcoding_in_prompts_and_code():
    import re

    root = Path(__file__).resolve().parents[2]
    banned = re.compile(r"\b(?:plant cells?|vacuoles?|cell walls?|turgor|plasmolysis|wilting|"
                        r"semipermeable membranes?|tubule lumen|filtrate|enzyme pocket|free substrate|ion channels?)\b"
                        r"|植物细胞|质壁分离|萎蔫|液泡|细胞壁|膨压|半透膜", re.I)
    files = [root / "generate_biology_video.py", *(root / "src/biology_expert").rglob("*.py")]
    assert not [path for path in files if banned.search(path.read_text(encoding="utf-8"))]
