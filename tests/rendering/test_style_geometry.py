import re
from pathlib import Path
from types import SimpleNamespace

from biovideoagent.canvas_geometry import inspect_frame
from biovideoagent.rendering.diagram_renderer import diagram_prompt
from biovideoagent.planning.guidance import GENERATIVE
from biovideoagent.planning.style import scene_context
from biovideoagent.planning.visual_spec import VisualSpecCompiler
from biovideoagent.rendering.plugins.wan_visual_engine import WanVisualEngine, review_keyframe

SPEC = {"entity_morphology": "Glossy glass molecular complex", "camera_and_lighting": "Orthographic",
        "single_motion_action": "A lobe shifts", "negative_constraints": [], "no_text_constraint": True}


def test_micro_generative_uses_2d_flat_style_while_macro_keeps_realistic_studio():
    engine = WanVisualEngine(None)
    for title, scale in (("Molecular complex", "micro_cellular"), ("Forelimb flexion", "macro_organism")):
        payload = engine.image_request({"title": title, "visual_scale": scale}, SPEC)
        positive = payload["input"]["messages"][0]["content"][0]["text"]
        if scale == "micro_cellular":
            assert "2D flat vector" in positive
            assert not re.search(r"\b(?:3D|glass|gel)\b", positive, re.I)
            assert "glossy glass" in payload["parameters"]["negative_prompt"]
        else:
            assert "Realistic" in positive and "studio background" in positive


def test_locked_layer_palette_propagates_and_keyframe_review_enforces_contour_and_layers(tmp_path):
    scene = {"scene_id": "scene_04", "title": "Proteasome complex", "modality_route": GENERATIVE,
             "visual_scale": "micro_cellular", "observable_contract": {
                 "initial_state": "Proteasome complex", "claim_ids": [], "forbidden_errors": []},
             "entity_style_guide": [{"entity": "Proteasome complex", "geometry": "Stacked barrel",
                                     "color": "#223355", "layer_order": 1}],
             "entity_visual_anchor": {"proteasome_complex": {"entity": "Proteasome complex",
                 "appearance": {"outline_geometry": "Stacked barrel", "layer_order": "Outer rings then inner rings",
                                "layer_palette": ["#223355", "#AABBCC"], "material": "Matte"}}}}
    facts = {"claims": []}
    rows = scene_context(scene, facts)["locked_layer_palette"]
    assert [row["color"] for row in rows] == ["#223355", "#AABBCC"]

    def ask(stage, prompt, context):
        assert context["locked_layer_palette"] == rows
        return SPEC if stage == "visual_spec" else {"decision": "PASS"}

    VisualSpecCompiler(ask).compile(tmp_path, scene, facts)
    image = tmp_path / "frame.png"
    image.write_bytes(b"fixture")

    def vision(stage, prompt, *_, context):
        assert "generic circle" in prompt and "missing declared layer" in prompt
        assert "#AABBCC" in str(context)
        return {"morphology_pass": False, "spatial_topology_pass": True, "no_embedded_text_pass": True}

    assert not review_keyframe(SimpleNamespace(vision=vision), scene, SPEC, image)["passed"]


def complex_section(marker_x, transit=False):
    from manim import Ellipse, Rectangle, Scene, Triangle
    from biovideoagent.rendering.canvas_probe import drawing_objects

    outer = Rectangle(width=8, height=5)
    active_site = Ellipse(width=3, height=2)
    marker = Triangle().scale(.12).move_to([marker_x, 0, 0])
    objects = drawing_objects(Scene().add(outer, active_site, marker))
    objects[-1]["active_transit"] = transit
    return objects


def test_l0_catches_static_particle_overlapping_internal_substructure_border():
    issues = inspect_frame(complex_section(1.5), [-6, -3, 6, 3], 1.25)
    overlaps = [row for row in issues if row["type"] == "particle_substructure_overlap"]
    assert len(overlaps) == 1
    assert overlaps[0]["particle_center"][0] == 1.5
    assert overlaps[0]["boxes"][1] == [-1.5, -1, 1.5, 1]
    assert overlaps[0]["actionable_fix"]


def test_l0_particle_substructure_check_allows_clean_spacing_and_active_transit():
    for marker_x, transit in ((2.2, False), (0, False), (1.5, True)):
        issues = inspect_frame(complex_section(marker_x, transit), [-6, -3, 6, 3], 1.25)
        assert not any(row["type"] == "particle_substructure_overlap" for row in issues)


def test_prompts_include_exclusion_legend_and_zero_topic_hardcoding():
    prompt = diagram_prompt(["Proteasome complex"])
    for requirement in ("exclusion zone", "compact legend", "External label rail", "short thin straight Line leaders"):
        assert requirement in prompt
    source = Path(__file__).resolve().parents[2] / "src/biovideoagent"
    banned = re.compile(r"\b(?:plant cells?|plasmolysis|turgor|wilting|vacuoles?|proteasome|forelimb flexion)\b", re.I)
    assert not [path for path in source.rglob("*.py") if banned.search(path.read_text(encoding="utf-8"))]
