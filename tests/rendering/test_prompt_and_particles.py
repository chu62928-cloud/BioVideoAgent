import re
from pathlib import Path

import pytest

from biovideoagent.canvas_geometry import inspect_frame, intersection
from biovideoagent.rendering.diagram_renderer import diagram_prompt, inspect_particle_text
from biovideoagent.planning.style import MACRO, MICRO
from biovideoagent.planning.visual_spec import MICRO_STYLE
from biovideoagent.rendering.plugins.wan_visual_engine import WanVisualEngine, hex_to_color_name, sanitize_wan_hex_codes


LAYERS = [
    ("docking coat", "#825528"),
    ("junction membrane", "#9ED8A0"),
    ("vesicle envelope", "#3B7DD8"),
    ("signal matrix", "#E4572E"),
]


def micro_scene():
    return {
        "title": "Docking coat, junction membrane, vesicle envelope and signal matrix",
        "visual_scale": MICRO,
        "entity_style_guide": [
            {"entity": name, "color": color, "geometry": "Sharply outlined layer", "layer_order": index}
            for index, (name, color) in enumerate(LAYERS, 1)
        ],
    }


def spec(**values):
    return {
        "entity_morphology": "The docking coat in #825528 surrounds the junction membrane",
        "single_motion_action": "The vesicle envelope approaches the junction membrane",
        "camera_and_lighting": "Even illumination with a dark background",
        "negative_constraints": ["stray #E4572E casting"],
        **values,
    }


def prompts(tmp_path, scene, request):
    keyframe = tmp_path / "keyframe.png"
    keyframe.write_bytes(b"offline image fixture")
    engine = WanVisualEngine(None)
    image = engine.image_request(scene, request)
    video = engine.video_request(scene, request, keyframe)
    strict = engine.video_request(scene, request, keyframe, strict=True)
    return (image["input"]["messages"][0]["content"][0]["text"], image["parameters"]["negative_prompt"],
            video["input"]["prompt"], strict["input"]["prompt"])


def test_hex_to_color_name_and_wan_prompt_strips_all_hex_literals(tmp_path):
    expected = ["warm brown", "pale mint green", "medium sky blue", "vivid orange-red"]
    assert [hex_to_color_name(color) for _, color in LAYERS] == expected
    assert sanitize_wan_hex_codes("warm brown (#825528), matte #825528 brown, green (#9ED8A0)") == (
        "warm brown, matte brown, green"
    )
    assert sanitize_wan_hex_codes("in matte (#3B7DD8)") == "in matte medium sky blue"
    request = spec(single_motion_action="The #3B7DD8 envelope advances under #E4572E markers",
                   camera_and_lighting="Soft light reflected on #9ED8A0")
    result = prompts(tmp_path, micro_scene(), request)
    assert all(not re.search(r"#[a-fA-F0-9]{6}", part) for part in result)
    assert "vivid orange-red" in result[1] and "medium sky blue envelope" in result[2]


def test_micro_2d_prompt_compaction_keeps_all_locked_layers_under_750_chars(tmp_path):
    text = ". ".join(f"Fine anatomical rendering with extensive secondary contour detail {i}" for i in range(36))
    request = spec(entity_morphology=text, camera_and_lighting=text, negative_constraints=[text])
    image, negative, video, strict = prompts(tmp_path, micro_scene(), request)
    assert len(MICRO_STYLE) <= 120 and len(negative) <= 450
    for prompt, cap in ((image, 750), (video, 750), (strict, 550)):
        assert len(prompt) <= cap
        for name, color in LAYERS:
            assert f"{name} in {hex_to_color_name(color)}" in prompt
        assert prompt.count("dark background") == 1
    assert request["single_motion_action"] in video and request["single_motion_action"] in strict


def test_micro_i2v_replaces_circle_particle_wording_and_macro_adds_60_percent_framing(tmp_path):
    _, negative, motion, _ = prompts(tmp_path, micro_scene(),
        spec(single_motion_action="Ion circles move outward, small ripples drift, and structural rings stay fixed"))
    assert "tiny ion particles move outward" in motion.lower() and "tiny dots drift" in motion
    assert "circles" not in motion and "structural rings stay fixed" in motion
    assert "concentric rings, ripple waves, glowing halo" in negative
    macro = {"title": "Salamander changes posture", "visual_scale": MACRO}
    image, _, video, strict = prompts(tmp_path, macro,
        spec(entity_morphology="A salamander rests on a flat surface",
             single_motion_action="The salamander straightens its leading limb"))
    for text in (image, video, strict):
        assert "60% of frame height" in text and "bottom base well above the lower edge" in text


def test_l0_particle_text_overlap_catches_small_particle_covering_single_letter():
    manim = pytest.importorskip("manim")
    from biovideoagent.rendering.canvas_probe import drawing_objects

    text = manim.Text("high concentration", color=manim.WHITE).move_to(manim.ORIGIN)
    particle = manim.Square(side_length=.12, fill_opacity=1).move_to(text.get_left() + .012 * manim.RIGHT)
    scene = type("GeometryScene", (), {"mobjects": [text, particle]})()
    safe_box = [-7, -4, 7, 4]
    objects = drawing_objects(scene)
    label, marker = objects
    assert intersection(label["box"], marker["box"]) / intersection(label["box"], label["box"]) < .08
    assert inspect_frame(objects, safe_box, 1) == []
    result = inspect_particle_text(objects, safe_box, 1)
    assert result[0]["type"] == "particle_text_overlap"
    assert result[0]["particle_intersection_fraction"] >= .15 and result[0]["boxes"] == [marker["box"], label["box"]]
    marker["active_transit"] = True
    assert inspect_particle_text(objects, safe_box, 1.1)[0]["type"] == "particle_text_overlap"
    particle.shift(manim.UP)
    assert inspect_particle_text(drawing_objects(scene), safe_box, 1.2) == []


def test_prompts_include_non_vacuum_flux_and_zero_topic_hardcoding():
    prompt = diagram_prompt()
    assert "retain a visible baseline of particles" in prompt
    assert "region title and label" in prompt and "must" in prompt
    root = Path(__file__).resolve().parents[2]
    sources = [root / "generate_biology_video.py", *(root / "src/biovideoagent").rglob("*.py")]
    banned = re.compile(
        r"\b(?:plant cells?|vacuoles?|cell walls?|turgor|plasmolysis|wilting|flowerpots?|potted plants?)\b"
        r"|植物细胞|液泡|细胞壁|质壁分离|膨压|萎蔫|盆栽|花盆", re.I)
    assert not [source for source in sources if banned.search(source.read_text(encoding="utf-8"))]
