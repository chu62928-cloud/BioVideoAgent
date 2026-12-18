from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from biovideoagent.rendering.diagram_compiler import DiagramCompiler, compile_diagram_ir_to_manim, geometry
from biovideoagent.rendering.diagram_ir import validate_diagram_ir
from biovideoagent.rendering.diagram_renderer import render_diagram
from biovideoagent.agents.reviewer import ffmpeg, l0_check
from biovideoagent.workflows.artifacts import load
from biovideoagent.rendering.plugins.wan_visual_engine import review_keyframe


def transport():
    return {
        "archetype": "split_membrane", "orientation": "vertical",
        "compartments": [{"id": "side_a", "label": "Intermembrane space", "color": "#4678AE"},
                         {"id": "side_b", "label": "Matrix", "color": "#945FB3"}],
        "barrier": {"id": "divider", "label": "Inner boundary", "color": "#AADDFF", "style": "bilayer"},
        "channels": [{"id": "port", "label": "Proton pore", "color": "#87EDCF", "initial_gate": "closed"}],
        "particle_populations": [
            {"id": key, "label": "Proton tracer", "count": 16, "shape": "circle", "color": "#FFE787",
             "host_id": host, "permeant": True}
            for key, host in (("p", "side_a"), ("q", "side_b"))
        ],
    }


@contextmanager
def rendered(ir):
    output = Path(__file__).resolve().parents[2] / "outputs"
    output.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=output) as name:
        root = Path(name)
        root.chmod(0o755)
        code = compile_diagram_ir_to_manim(ir, None, 4)
        raw = render_diagram(code, root, scene={"duration": 4, "states": []})
        canvas = load(root / "render_canvas_l0.json")
        yield code, raw, l0_check(raw, raw, 4, {"elements": []}, canvas)


def frame(video, seconds):
    data = ffmpeg("-ss", str(seconds), "-i", video, "-frames:v", "1", "-vf", "format=gray",
                  "-c:v", "rawvideo", "-threads", "1", "-f", "rawvideo", "-")
    return np.frombuffer(data, dtype=np.uint8).reshape(720, 1280)


def test_compiler_callout_leader_sync_and_clean_same_target_replacement():
    ir = transport()
    ir["callouts"] = [{"target_id": "side_a", "text": "Proton pool"},
                      {"target_id": "side_b", "text": "Matrix", "appear_frac": .35},
                      {"target_id": "side_a", "text": "Retained pool", "appear_frac": .60}]
    with rendered(ir) as (code, video, report):
        assert report["passed"], report["in_canvas"]["issues"]
        assert "VGroup(leader_" in code and "FadeOut(callout_" in code
        early, middle, late = (frame(video, stamp) for stamp in (.1, 1.9, 3.4))
        assert early[:, 900:].max() < 100 and late[:, 995:].max() > 220
        assert np.count_nonzero(middle[:, :285] > 200) > 0
        assert np.count_nonzero(late[:, :285] > 200) > 0
        assert not np.array_equal(middle[:, :285], late[:, :285])


def test_compiler_long_rail_labels_auto_fit_inside_safe_box_pass_real_l0():
    ir = transport()
    ir["callouts"] = [{"target_id": "side_b", "text": "Mitochondrial aqueous matrix"}]
    with rendered(ir) as (code, _, report):
        assert ".scale_to_fit_width(" in code
        assert not [i for i in report["in_canvas"]["issues"] if i["type"] == "out_of_bounds"]
        assert report["passed"], report["in_canvas"]["issues"]


def test_nested_compartments_flush_to_parent_achieves_tight_wall_contact_on_time():
    ir = {"archetype": "nested_compartments", "compartments": [
        {"id": key, "label": label, "shape": "rounded_rect", "color": color,
         "layer_order": i, "mechanical_mode": mode, "initial_state": state}
        for i, (key,label,color,mode,state) in enumerate([
            ("coat","Spore coat","#C4A7FA","rigid","normal"),
            ("inner","Inner boundary","#90DD97","deformable","shrunk"),
            ("core","Spore core","#567DBA","scalable","normal")], 1)],
        "events":[{"id":"press", "type":"compartment_transform", "target_id":"inner",
                   "to_state":"flush_to_parent", "start_frac":.1, "end_frac":.6}]}
    compiler = DiagramCompiler(validate_diagram_ir(ir), 4)
    assert compiler.states_at(71)["inner"] == "shrunk"
    states = compiler.states_at(72)
    profiles = geometry(compiler.ir, states)
    for outer, inner in (("coat", "inner"), ("inner", "core")):
        assert 0 < profiles[outer].width-profiles[inner].width < .08
    with rendered(ir) as (_, _, report):
        assert report["passed"], report


def test_split_membrane_steady_state_ambient_drift_passes_l0_motion_threshold():
    with rendered(transport()) as (code, _, report):
        assert 1 <= code.count("MoveAlongPath(") <= 4
        assert report["metrics"]["motion_score"] >= .00065, report
        assert report["passed"], report["in_canvas"]["issues"]


def test_compartment_tint_event_changes_compartment_luminance_and_passes_real_l0():
    ir = transport()
    ir["events"] = [{"id":"tint", "type":"compartment_tint", "target_id":"side_b",
                    "to_shade":"darker", "start_frac":.2, "end_frac":.8}]
    with rendered(ir) as (code, video, report):
        assert "shape_1.animate.set_fill(" in code
        region = np.s_[280:420, 725:855]
        assert np.median(frame(video, 3.6)[region]) <= .7*np.median(frame(video, .1)[region])
        assert report["passed"], report["in_canvas"]["issues"]


def test_keyframe_review_prompt_blocks_preconsumed_end_state_and_no_topic_hardcoding(tmp_path):
    key = tmp_path / "image.png"
    key.write_bytes(b"candidate")
    scene = {"scene_id":"s", "title":"Sponge contraction", "design":"A whole sponge contracts",
             "observable_contract":{"initial_state":"Open violet sponge",
                 "visible_action":"The whole outline gradually contracts",
                 "end_state":"Contracted gray sponge","forbidden_errors":[]}}
    flags = {"morphology_pass":True,"no_embedded_text_pass":True,"spatial_topology_pass":True}
    def vision(purpose, prompt, *_, context):
        assert purpose == "keyframe_review"
        assert all(scene["observable_contract"][field] in str(context)
                   for field in ("initial_state", "visible_action", "end_state"))
        assert "Hard blocker" in prompt and "baseline hue" in prompt
        return flags | {"initial_state_pass": False}
    spec = {"entity_morphology":"Porous outline"}
    result = review_keyframe(SimpleNamespace(vision=vision), scene, spec, key)
    assert result["passed"] is False and result["morphology_pass"] is False
    assert not review_keyframe(SimpleNamespace(vision=lambda *_, context: flags), scene, spec, key)["passed"]
    assert review_keyframe(SimpleNamespace(vision=lambda *_, context: flags | {"initial_state_pass":True}),
                           scene, spec, key)["passed"]
