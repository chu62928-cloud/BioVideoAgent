from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

from biology_expert.rendering.diagram_compiler import DiagramCompiler, compile_diagram_ir_to_manim
from biology_expert.rendering.diagram_ir import validate_diagram_ir
from biology_expert.rendering.diagram_renderer import render_diagram
from biology_expert.agents.reviewer import l0_check
from biology_expert.workflows.artifacts import load


def split(shape="circle"):
    return {
        "archetype": "split_membrane", "orientation": "horizontal",
        "compartments": [{"id": "side_a", "label": "Duct lumen", "color": "#416EA0"},
                         {"id": "side_b", "label": "Basal region", "color": "#785CA0"}],
        "barrier": {"id": "interface", "label": "Transport surface", "color": "#C5D7FE", "style": "bilayer"},
        "channels": [{"id": key, "label": label, "color": color, "initial_gate": "closed"}
                     for key, label, color in (("route_b", "Basal pore", "#DC80AE"),
                                               ("route_a", "Apical pore", "#8CEEBA"))],
        "particle_populations": [
            {"id": key, "label": "Soluble marker", "count": 12, "shape": shape, "color": "#FFF4AA",
             "host_id": host, "permeant": True} for key, host in (("p", "side_a"), ("q", "side_b"))],
    }


def nested():
    return {"archetype": "nested_compartments", "compartments": [
        {"id": key, "label": label, "layer_order": i, "shape": "rounded_rect",
         "mechanical_mode": "rigid" if i == 1 else "deformable", "color": color}
        for i, (key,label,color) in enumerate([
            ("coat", "Spore coat", "#D0ABE8"), ("shell", "Spore cortex", "#9BE6BC"),
            ("inner", "Inner sheath", "#69BCED"), ("core", "Spore core", "#B574B6")], 1)]}


@contextmanager
def audit(ir):
    code = compile_diagram_ir_to_manim(ir, None, 4)
    output = Path(__file__).resolve().parents[2] / "outputs"
    output.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=output) as name:
        root = Path(name)
        root.chmod(0o755)
        video = render_diagram(code, root, scene={"duration":4, "states":[]})
        canvas = load(root / "render_canvas_l0.json")
        yield code, l0_check(video, video, 4, {"elements":[]}, canvas), root


def test_l0_probe_ignores_small_moving_diamond_particles_for_auxiliary_box_overlap():
    ir = nested()
    ir["particle_populations"] = [{"id":"p", "label":"Spore tracer", "count":7, "shape":"diamond",
                                    "color":"#FFFF9A", "host_id":"exterior", "permeant":True}]
    ir["events"] = [{"id":"transfer", "type":"flux", "species_id":"p", "count":6,
                     "from_host":"exterior", "to_host":"core", "start_frac":.05, "end_frac":.92}]
    assert validate_diagram_ir(ir)["particle_populations"][0]["count"] == 8
    with audit(ir) as (_, report, _):
        assert report["passed"], report


def test_rotated_diamond_stationary_particles_respect_bounding_box_margin_pass_real_l0():
    with audit(split("diamond")) as (_, report, _):
        assert report["passed"], report


def test_state_trace_normalizer_accepts_dict_reference_levels_and_falling_from_high_start():
    ir = split()
    ir["state_trace"] = {"label":"Relative proton gradient", "color":"#FFEEA8", "baseline_level":.2,
                         "reference_levels":[{"level":.9,"label":"high"}], "segments":[
                         {"start_frac":.1, "end_frac":.9, "start_level":.95, "end_level":.2}]}
    assert validate_diagram_ir(ir)["state_trace"]["reference_levels"] == [.9]
    with audit(ir) as (code, report, _):
        assert all(name in code for name in ("trace_panel", "trace_axes", "trace_dot"))
        assert report["passed"], report


def test_split_membrane_barrier_leader_uses_nearest_rail_and_fast_ambient_drift_under_timeout():
    ir = split()
    ir["callouts"] = [{"target_id":"interface", "text":"Transport surface"}]
    compiler = DiagramCompiler(validate_diagram_ir(ir), 4)
    compiler.prepare()
    compiler.build_callouts()
    assert compiler.leaders[0][0][0] < -3.7 and compiler.leaders[0][1][0] < -2.1
    with audit(ir) as (code, report, root):
        assert 1 <= code.count("MoveAlongPath(") <= 4
        assert load(root/"probe_canvas_l0.json")["pass"]
        assert report["passed"] and report["metrics"]["motion_score"] >= .00065, report


def test_cross_scene_entity_style_guide_locks_channel_slot_order_and_colors():
    first, second = split(), split()
    second["channels"].reverse()
    second["channels"][0]["color"] = "#000000"
    guide = [{"entity":"Apical pore", "color":"#FAC010"}, {"entity":"Basal pore", "color":"#123456"},
             {"entity":"Soluble marker", "color":"#F0F081"}]
    one, two = (validate_diagram_ir(ir,style_guide=guide) for ir in (first,second))
    assert one == two
    assert [(row["id"], row["color"]) for row in one["channels"]] == [
        ("route_a","#FAC010"),("route_b","#123456")]
    assert all(row["color"] == "#F0F081" for row in one["particle_populations"])


def test_nested_flush_preserves_outer_rigid_stroke_and_no_overlapping_animation_and_no_hardcoding():
    ir = nested()
    ir["compartments"][1]["initial_state"] = "shrunk"
    ir["events"] = [
        {"id":"inflate", "type":"compartment_transform", "target_id":"shell", "to_state":"flush_to_parent",
         "start_frac":.05,"end_frac":.4},
        {"id":"settle","type":"compartment_transform","target_id":"inner","to_state":"expanded",
         "start_frac":.3,"end_frac":.6},
        {"id":"tint","type":"compartment_tint","target_id":"inner","to_shade":"lighter",
         "start_frac":.35,"end_frac":.95}]
    with audit(ir) as (code, report, _):
        outer = next(line for line in code.splitlines() if "outline_shape_0 =" in line)
        assert "set_stroke('#D0ABE8', 5.5)" in outer and "set_fill('#D0ABE8', 0)" in outer
        assert report["passed"], report
