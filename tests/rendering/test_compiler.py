from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from biology_expert.rendering.diagram_compiler import DiagramCompiler, compile_diagram_ir_to_manim, geometry
from biology_expert.rendering.diagram_ir import validate_diagram_ir
from biology_expert.rendering.diagram_renderer import render_diagram, validate_manim
from biology_expert.agents.reviewer import l0_check
from biology_expert.workflows.artifacts import load


def proton_transfer():
    return {
        "archetype": "split_membrane", "orientation": "horizontal",
        "compartments": [{"id": "cis", "label": "Thylakoid lumen", "color": "#386B99"},
                         {"id": "trans", "label": "Stroma", "color": "#575C99"}],
        "barrier": {"id": "band", "label": "Bilayer", "color": "#AADDFF", "style": "bilayer"},
        "channels": [{"id": "port", "label": "Proton pore", "color": "#87EDCF", "initial_gate": "closed"}],
        "particle_populations": [{"id": "protons", "label": "Protons", "count": 8, "shape": "circle",
                                  "color": "#FFE787", "host_id": "cis", "permeant": True}],
        "events": [{"id": "open", "type": "gate_change", "channel_id": "port", "to_gate": "open",
                    "start_frac": 0, "end_frac": .2},
                   {"id": "transit", "type": "flux", "species_id": "protons", "from_host": "cis",
                    "to_host": "trans", "through_channel": "port", "cross_barrier": None,
                    "count": 4, "start_frac": .2, "end_frac": .9}],
        "callouts": [{"target_id": "port", "text": "Proton pore"}, {"target_id": "cis", "text": "Lumen"}],
        "state_trace": {"label": "Relative gradient", "color": "#FFEFA1", "baseline_level": .8,
                        "reference_levels": [.35], "segments": [
                            {"start_frac": .2, "end_frac": .9, "start_level": .8, "end_level": .35}]},
    }


def test_thylakoid_aliases_nulls_and_label_provenance():
    raw = proton_transfer()
    original = deepcopy(raw)
    ir = validate_diagram_ir(raw)
    assert raw == original and validate_diagram_ir(ir) == ir
    assert ir["events"][1]["from_host"] == ir["particle_populations"][0]["host_id"] == "side_a"
    assert ir["events"][1]["to_host"] == "side_b" and "cross_barrier" not in ir["events"][1]
    assert ir["callouts"][1]["target_id"] == "side_a"
    code = compile_diagram_ir_to_manim(raw, None, 4)
    assert validate_manim(code) == "Lesson"
    with pytest.raises(ValueError, match="Unsupported Manim label"):
        validate_manim(str(code))


@pytest.mark.parametrize("label", ["", "A B C D E", "Gradient 125", "A"*33])
def test_thylakoid_rejects_long_or_numeric_caption(label):
    ir = proton_transfer()
    for target, key in [(ir["state_trace"], "label"), (ir["callouts"][0], "text")]:
        previous = target[key]
        target[key] = label
        with pytest.raises(ValueError):
            validate_diagram_ir(ir)
        target[key] = previous


def test_thylakoid_trace_rejects_discontinuous_level_and_out_of_range_time():
    ir = proton_transfer()
    seg = ir["state_trace"]["segments"][0]
    for change in ({"start_level": -.21}, {"end_frac": 1.2}, {"end_frac": .1}):
        ir["state_trace"]["segments"] = [seg | change]
        with pytest.raises(ValueError):
            validate_diagram_ir(ir)
    ir["state_trace"]["segments"] = [seg, dict(seg, start_frac=.9, end_frac=1, start_level=.4)]
    with pytest.raises(ValueError, match="continuous"):
        validate_diagram_ir(ir)


def test_multilayer_envelope_transform_and_annular_host():
    names = ["Outer coat", "Outer envelope", "Periplasm", "Inner envelope"]
    raw = {"archetype": "nested_compartments", "compartments": [
        {"id": f"layer{i}", "label": name, "layer_order": i+1, "shape": "rounded_rect", "color": "#AFFE9A",
         "mechanical_mode": "rigid" if i == 0 else "deformable"} for i, name in enumerate(names)],
           "particle_populations": [{"id": "tracer", "label": "Periplasmic tracer", "count": 12,
                                     "shape": "circle", "color": "#FFF9CB", "host_id": "layer2", "permeant": False}],
           "events": [{"id": f"move{i}", "type": "compartment_transform", "target_id": f"layer{i}",
                       "to_state": "shrunk", "start_frac": .4, "end_frac": .92} for i in (2, 3)]}
    ir = validate_diagram_ir(raw)
    a, b = ir["events"]
    assert a["start_frac"] == b["start_frac"] == .4
    assert a["end_frac"] == b["end_frac"] == .92
    assert validate_diagram_ir(ir) == ir
    compiler = DiagramCompiler(ir, 4)
    shapes = geometry(ir, compiler.states)
    assert (shapes["layer2"].height-shapes["layer3"].height)/2 >= 3.2*2*compiler.radius
    compiler.compile()
    assert len(compiler.particles) == 12


@pytest.mark.parametrize("orientation", ["vertical", "horizontal"])
def test_thylakoid_trace_and_channel_pass_render_audit(orientation):
    ir = proton_transfer()
    ir["orientation"] = orientation
    code = compile_diagram_ir_to_manim(ir, None, 4)
    output = Path(__file__).resolve().parents[2] / "outputs"
    output.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=output) as directory:
        root = Path(directory)
        root.chmod(0o755)
        movie = render_diagram(code, root, scene={"duration": 4, "states": []})
        report = load(root / "render_canvas_l0.json")
        assert report["pass"], report["issues"][:5]
        assert l0_check(movie, movie, 4, {"elements": []}, report)["passed"]


def test_thylakoid_callouts_clear_full_pore_and_particle_sweeps():
    from biology_expert.rendering.diagram_compiler import _crosses, segment_distance

    ir = validate_diagram_ir(proton_transfer())
    compiler = DiagramCompiler(ir, 4)
    compiler.prepare()
    compiler.build_callouts()
    assert len(compiler.movers) == 4
    assert len(compiler.corridors) == 1 + 3*len(compiler.movers)
    for a, b in compiler.leaders:
        for c, d in compiler.corridors:
            assert not _crosses(a, b, c, d)
            assert min(segment_distance(p, a, b) for p in (c, d)) >= .12


def test_nested_state_widths_drive_both_poses_without_resizing_parent():
    ir = {"archetype":"nested_compartments", "particle_populations":[], "events":[], "callouts":[],
          "compartments":[dict(id="shell",label="Shell",color="#447799",shape="ellipse",layer_order=1,
                               mechanical_mode="rigid",initial_state="normal"),
                          dict(id="opening",label="Opening",color="#111111",shape="ellipse",layer_order=2,
                               mechanical_mode="deformable",initial_state="expanded",
                               parent_width_ratios={"expanded":.4,"shrunk":.2})]}
    for state, expected in (("expanded",1.76),("shrunk",.88)):
        shapes = geometry(ir, {"shell":"normal","opening":state})
        assert shapes["shell"].width == 4.4
        assert shapes["opening"].width == pytest.approx(expected)
