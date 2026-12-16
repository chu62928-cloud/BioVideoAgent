import runpy
from pathlib import Path

import pytest

from biology_expert.rendering.diagram_compiler import DiagramCompiler, compile_diagram_ir_to_manim, luminance
from biology_expert.rendering.diagram_ir import SharedDiagramRegistry, validate_diagram_ir
from biology_expert.rendering.diagram_renderer import preflight_diagram_contract, validate_manim

EXPERIMENTS = Path(__file__).resolve().parent
fixtures = runpy.run_path(str(EXPERIMENTS.parent / "rendering/test_geometry_alignment.py"))
split, nested, audit = (fixtures[key] for key in ("split", "nested", "audit"))


def test_cross_scene_registry_auto_inherits_shape_color_and_allows_channel_subset():
    registry = SharedDiagramRegistry()
    ir = split()
    style = [{"entity": "Apical pore", "color": "#3DEACE"}, {"entity": "Basal pore", "color": "#DFBB6D"}]
    compile_diagram_ir_to_manim(ir, registry, 4, style_guide=style)
    ir["channels"] = [ir["channels"][1] | {"color": "#000000"}]
    code = compile_diagram_ir_to_manim(ir, registry, 4, style_guide=style)
    assert "#3DEACE" in code and "#DFBB6D" not in code
    ir = nested()
    style = [{"entity": row["label"]} for row in ir["compartments"]]
    original = compile_diagram_ir_to_manim(ir, registry, 4, style_guide=style)
    ir["compartments"][0].update(shape="ellipse", color="#0A141E")
    assert compile_diagram_ir_to_manim(ir, registry, 4, style_guide=style) == original


def trace():
    return {"label": "Proton gradient", "color": "#FFE294", "baseline_level": .2,
            "reference_levels": [{"value": .85, "label": "High"}],
            "segments": [{"start_frac": .1, "end_frac": .9, "start_level": .85, "end_level": .2}]}


def test_declared_numeric_phrases_allowed_while_undeclared_scales_blocked_and_unrequested_trace_stripped():
    ir = split()
    ir["state_trace"] = trace()
    ir["callouts"] = [{"target_id": "side_a", "text": "-150 mV"}]
    scene = {"observable_contract": {"initial_state": "At -150 mV", "claim_ids": ["C1"]}}
    facts = {"claims": [{"id": "C1", "statement": "The reference was pH 8.0."},
                        {"id": "C2", "statement": "A separate observation gave -151 mV."}]}
    ir["callouts"].append({"target_id": "side_b", "text": "pH 8.0"})
    result = preflight_diagram_contract(ir, scene, facts=facts)
    assert "state_trace" not in result
    code = compile_diagram_ir_to_manim(result, None, 4)
    assert validate_manim(code) == "Lesson"
    with pytest.raises(ValueError, match="Unsupported Manim label"):
        validate_manim(str(code), ["-150 mV", "pH 8.0"])
    ir["callouts"][0]["text"] = "-151 mV"
    with pytest.raises(ValueError, match="numerical"):
        preflight_diagram_contract(ir, scene, facts=facts)


def test_indicator_preflight_detects_bar_gauge_meter_and_supports_value_key_reference_levels():
    for signal in ("bar indicator", "gauge", "meter"):
        scene = {"entity_style_guide": [{"entity": f"Proton gradient {signal}"}]}
        with pytest.raises(ValueError, match="missing state_trace"):
            preflight_diagram_contract(split(), scene)
        ir = preflight_diagram_contract(split() | {"state_trace": trace()}, scene)
        assert ir["state_trace"]["reference_levels"] == [.85]
        assert "indicator_marker" in compile_diagram_ir_to_manim(ir, None, 4)
    with audit(ir) as (_, report, _):
        assert report["passed"], report["in_canvas"]["issues"]


def test_boundary_forces_renders_prominent_high_contrast_arrows_and_avoids_particle_layout_reject():
    ir = nested()
    ir["particle_populations"] = [{"id": "marker", "label":"Spore tracer", "host_id":"core",
                                    "count":12, "color":"#FEFEB8", "shape":"circle", "permeant":False}]
    ir["events"] = [{"id": "load", "type":"boundary_forces", "target_id":"coat", "placement":"inside_wall",
                     "direction":"outward", "color":ir["compartments"][0]["color"], "label":"Outward load",
                     "start_frac":.15, "end_frac":.9}]
    ir["callouts"] = [{"target_id": "coat", "text":"Spore coat"}]
    with audit(ir) as (code, report, _):
        arrows = [line for line in code.splitlines() if "= Arrow(" in line]
        assert len(arrows) == 4
        assert all("tip_length=.17" in x and "stroke_width=4.5" in x and "#D0ABE8" not in x for x in arrows)
        assert report["passed"], report["in_canvas"]["issues"]


def test_opening_structure_callouts_snap_to_zero_and_particle_callout_stays_anchored_to_stationary_dot():
    ir = split()
    ir["callouts"] = [{"target_id":"side_a", "text":"Duct lumen", "appear_frac":.08},
                      {"target_id":"p", "text":"Soluble marker"}]
    ir["events"] = [{"id":"transfer", "type":"flux", "species_id":"p", "count":5,
                     "from_host":"side_a", "to_host":"side_b","start_frac":.15,"end_frac":.95}]
    normalized = validate_diagram_ir(ir)
    assert normalized["callouts"][0]["appear_frac"] == 0
    compiler = DiagramCompiler(normalized, 4)
    compiler.prepare()
    compiler.build_callouts()
    assert compiler.representatives
    assert all(p.name not in compiler.movers for p in compiler.opening_particles if p.position in compiler.representatives)
    with audit(ir) as (_, report, _):
        assert report["passed"], report["in_canvas"]["issues"]


def test_parallel_multi_layer_transforms_preserve_overlap_and_rigid_outer_wall_luminance_floor_and_no_hardcoding():
    import re

    ir = nested()
    ir["compartments"][0]["color"] = "#3B2410"
    ir["events"] = [{"id":f"shrink_{i}", "type":"compartment_transform", "target_id":row["id"],
                     "to_state":"shrunk", "start_frac": .15+i*.04, "end_frac": .9-i*.03}
                    for i, row in enumerate(ir["compartments"][1:])]
    normalized = validate_diagram_ir(ir)
    assert normalized["events"] == ir["events"]
    code = compile_diagram_ir_to_manim(normalized, None, 4)
    outer = next(line for line in code.splitlines() if "outline_shape_0 =" in line)
    assert luminance(re.search(r"set_stroke\('([^']+)'", outer)[1]) >= .24
    assert "Transform(outline_shape_0," not in code
    assert "Transform(outline_shape_3," in code
    assert validate_manim(code) == "Lesson"
    older = runpy.run_path(str(EXPERIMENTS.parent / "retrieval/test_research_and_preflight.py"))
    older["test_no_topic_hardcoding_in_prompts_and_code"]()
