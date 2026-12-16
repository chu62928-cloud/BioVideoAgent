import pytest
from biology_expert.rendering.diagram_ir import validate_diagram_ir


def nested():
    return {"archetype": "nested_compartments", "compartments": [
        {"id": "shell", "label": "Capsule", "shape": "rounded_rect", "color": "#4FBAE8",
         "layer_order": 1, "mechanical_mode": "rigid"},
        {"id": "inner", "label": "Inner envelope", "shape": "rounded_rect", "color": "#D28BE8",
         "layer_order": 2, "mechanical_mode": "deformable"}]}


def test_ir_validator_blocks_rigid_compartment_deformation_and_premature_force_callout():
    ir = nested()
    ir["events"] = [{"id": "change", "type": "compartment_transform", "target_id": "shell",
                     "to_state": "shrunk", "start_frac": .2, "end_frac": .8}]
    with pytest.raises(ValueError, match="rigid"):
        validate_diagram_ir(ir)
    ir["events"] = [{"id": "force", "type": "boundary_forces", "target_id": "shell",
                     "placement": "inside_wall", "direction": "outward", "color": "#FFD64E",
                     "start_frac": .5, "end_frac": 1}]
    ir["callouts"] = [{"target_id": "force", "text": "Outward load"}]
    with pytest.raises(ValueError, match="appear_frac"):
        validate_diagram_ir(ir)


def test_compiler_nested_compartments_renders_and_passes_l0_with_host_bound_particles(tmp_path):
    ir = nested()
    ir["particle_populations"] = [{"id": "marker", "label": "Internal tracer", "shape": "triangle",
        "color": "#FFDC6A", "host_id": "inner", "count": 5, "permeant": False}]
    ir["events"] = [{"id": "change", "type": "compartment_transform", "target_id": "inner",
                     "to_state": "detached_organic", "start_frac": .08, "end_frac": .9}]
    ir["callouts"] = [{"target_id": "shell", "text": "Capsule"},
                      {"target_id": "inner", "text": "Inner envelope"}]
    render_and_check(ir, tmp_path)


def render_and_check(ir, tmp_path):
    from pathlib import Path
    from tempfile import TemporaryDirectory
    from biology_expert.rendering.diagram_compiler import compile_diagram_ir_to_manim
    from biology_expert.rendering.diagram_renderer import render_diagram
    from biology_expert.agents.reviewer import l0_check
    from biology_expert.workflows.artifacts import load

    output = Path(__file__).resolve().parents[2] / "outputs"
    output.mkdir(exist_ok=True)
    code = compile_diagram_ir_to_manim(ir, None, 4)
    labels = [callout["text"] for callout in ir.get("callouts", [])]
    with TemporaryDirectory(prefix=tmp_path.name[:22], dir=output) as folder:
        root = Path(folder)
        root.chmod(0o755)
        movie = render_diagram(code, root, labels=labels, scene={"duration": 4, "states": []})
        canvas = load(root / "render_canvas_l0.json")
        report = l0_check(movie, movie, 4, {"elements": []}, canvas)
        assert report["passed"], "\n".join([str(report["checks"]), str(report["metrics"]),
            *(str((row["type"], row.get("time_s"), row.get("objects"), row.get("target_endpoint")))
              for row in canvas["issues"][:20])])
        assert load(root / "probe_canvas_l0.json")["pass"]


def test_compiler_split_membrane_with_gated_channels_renders_and_passes_l0(tmp_path):
    ir = {"archetype": "split_membrane", "orientation": "vertical", "compartments": [
        {"id": "side_a", "label": "Tubular fluid", "color": "#377DAD"},
        {"id": "side_b", "label": "Interstitium", "color": "#5964B2"}],
        "barrier": {"id": "divider", "label": "Exchange surface", "color": "#7DD3FC", "style": "bilayer"},
        "channels": [{"id": "port", "label": "Regulated pore", "color": "#67F3AD", "initial_gate": "closed"}],
        "particle_populations": [
            {"id": name, "label": label, "count": 10, "shape": shape, "color": color,
             "host_id": host, "permeant": True}
            for name,label,shape,color,host in (
                ("marker_a", "Tracer A", "circle", "#F7D557", "side_a"),
                ("marker_b", "Tracer B", "triangle", "#F992A4", "side_b"))],
        "events": [
            {"id": "opening", "type": "gate_change", "channel_id": "port", "to_gate": "open",
             "start_frac": .04, "end_frac": .15},
            {"id": "forward", "type": "flux", "species_id": "marker_a", "from_host": "side_a",
             "to_host": "side_b", "through_channel": "port", "count": 8, "start_frac": .15, "end_frac": .53},
            {"id": "reverse", "type": "flux", "species_id": "marker_b", "from_host": "side_b",
             "to_host": "side_a", "through_channel": "port", "count": 8, "start_frac": .55, "end_frac": .88},
            {"id": "closing", "type": "gate_change", "channel_id": "port", "to_gate": "closed",
             "start_frac": .91, "end_frac": .99}],
        "callouts": [{"target_id": "side_a", "text": "Tubular fluid"}, {"target_id": "side_b", "text": "Interstitium"}]}
    render_and_check(ir, tmp_path)


def test_compiler_molecular_interaction_renders_and_passes_l0(tmp_path):
    ir = {"archetype": "molecular_interaction", "nodes": [
        {"id": "partner", "label": "Ligand mimic", "color": "#FFC46F", "shape": "triangle", "role": "regulator"},
        {"id": "site", "label": "Binding site", "color": "#87DBFE", "shape": "rounded_rect", "role": "catalyst"},
        {"id": "ligand", "label": "Ligand", "color": "#C892FF", "shape": "ellipse", "role": "substrate"}],
        "events": [{"id": "main", "type": "interaction_step", "actor_id": "partner", "target_id": "site",
                    "action": "block", "start_frac": .06, "end_frac": .60},
                   {"id": "second", "type": "interaction_step", "actor_id": "partner", "target_id": "site",
                    "action": "conform_change", "start_frac": .63, "end_frac": .93}],
        "callouts": [{"target_id": "partner", "text": "Ligand mimic"}, {"target_id": "ligand", "text": "Ligand"}]}
    render_and_check(ir, tmp_path)


def test_shared_diagram_registry_locks_cross_scene_geometry_and_auto_callout_never_crosses():
    from biology_expert.rendering.diagram_compiler import compile_diagram_ir_to_manim
    from biology_expert.rendering.diagram_ir import SharedDiagramRegistry

    ir = nested()
    shared = [{"entity": row["label"], "layer_order": row["layer_order"], "color": row["color"]} for row in ir["compartments"]]
    ir["callouts"] = [{"target_id": "shell", "text": "Capsule"},
                      {"target_id": "inner", "text": "Inner envelope"}]
    registry = SharedDiagramRegistry()
    first = compile_diagram_ir_to_manim(ir, registry, 4, style_guide=shared)
    ir["callouts"].reverse()
    assert first == compile_diagram_ir_to_manim(ir, registry, 4, style_guide=shared)
    ir["compartments"][1]["initial_state"] = "shrunk"
    third = compile_diagram_ir_to_manim(ir, registry, 4, style_guide=shared)
    assert next(line for line in first.splitlines() if "shape_0 =" in line) == next(
        line for line in third.splitlines() if "shape_0 =" in line)
    ir["compartments"][0]["shape"] = "ellipse"
    assert compile_diagram_ir_to_manim(ir, registry, 4, style_guide=shared) == third


def test_no_topic_hardcoding_in_prompts_and_code():
    from pathlib import Path
    import re
    root = Path(__file__).resolve().parents[2]
    banned = re.compile(r"\b(?:plant cells?|cell walls?|vacuoles?|plasmolysis|turgor|wilting|action potentials?|"
                        r"neurons?|axons?|sodium ions?|potassium ions?|enzymes?|interstitium|ligand mimic)\b"
                        r"|植物细胞|质壁分离|液泡|细胞壁|膨压|萎蔫|神经元|轴突|钠离子|钾离子|动作电位", re.I)
    paths = [root / "generate_biology_video.py", *(root / "src/biology_expert").rglob("*.py")]
    for path in paths:
        hits = [match.group().lower() for match in banned.finditer(path.read_text(encoding="utf-8"))]
        # Existing generic category normalization in the legacy role binder.
        assert hits == (["enzyme"] if path.name == "role_binder.py" else []), (path, hits)
