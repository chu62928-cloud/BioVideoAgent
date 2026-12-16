"""Trusted worker entrypoint, executed after the OS sandbox is installed."""
import importlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace


def main():
    root = Path.cwd()
    sys.path.insert(0, str(root / "src"))
    from biology_expert.evolution.conformance import require_audit, validated_primitive_ir, verify
    from biology_expert.parametric_scene import RasterScene

    for name in ("parametric_scene", "ir_fields", "canvas_geometry"):
        sys.modules[f"biology_expert.evolved_primitives.{name}"] = importlib.import_module(f"biology_expert.{name}")

    operation, module_name = sys.argv[1:]
    candidate = importlib.import_module(f"biology_expert.evolved_primitives.{module_name}")
    request = json.loads((root / "request.json").read_text())
    ctx = SimpleNamespace(relative=lambda path: str(path.relative_to(root)))
    if operation == "validate":
        value = validated_primitive_ir(candidate, request["ir"])
    elif operation == "audit":
        value = require_audit(candidate.audit(root / "input.mp4", request["registry"]))
    elif operation == "render":
        scene = {"archetype": candidate.NAME} | request["scene"]
        ir = validated_primitive_ir(candidate, request["ir"], labels_required=bool(scene.get("diagram_labels")))
        renderer = candidate.compile_ir(ir, scene, root, ctx)
        if type(renderer) is not RasterScene:
            raise ValueError("Use compile_scene to construct the raster renderer")
        renderer.render(root)
        value = renderer.registry
    elif operation == "verify":
        value = verify(candidate, root, ctx, request.get("example_spec"), request.get("behavior_probes"))
    else:
        raise ValueError("Unknown primitive operation")
    (root / "response.json").write_text(json.dumps(value, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
