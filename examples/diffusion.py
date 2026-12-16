"""Render and measure a single diffusion scene without provider credentials."""
import argparse
from pathlib import Path
import sys
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from biology_expert.harness.archetypes import ArchetypeRegistry
from biology_expert.workflows.production import LessonServices
from biology_expert.rendering.overlay_composer import OverlayComposer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/diffusion"))
    args = parser.parse_args()
    folder = args.output.resolve()
    if folder.exists() and (not folder.is_dir() or any(folder.iterdir())):
        parser.error("Choose a new or empty output directory.")
    folder.mkdir(parents=True, exist_ok=True)

    plugin = ArchetypeRegistry().plugins["spatial_gradient"]
    # The two halves are counting regions of the same continuous medium.
    spec = plugin.example_specs["selective_membrane"]
    scene = {
        "scene_id": "diffusion_demo",
        "title": "Diffusion in a continuous medium",
        "duration": 5,
        "captions": [
            {"start": 0, "end": 2.5, "text": "Initially, more particles are on the left."},
            {"start": 2.5, "end": 5, "text": "The arrow shows the net movement of particles."},
        ],
    }
    lesson = SimpleNamespace(root=folder, overlay=OverlayComposer(), relative=str)
    drawing = plugin.compile(spec, scene, folder, lesson)
    movie, report = LessonServices(lesson, {}).render(drawing, {"contract": scene}, folder, plugin)
    print(f"Video: {movie}")
    print(f"Checks: {folder / 'l0.json'}")
    if not report["passed"]:
        raise SystemExit("L0 FAIL")
    print("L0 PASS")


if __name__ == "__main__":
    main()
