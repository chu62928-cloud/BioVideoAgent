"""Inspect what the next shot inherits from a previous shot, with no model calls."""

import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from biology_expert.harness.context import previous_scene_handoff, producer_scene_view


def main():
    archetype = "hinge_valve_aperture"
    state = {
        "contract": {"scene_id": "shot_2", "archetype": archetype},
        "previous_scene_closing_state": {
            "scene_id": "shot_1",
            "archetype": archetype,
            "approved_spec": {
                "opening": [0.1, 0.8],
                "opening_window": [0.25, 1.0],
                "colors": {"outline": "#2382F5"},
                "label_events": [{"start": 1, "end": 3}],
            },
        },
    }
    # Only the prior final value and visual style should carry over.
    view = producer_scene_view(state, {archetype})
    handoff = previous_scene_handoff(view, {archetype})["previous_scene_handoff"]
    assert handoff["terminal_values"] == {"opening": 0.8}
    print(json.dumps(handoff, indent=2))


if __name__ == "__main__":
    main()
