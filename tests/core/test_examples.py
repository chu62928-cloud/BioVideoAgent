"""Smoke tests for the public offline examples."""

import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]


def run_example(script):
    output = subprocess.check_output(
        [sys.executable, str(ROOT / "examples" / script)], cwd=ROOT, text=True, timeout=30
    )
    return json.loads(output)


def test_handoff_discards_timing_and_preserves_style():
    handoff = run_example("context_handoff.py")
    assert handoff["terminal_values"] == {"opening": 0.8}
    assert handoff["colors"]["outline"] == "#2382F5"
    assert "opening_window" not in json.dumps(handoff)


def test_replay_uses_the_persisted_result():
    assert run_example("tool_replay.py") == {"requests": 2, "handler_calls": 1, "replayed": True}
