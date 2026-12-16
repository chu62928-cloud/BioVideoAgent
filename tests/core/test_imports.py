"""Check imports in a fresh process outside the checkout, without pytest's path setup."""

from pathlib import Path
import subprocess
import sys


def test_current_workflow_does_not_import_legacy_or_evaluations(tmp_path):
    src = Path(__file__).resolve().parents[2] / "src"
    program = """
import sys
sys.path.insert(0, sys.argv[1])
from biology_expert.workflows.lesson import LessonRun
from biology_expert.workflows.production import LessonServices
from biology_expert.agents.producer import SceneProducerAgent
from biology_expert.evolution.evolved_runtime import DEFAULT_PRIMITIVES
assert (DEFAULT_PRIMITIVES / "registry_manifest.json").is_file()
assert not any(key.startswith(("biology_expert.legacy", "evals.", "tests.")) for key in sys.modules)
from biology_expert import BiologyExpertAgent
assert BiologyExpertAgent.__name__ == "BiologyExpertAgent"
"""
    subprocess.run([sys.executable, "-IB", "-c", program, str(src)], cwd=tmp_path, check=True, timeout=45)
