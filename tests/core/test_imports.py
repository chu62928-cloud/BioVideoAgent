"""Check imports in a fresh process outside the checkout, without pytest's path setup."""

from pathlib import Path
import subprocess
import sys


def test_current_workflow_does_not_import_legacy_or_evaluations(tmp_path):
    src = Path(__file__).resolve().parents[2] / "src"
    program = """
import sys
sys.path.insert(0, sys.argv[1])
from biovideoagent.workflows.lesson import LessonRun
from biovideoagent.workflows.production import LessonServices
from biovideoagent.agents.producer import SceneProducerAgent
from biovideoagent.evolution.evolved_runtime import DEFAULT_PRIMITIVES
assert (DEFAULT_PRIMITIVES / "registry_manifest.json").is_file()
assert not any(key.startswith(("biovideoagent.legacy", "evals.", "tests.")) for key in sys.modules)
from biovideoagent import BiologyExpertAgent
assert BiologyExpertAgent.__name__ == "BiologyExpertAgent"
"""
    subprocess.run([sys.executable, "-IB", "-c", program, str(src)], cwd=tmp_path, check=True, timeout=45)


def test_package_entrypoint_and_submodules(tmp_path):
    src = Path(__file__).resolve().parents[2] / "src"
    program = """
import runpy, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from biovideoagent.science.scene import Assembly
from biovideoagent.models.clients import transport
assert Path(transport.__file__).with_name('data').joinpath('GRID.png').is_file()
sys.argv = ['biovideoagent','--request','Look at a leaf','--output','preview','--dry-run']
runpy.run_module('biovideoagent',run_name='__main__')
"""
    run = subprocess.run([sys.executable, "-IB", "-c", program, str(src)], cwd=tmp_path,
                         check=True, text=True, capture_output=True, timeout=45)
    assert '"external_video_submission": false' in run.stdout


def test_console_command_matches_the_import_package():
    import tomllib
    project = tomllib.loads((Path(__file__).resolve().parents[2] / "pyproject.toml").read_text())["project"]
    assert project["name"] == "biovideoagent"
    assert project["scripts"] == {"biovideoagent": "biovideoagent.cli:main"}


def test_contract_help_uses_the_same_entrypoint(capsys):
    import pytest
    from biovideoagent.cli import main
    with pytest.raises(SystemExit) as exc:
        main(["contract", "--help"])
    assert exc.value.code == 0
    assert "biovideoagent contract" in capsys.readouterr().out
