"""Serialize sandbox launches sharing the sandbox UID process quota across pytest workers."""
import fcntl
import os
import tempfile
from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def sandbox_process_quota(monkeypatch):
    from biology_expert.rendering import diagram_renderer
    original = diagram_renderer.subprocess.run
    def guarded(args=None, *rest, **kwargs):
        if not isinstance(args,(tuple,list)) or not any(Path(str(x)).name=="sandbox_exec.py" for x in args[:2]):
            return original(args,*rest,**kwargs)
        lock = Path(tempfile.gettempdir()) / f"biovideo-pytest-sandbox-{os.getuid()}.lock"
        with lock.open("a") as handle:
            fcntl.flock(handle,fcntl.LOCK_EX)
            return original(args,*rest,**kwargs)
    monkeypatch.setattr(diagram_renderer.subprocess,"run",guarded)


@pytest.fixture
def frozen_local_span_plugin(tmp_path):
    """Load a historical module through an isolated fixture registry."""
    import json
    from biology_expert.harness.archetypes import ArchetypeRegistry
    from biology_expert.evolution.evolved_runtime import DEFAULT_PRIMITIVES

    manifest = json.loads((DEFAULT_PRIMITIVES/"registry_manifest.json").read_text())
    name = "paired_local_span_growth"
    record = next(row for row in manifest["primitives"] if row["name"] == name)
    filename = record["module_file"]
    (tmp_path/filename).write_bytes((DEFAULT_PRIMITIVES/filename).read_bytes())
    isolated = manifest | {"primitives":[record | {"status":"staging"}]}
    (tmp_path/"registry_manifest.json").write_text(json.dumps(isolated))
    return ArchetypeRegistry(include_staging=True, primitive_dir=tmp_path).plugins[name]
