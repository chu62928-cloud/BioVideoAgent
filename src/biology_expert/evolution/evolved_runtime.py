"""Hash-pinned primitive adapters. Generated source executes only in the renderer sandbox."""
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
from pathlib import Path

from ..parametric_scene import RasterScene

REPO = Path(__file__).resolve().parents[3]
SANDBOX = REPO / "scripts/sandbox_exec.py"
WORKER = Path(__file__).with_name("evolution_worker.py")
DEFAULT_PRIMITIVES = Path(__file__).resolve().parents[1] / "evolved_primitives"


class SandboxError(ValueError):
    pass


def sandbox_call(source, operation, payload=None, *, video=None, destination=None, primitive_name="candidate"):
    if not primitive_name.isascii() or not primitive_name.isidentifier():
        raise SandboxError("Invalid sandbox module name")
    if not SANDBOX.is_file():
        raise SandboxError("Renderer sandbox is unavailable")
    # The existing launcher confines the job to this root and drops privileges.
    job_root = Path("/root/autodl-tmp/code2biovideo")
    if sys.platform != "linux" or not job_root.is_dir():
        raise SandboxError("Evolved primitives require the configured Linux renderer sandbox")
    with tempfile.TemporaryDirectory(prefix="primitive-sandbox-", dir=job_root) as tmp:
        job = Path(tmp)
        shutil.copytree(REPO / "src", job / "src",
                        ignore=shutil.ignore_patterns("__pycache__", "evolved_primitives"))
        package = job / "src/biology_expert/evolved_primitives"
        package.mkdir()
        (package / (primitive_name + ".py")).write_bytes(source)
        shutil.copyfile(WORKER, job / "worker.py")
        request = dict(payload or {})
        if operation == "verify":
            from .primitive_module import read_primitive_metadata
            metadata = read_primitive_metadata(source.decode())
            request["behavior_probes"] = metadata.get("BEHAVIOR_PROBES")
        (job / "request.json").write_text(json.dumps(request), encoding="utf-8")
        if video is not None:
            shutil.copyfile(video, job / "input.mp4")
        process = subprocess.Popen([sys.executable, str(SANDBOX), str(job), "python",
                                    "worker.py", operation, primitive_name], stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, start_new_session=True, text=True,
                                   errors="replace")
        timeout = 90 if operation == "verify" else 60
        try:
            log, _ = process.communicate(timeout=timeout)
        except subprocess.TimeoutExpired as exc:
            os.killpg(process.pid, signal.SIGKILL)
            process.communicate()
            raise SandboxError(f"Primitive sandbox exceeded {timeout} seconds") from exc
        if process.returncode:
            raise SandboxError(log[-12000:] or f"Sandbox exited with {process.returncode}")
        result = job / "response.json"
        if result.is_symlink() or not result.is_file() or result.stat().st_size > 2_000_000:
            raise SandboxError("Missing or invalid sandbox result")
        try:
            value = json.loads(result.read_text(encoding="utf-8"))
        except (ValueError, OSError) as exc:
            raise SandboxError("Invalid sandbox response JSON") from exc
        if not isinstance(value, dict):
            raise SandboxError("Sandbox result must be an object")
        if destination is not None and operation == "verify":
            destination.mkdir(parents=True, exist_ok=False)
            for name in ("positive.mp4", "frozen.mp4", "reversed.mp4", "blank.mp4", "object_registry.json"):
                path = job / name
                if path.is_file() and not path.is_symlink():
                    shutil.copyfile(path, destination / name)
            probes = job / "behavior_probes"
            if probes.is_dir() and not probes.is_symlink():
                from .behavior_checks import DELAYED_PROBE, PROBE_NAMES
                from .behavior_profiles import SEPARATION_PROBES
                for key in dict.fromkeys((*PROBE_NAMES, DELAYED_PROBE, "reduced_full", "dual_local", *SEPARATION_PROBES)):
                    probe = probes / key
                    if probe.is_dir() and not probe.is_symlink():
                        out = destination / "behavior_probes" / probe.name
                        out.mkdir(parents=True)
                        for name in ("scene.mp4", "object_registry.json"):
                            path = probe / name
                            if path.is_file() and not path.is_symlink():
                                shutil.copyfile(path, out/name)
        elif destination is not None:
            for name in ("diagram_raw.mp4","object_registry.json","diagram_ir.json","diagram_pipeline.json"):
                path = job / name
                if path.is_symlink() or not path.is_file():
                    raise SandboxError(f"Missing sandbox artifact: {name}")
                shutil.copyfile(path, destination / name)
        return value


class SandboxedRasterScene(RasterScene):
    """A pre-rendered raster artifact returned through the ordinary production path."""

    def __init__(self, folder, registry):
        self.folder = folder
        self.registry = registry

    def render(self, folder):
        path = self.folder / "diagram_raw.mp4"
        target = folder / path.name
        if target != path:
            shutil.copyfile(path, target)
        return target


def bind_primitive(source, metadata):
    from ..harness.archetypes import ArchetypePlugin
    from ..harness.visual_limits import legacy_visual_limits

    def validate(ir):
        return sandbox_call(source, "validate", {"ir":ir})

    def compile_ir(ir, scene, folder, ctx):
        registry = sandbox_call(source, "render", {"ir":ir,"scene":scene}, destination=folder)
        return SandboxedRasterScene(folder, registry)

    def audit(video, registry):
        return sandbox_call(source, "audit", {"registry":registry}, video=video)

    from .behavior_checks import DELAYED_PROBE, PROBE_NAMES
    probes = metadata.get("BEHAVIOR_PROBES", {})
    examples = {"default": metadata["EXAMPLE_SPEC"]} | {key: probes[key] for key in (*PROBE_NAMES, DELAYED_PROBE) if key in probes}
    demonstrated_labels = max((len(events) for spec in examples.values()
                               if isinstance(events := spec.get("label_events"), list)), default=0)
    limits = metadata.get("VISUAL_LIMITS") or legacy_visual_limits(demonstrated_labels or 5)
    return ArchetypePlugin(metadata["NAME"],metadata["SUMMARY"],metadata["PROMPT"],
                           validate,compile_ir,audit,metadata["VISUAL_CONVENTIONS"],
                           examples,frozenset(metadata["ALLOWED_FIELDS"]),
                           fixed_layout=True, source_sha256=hashlib.sha256(source).hexdigest(),
                           capabilities=frozenset(metadata.get("CAPABILITIES", ())),
                           visual_limits=limits)
