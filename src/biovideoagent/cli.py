import argparse
import json
import os
import sys
from pathlib import Path

from .workflows.task import BACKENDS, DEFAULTS, STRATEGIES, read_task, validate_task


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["contract"]:
        from .science.contract_cli import main as audit
        return audit(argv[1:])

    parser = argparse.ArgumentParser(
        prog="biovideoagent",
        description="Produce an evidence-grounded biology video lesson.",
        epilog="For offline scientific checks, run biovideoagent contract --help.",
    )
    parser.add_argument("--request", "--topic", dest="request")
    parser.add_argument("--duration", type=int, help="Target length in seconds (15–40, default 30)")
    parser.add_argument("--audience")
    parser.add_argument("--language")
    parser.add_argument("--backend", choices=BACKENDS, help="Use auto for all plugins or manim for diagrams only")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--budget", type=int, help="Text request limit (1–150, default 40)")
    parser.add_argument("--scene-max-duration", type=int, choices=range(5, 11))
    parser.add_argument("--render-strategy", choices=STRATEGIES, help="Restrict the available renderers (default auto)")
    parser.add_argument("--require-mixed", action=argparse.BooleanOptionalAction, default=None,
                        help="Require both natural footage and diagrams with automatic routing")
    parser.add_argument("--evidence-cache", type=Path)
    parser.add_argument("--freeze-only", action="store_true", help="Freeze verified facts and stop before planning")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--include-staging", action="store_true", help="Enable staged primitives for this run")
    parser.add_argument("--dry-run", action="store_true", help="Preview the task as JSON without calling models")
    from biovideoagent.models.gateway import add_limit_arguments, limit_overrides
    add_limit_arguments(parser)
    args = parser.parse_args(argv)
    if args.include_staging:
        os.environ["BIOVIDEO_INCLUDE_STAGING"] = "1"
    root = args.output.resolve()
    task_path = root / "task.json"
    from biovideoagent.workflows.artifacts import load, save

    saved = load(task_path) if args.resume else None
    if args.resume and not saved:
        parser.error("--resume requires an existing task.json in --output")
    try:
        existing = read_task(saved) if args.resume else None
        task = dict(existing or DEFAULTS)
        for key in (*DEFAULTS, "request", "scene_max_duration"):
            if (value := getattr(args, key)) is not None:
                task[key] = value
        if overrides := limit_overrides(args):
            task["budget_overrides"] = task.get("budget_overrides", {}) | overrides
        validate_task(task)
    except ValueError as error:
        parser.error(str(error))

    if existing:
        changed = sorted(key for key in task if task[key] != existing.get(key)
                         and key not in {"budget", "budget_overrides"})
        if task["budget"] < existing["budget"]:
            changed.append("budget")
        if any(task["budget_overrides"][k] < v for k, v in existing.get("budget_overrides", {}).items()):
            changed.append("budget_overrides")
        if changed:
            parser.error("Resume configuration differs from task.json in: " + ", ".join(changed))
    if args.dry_run:
        print(json.dumps(task | {"external_video_submission": False}, ensure_ascii=False))
        return

    import fcntl

    root.mkdir(exist_ok=True, parents=True)
    if not args.freeze_only:
        from biovideoagent.workflows.preflight import preflight_env_check
        preflight_env_check(root, task)
    with (root / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (not args.resume and task_path.exists()) or (args.resume and load(task_path) != saved):
            raise ValueError("Existing task: resume with identical configuration")
        if existing and task != existing:
            with (root / "budget_updates.jsonl").open("a") as stream:
                stream.write(json.dumps({"before": existing, "after": task}) + "\n")
        save(task_path, task)
        evidence = root / "evidence.json"
        if args.evidence_cache and not evidence.exists():
            save(evidence, load(args.evidence_cache))
        from .workflows.lesson import LessonRun
        lesson = LessonRun(root, task)
        if args.freeze_only:
            facts = lesson.research()
            result = {"claims": facts["claims"]}
        else:
            result = lesson.run()
        print(json.dumps(result, ensure_ascii=False))
