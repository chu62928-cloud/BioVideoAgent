import argparse
import json
import os
import sys
from pathlib import Path


TASK_DEFAULTS = {
    "duration": 30, "audience": "grades 10-12", "language": "en",
    "backend": "auto", "workflow": "agent", "require_mixed": False,
}


def inherit_task_options(args, existing):
    for key, default in TASK_DEFAULTS.items():
        if getattr(args, key) is None:
            setattr(args, key, (existing or {}).get(key, default))
    if args.request is None and existing:
        args.request = existing["request"]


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
    parser.add_argument("--duration", type=int)
    parser.add_argument("--audience")
    parser.add_argument("--language")
    parser.add_argument("--backend", choices=["auto", "manim"])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--budget", type=int)
    parser.add_argument("--scene-max-duration", type=int, choices=range(5, 11))
    parser.add_argument("--workflow", choices=["agent", "fixed"])
    parser.add_argument("--render-strategy",choices=["auto","grounded_schematic","natural_motion"])
    parser.add_argument("--engine", choices=["v5.1", "v6"], help=argparse.SUPPRESS)
    parser.add_argument("--require-mixed", action=argparse.BooleanOptionalAction, default=None)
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

    existing = load(task_path) if args.resume else None
    if args.resume and not existing:
        parser.error("--resume requires an existing task.json in --output")
    inherit_task_options(args, existing)
    if not args.request or not args.request.strip():
        parser.error("--request is required for a new task")
    engine = args.engine or (existing.get("engine", "v5.1") if existing else
                             ("v6" if 15 <= args.duration <= 40 and args.workflow == "agent" else "v5.1"))
    duration_range, max_budget = ((15, 40), 150) if engine == "v6" else ((6, 120), 10)
    budget = (args.budget if args.budget is not None else
              existing.get("budget", max_budget) if existing else min(max_budget, 40))
    if not duration_range[0] <= args.duration <= duration_range[1] or not 1 <= budget <= max_budget:
        parser.error(f"Expected duration {duration_range[0]}–{duration_range[1]}, "
                     f"text requests 1–{max_budget}")
    if args.require_mixed and (engine != "v6" or args.backend != "auto"):
        parser.error("--require-mixed needs automatic routing in the evidence-driven workflow")
    if engine == "v6" and args.workflow != "agent":
        parser.error("Use --workflow agent for evidence-driven lessons")
    task = {key: getattr(args, key) for key in
            ("request", "duration", "audience", "language", "backend", "workflow")}
    task["budget"] = budget
    if engine == "v6":
        strategy=args.render_strategy or (existing or {}).get("render_strategy","auto")
        if strategy!="auto" or not existing or "render_strategy" in existing:
            task["render_strategy"]=strategy
        task.update(engine=engine, require_mixed=args.require_mixed)
        overrides = (existing or {}).get("budget_overrides", {}) | limit_overrides(args)
        if overrides:
            task["budget_overrides"] = overrides
        cutoff = args.scene_max_duration or (existing or {}).get("scene_max_duration")
        if cutoff:
            task["scene_max_duration"] = cutoff
    elif limit_overrides(args):
        parser.error("Provider quota overrides require the evidence-driven workflow")
    budget_update = bool(existing and engine == "v6" and
                         all(task.get(k) == existing.get(k) for k in task.keys() | existing.keys()
                             if k not in {"budget", "budget_overrides"})
                         and task["budget"] >= existing["budget"]
                         and all(value >= existing.get("budget_overrides", {}).get(key, 0)
                                 for key, value in task.get("budget_overrides", {}).items()))
    if existing and task != existing and not budget_update:
        changed = ", ".join(sorted(key for key in task.keys() | existing.keys()
                                   if task.get(key) != existing.get(key)))
        parser.error("Resume configuration differs from task.json in: " + changed)
    if engine == "v6" and cutoff and not any(5*n <= args.duration <= cutoff*n for n in (3, 4)):
        parser.error("--duration cannot be split under --scene-max-duration")
    if args.freeze_only and engine != "v6":
        parser.error("--freeze-only requires the evidence-driven workflow")
    if args.dry_run:
        preview = task.copy()
        if not args.resume and args.engine is None:
            preview.pop("engine", None)
        print(json.dumps(preview | {"external_video_submission": False}, ensure_ascii=False))
        return

    import fcntl

    root.mkdir(exist_ok=True, parents=True)
    if engine == "v6" and not args.freeze_only:
        from biovideoagent.workflows.preflight import preflight_env_check
        preflight_env_check(root, task)
    with (root / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if task_path.exists() and (not args.resume or (existing if budget_update else task) != load(task_path)):
            raise ValueError("Existing task: resume with identical configuration")
        if budget_update and task != existing:
            with (root / "budget_updates.jsonl").open("a") as stream:
                stream.write(json.dumps({"before": existing, "after": task}) + "\n")
        save(task_path, task)
        evidence = root / "evidence.json"
        if args.evidence_cache and not evidence.exists():
            save(evidence, load(args.evidence_cache))
        if args.freeze_only:
            from biovideoagent.workflows.lesson import LessonRun
            from biovideoagent.agents.researcher import freeze_facts
            lesson = LessonRun(root, task)
            facts = freeze_facts(root, task, lesson.ask, lesson.state.event)
            print(json.dumps({"claims": facts["claims"]}, ensure_ascii=False))
            return
        if engine == "v6":
            from biovideoagent.workflows.lesson import LessonRun
            result = LessonRun(root, task).run()
        else:
            from biovideoagent.legacy.agent import BiologyExpertAgent
            from biovideoagent.models.providers import ModelGateway
            gateway = ModelGateway(root / "calls", {"deepseek": budget, "qwen": 2},
                                   qwen_profile={"include_grid": False, "max_completion_tokens": 4200,
                                                 "thinking_budget": 1024})
            result = BiologyExpertAgent(root, gateway).generate_video(task)
        print(json.dumps(result, ensure_ascii=False))
