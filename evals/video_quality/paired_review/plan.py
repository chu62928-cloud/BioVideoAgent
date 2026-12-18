"""Freeze and execute a matched evaluation schedule. Planning is offline."""
import argparse
import hashlib
import json
import os
import random
import re
import shlex
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

BASELINE = "c709a826c2c7907ca0523ec62c3ac7d1fed1c6e9"
CATEGORIES = ("自然动作", "关系结构", "状态变化")
ARMS = ("baseline", "intervention")
QUOTAS = {
    "--duration": "15", "--budget": "75", "--render-strategy": "auto",
    "--qwen-limit": "16", "--wan-t2i-limit": "6", "--wan-i2v-limit": "4",
    "--keyframe-review-limit": "3", "--video-review-limit": "4",
}


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, data):
    path = Path(path)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def git(repo, *args):
    return subprocess.check_output(["git", "-C", str(repo), *args])


def fingerprint(repo, baseline=None):
    if repo == baseline:
        raise ValueError("Use separate checkouts")
    if baseline is None:
        head = git(repo, "rev-parse", "HEAD").decode().strip()
        files = set(os.fsdecode(git(repo, "ls-files", "-z", "-co", "--exclude-standard")).split("\0"))
        source = repo
        expected = {}
    else:
        head = BASELINE
        expected = {}
        for entry in git(repo, "ls-tree", "-rz", BASELINE).split(b"\0"):
            if entry:
                fields, name = entry.split(b"\t", 1)
                mode, kind, digest = fields.split()
                if kind != b"blob":
                    raise ValueError("Baseline archive requires regular repository files")
                expected[os.fsdecode(name)] = (mode, digest.decode())
        files = set(expected)
        actual = {str(path.relative_to(baseline)) for path in baseline.rglob("*")
                  if path.is_symlink() or path.is_file()}
        if files != actual:
            raise ValueError("Baseline archive contains missing or extra files")
        source = baseline
    result = hashlib.sha256()
    for name in sorted(files - {""}):
        path = source / name
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"Expected a regular source file: {name}")
        mode = b"100755" if path.stat().st_mode & 0o111 else b"100644"
        data = path.read_bytes()
        if expected:
            blob = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
            if (mode, blob) != expected[name]:
                raise ValueError(f"Baseline source differs from {BASELINE}: {name}")
        result.update(os.fsencode(name) + b"\0" + mode + b"\0" + hashlib.sha256(data).digest())
    return {"commit": head, "tree_sha256": result.hexdigest(), "file_count": len(files - {""})}


def validate_suite(topics):
    if len(topics) != 12 or Counter(t["category"] for t in topics) != dict.fromkeys(CATEGORIES, 4):
        raise ValueError("Expected twelve topics, four in each category")
    ids = {t["id"] for t in topics}
    if len(ids) != 12 or not all(re.fullmatch(r"[a-z0-9][a-z0-9-]*", name) for name in ids):
        raise ValueError("Expected unique safe topic IDs")
    pairs = defaultdict(list)
    for topic in topics:
        if not all(isinstance(topic[key], str) and topic[key].strip()
                   for key in ("title", "request", "request_zh", "pair", "condition", "reference", "check")):
            raise ValueError("Each topic needs a request, condition, reference and check")
        pairs[topic["pair"]].append(topic)
    if len(pairs) != 6 or any(len(group) != 2 or group[0]["category"] != group[1]["category"]
                              or group[0]["condition"] == group[1]["condition"] for group in pairs.values()):
        raise ValueError("Expected six within-category condition pairs")


def schedule(topics, seed):
    validate_suite(topics)
    rng = random.Random(seed)
    jobs = []
    for repetition in range(1, 4):
        order = list(topics)
        rng.shuffle(order)
        for topic in order:
            arms = list(ARMS)
            if rng.randrange(2):
                arms.reverse()
            for arm in arms:
                jobs.append({"id": f"{arm}-{topic['id']}-{repetition}", "arm": arm,
                             "topic": topic["id"], "pair": topic["pair"], "category": topic["category"],
                             "repetition": repetition})
    return jobs


def make_plan(args):
    topics = read(args.suite)["topics"]
    jobs = schedule(topics, args.seed)
    intervention, baseline = args.intervention.resolve(), args.baseline.resolve()
    fingerprints = {"baseline": fingerprint(intervention, baseline),
                    "intervention": fingerprint(intervention)}
    plan = {"schema": 1, "suite": str(args.suite.resolve()), "suite_sha256": sha(args.suite),
            "work": str(args.work.resolve()), "seed": args.seed,
            "sources": {"baseline": str(baseline), "intervention": str(intervention)},
            "fingerprints": fingerprints, "quotas": QUOTAS,
            "models": {"DEEPSEEK_MODEL": args.deepseek, "QWEN_MODEL": args.qwen,
                       "final_reviewer": "qwen3.8-max", "wan_t2i": "wan2.6-t2i", "wan_i2v": "wan3.0-video"},
            "cache": "fresh work, evidence, tool caches per job; provider-managed caches may be reused",
            "jobs": jobs}
    write(args.out, plan)
    runner = Path(__file__).resolve()
    with args.commands.open("x", encoding="utf-8") as output:
        output.write("#!/usr/bin/env bash\nset -euo pipefail\n")
        for job in jobs:
            output.write(shlex.join([sys.executable, str(runner), "run", "--plan",
                                     str(args.out.resolve()), "--job", job["id"], "--execute"]) + "\n")


def command_for(plan, job, topic, lesson, *, dry_run=False):
    checkout = Path(plan["sources"][job["arm"]])
    # The frozen baseline predates the Python package and has its own launcher.
    if job["arm"] == "baseline":
        entry = [str(checkout / "generate_biology_video.py")]
    else:
        entry = ["-m", "biovideoagent"]
    command = [sys.executable, *entry, "--output", str(lesson), "--request", topic["request"]]
    for option, value in plan["quotas"].items():
        command.extend((option, value))
    if dry_run:
        command.append("--dry-run")
    return command


def run_job(args):
    plan = read(args.plan)
    if args.job not in {job["id"] for job in plan["jobs"]}:
        raise ValueError("Unknown scheduled job")
    if sha(plan["suite"]) != plan["suite_sha256"]:
        raise ValueError("Frozen suite was changed")
    if plan["jobs"] != schedule(read(plan["suite"])["topics"], plan["seed"]):
        raise ValueError("Schedule differs from the frozen suite and seed")
    intervention = Path(plan["sources"]["intervention"])
    if (fingerprint(intervention) != plan["fingerprints"]["intervention"]
            or fingerprint(intervention, Path(plan["sources"]["baseline"])) != plan["fingerprints"]["baseline"]):
        raise ValueError("Source changed after planning")
    job = next(job for job in plan["jobs"] if job["id"] == args.job)
    topic = next(topic for topic in read(plan["suite"])["topics"] if topic["id"] == job["topic"])
    run = Path(plan["work"]) / job["id"]
    command = command_for(plan, job, topic, run / "lesson", dry_run=not args.execute)
    checkout = Path(plan["sources"][job["arm"]])
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    if job["arm"] == "intervention":
        src = checkout / "src"
        if not (src / "biovideoagent" / "__main__.py").is_file():
            raise ValueError("Missing BioVideoAgent entry point in the intervention checkout")
        env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(src), env.get("PYTHONPATH"))))
    env.pop("BIOVIDEO_INCLUDE_STAGING", None)
    env.update(BIOVIDEO_SANDBOX=str(checkout / "scripts/sandbox_exec.py"))
    if not args.execute:
        subprocess.run(command, env=env, cwd=checkout, check=True)
        return
    if any(env.get(name) != plan["models"][name] for name in ("DEEPSEEK_MODEL", "QWEN_MODEL")):
        raise ValueError("Provider settings must match the frozen models")
    run.parent.mkdir(mode=0o711, parents=True, exist_ok=True)
    run.mkdir(mode=0o711)
    cache, temporary = run / "cache", run / "tmp"
    cache.mkdir()
    temporary.mkdir()
    env.update(TMPDIR=str(temporary), XDG_CACHE_HOME=str(cache), MPLCONFIGDIR=str(cache / "matplotlib"))
    binding = job | {"suite_sha256": plan["suite_sha256"], "source": plan["fingerprints"][job["arm"]],
                     "started": time.time()}
    write(run / "started.json", binding)
    start = time.monotonic()
    with (run / "run.log").open("x", encoding="utf-8") as log:
        result = subprocess.run(command, cwd=checkout, env=env, stdout=log, stderr=subprocess.STDOUT, check=False)
    write(run / "finished.json", binding | {"exit_code": result.returncode,
                                           "elapsed_seconds": time.monotonic() - start})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    plan = commands.add_parser("plan")
    for key in ("suite", "baseline", "intervention", "work", "out", "commands"):
        plan.add_argument("--" + key, required=True, type=Path)
    plan.add_argument("--seed", type=int, default=20261213)
    plan.add_argument("--deepseek", required=True)
    plan.add_argument("--qwen", required=True)
    plan.set_defaults(action=make_plan)
    run = commands.add_parser("run")
    run.add_argument("--plan", required=True, type=Path)
    run.add_argument("--job", required=True)
    run.add_argument("--execute", action="store_true")
    run.set_defaults(action=run_job)
    args = parser.parse_args()
    args.action(args)


if __name__ == "__main__":
    main()
