"""Run a selected teaching suite through the existing BioVideoAgent CLI."""
import argparse
import hashlib
import json
import re
import sqlite3
import subprocess
import sys
import tempfile
from pathlib import Path

from biovideoagent.workflows.task import DURATION, TEXT_BUDGET

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SUITE = ROOT / "evals/datasets/bio_10_suite.json"


def read(path, default):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else default


def fraction(numerator, denominator):
    return {"passed": numerator, "total": denominator, "rate": numerator / denominator if denominator else None}


def collect(topic, directory, exit_code):
    result = read(directory / "result.json", {})
    board = read(directory / "storyboard.json", {})
    research = read(directory / "research_agent.json", {})
    ledger = read(directory / "calls/model_calls.json", [])
    trajectory = directory / "trajectory.jsonl"
    cut_reviews = 0
    if trajectory.is_file():
        with trajectory.open(encoding="utf-8") as stream:
            cut_reviews = sum(json.loads(line).get("tool_name") == "cut_continuity"
                              for line in stream if line.strip())

    providers = {name: {"calls": 0, "tokens": 0, "calls_without_token_usage": 0}
                 for name in ("deepseek", "qwen", "wan_t2i", "wan_i2v")}
    for call in ledger:
        if call["provider"] not in providers:
            continue
        usage = call.get("usage") or {}
        total = usage.get("total_tokens")
        if total is None and all(type(usage.get(k)) is int for k in ("prompt_tokens","completion_tokens")):
            total = usage["prompt_tokens"] + usage["completion_tokens"]
        row = providers[call["provider"]]
        row["calls"] += 1
        row["tokens"] += total or 0
        row["calls_without_token_usage"] += total is None

    route = [dict(scene_id=s["scene_id"], modality=s.get("modality_route"), plugin=s.get("archetype"))
             for s in board.get("scenes", [])]
    repairs = 0
    database = directory / "harness_state.sqlite"
    if database.is_file():
        with sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True) as db:
            scenes = {sid: (status, contract) for sid, status, contract in db.execute(
                "SELECT scene_id,status,storyboard_scene_sha256 FROM scenes")}
            for entry in route:
                sid = entry["scene_id"]
                status, contract_hash = scenes.get(sid, (None, None))
                attempts = db.execute(
                    "SELECT l0_passed,l1_verdict FROM candidates WHERE scene_id=? AND storyboard_scene_sha256=?",
                    (sid, contract_hash)).fetchall()
                entry.update(status=status, l0_passed=any(l0 for l0, _ in attempts),
                             l1_passed=status == "APPROVED" and any(l0 and l1 == "PASS" for l0, l1 in attempts))
            repairs = db.execute("SELECT COUNT(*) FROM cut_repairs").fetchone()[0]

    release = result.get("release_status", "NO_RESULT")
    video, sha = None, None
    if result.get("release_approved") and release == "VIDEO_APPROVED":
        path = Path(result.get("video_path") or "final_video.mp4")
        path = (directory / path).resolve()
        with path.open("rb") as stream:
            sha = hashlib.file_digest(stream, "sha256").hexdigest()
        if sha != result.get("video_sha256"):
            raise ValueError(f"Published video hash mismatch: {path}")
        video = str(path)
    return dict(topic=topic, run_directory=str(directory), exit_code=exit_code, route=route,
                research_rounds=len(research.get("steps", [])), storyboard_frozen=bool(route),
                l0=fraction(sum(s.get("l0_passed", False) for s in route), len(route)),
                l1=fraction(sum(s.get("l1_passed", False) for s in route), len(route)),
                cut_reviews=cut_reviews, cut_repairs=repairs, release_status=release,
                video_path=video, video_sha256=sha, providers=providers,
                total_tokens=sum(row["tokens"] for row in providers.values()))


def write_reports(out, settings, results):
    summary = {"settings": settings, "topics": results}
    rows = list(results.values())
    approved = sum(row["release_status"] == "VIDEO_APPROVED" for row in rows)
    lines = [
        "# BioVideoAgent Benchmark", "",
        f"{approved}/{len(rows)} lessons published by the automated pipeline.",
        f"Target duration {settings['duration']} s, text-call budget {settings['budget']} per lesson.", "",
        "L0 and L1 rates use all frozen storyboard shots as the denominator. L1 counts shots with an approved candidate. "
        "Token totals include provider-reported usage.", "",
        "| Topic | Plugins | Research rounds | Storyboard | L0 | L1 | Cut reviews / repairs | Release | DeepSeek / Qwen / Wan calls | Tokens |",
        "|---|---|---:|---|---|---|---|---|---|---:|",
    ]
    for row in rows:
        plugins = " → ".join(s["plugin"] or "Unspecified" for s in row["route"]) or "—"
        rates = [f"{row[key]['passed']}/{row[key]['total']}" if row[key]["total"] else "—" for key in ("l0","l1")]
        uses = row["providers"]
        calls = f"{uses['deepseek']['calls']} / {uses['qwen']['calls']} / {uses['wan_t2i']['calls'] + uses['wan_i2v']['calls']}"
        lines.append(f"| {row['topic']} | {plugins} | {row['research_rounds']} | {'Frozen' if row['storyboard_frozen'] else 'Pending'} "
                     f"| {rates[0]} | {rates[1]} | {row['cut_reviews']} / {row['cut_repairs']} | "
                     f"{row['release_status']} | {calls} | {row['total_tokens']:,} |")
    if approved:
        lines.extend(["", "## Published files", ""])
        lines.extend(f"- **{row['topic']}** `{row['video_path']}` · SHA-256 `{row['video_sha256']}`"
                     for row in rows if row["video_path"])
    for name, content in (("benchmark_summary.json", json.dumps(summary, ensure_ascii=False, indent=2)),
                          ("benchmark_report.md", "\n".join(lines))):
        temp = out / (name + ".tmp")
        temp.write_text(content + "\n", encoding="utf-8")
        temp.replace(out / name)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", type=Path, default=DEFAULT_SUITE)
    parser.add_argument("--out", type=Path, help="Directory for live runs and reports")
    parser.add_argument("--list", action="store_true", help="Validate and print selected tasks without launching the producer")
    parser.add_argument("--duration", type=int, default=15)
    parser.add_argument("--budget", type=int, default=75)
    parser.add_argument("--topics", help="Comma-separated topic IDs. Recorded topics are skipped.")
    args = parser.parse_args(argv)
    topics = read(args.suite, {}).get("topics", [])
    if not topics or not all(isinstance(t, dict) and re.fullmatch(r"[a-z0-9][a-z0-9_-]*", t.get("id", ""))
                             and isinstance(t.get("request"), str) and t["request"].strip() for t in topics):
        parser.error("Suite requires topics with safe IDs and nonempty requests")
    by_id = {t["id"]: t for t in topics}
    requested = {topic.strip() for topic in args.topics.split(",")} if args.topics else set(by_id)
    if len(by_id) != len(topics) or requested - by_id.keys() or args.duration not in DURATION or args.budget not in TEXT_BUDGET:
        parser.error("Check unique topic IDs, selected topics, duration and budget")
    if args.list:
        for topic in topics:
            if topic["id"] in requested:
                print(f"{topic['id']}\t{topic['request']}")
        return 0
    if args.out is None:
        parser.error("Supply --out for a live run, or use --list for an offline preview")
    settings = dict(suite_sha256=hashlib.sha256(args.suite.read_bytes()).hexdigest(),
                    duration=args.duration,budget=args.budget,render_strategy="auto")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    previous = read(out / "benchmark_summary.json", {})
    if previous and previous.get("settings") != settings:
        parser.error("Existing summary uses different settings. Select another --out directory.")
    results = previous.get("topics", {})
    for topic in by_id.values():
        sid = topic["id"]
        if sid not in requested or sid in results:
            continue
        attempt = Path(tempfile.mkdtemp(prefix=sid+"-",dir=out))
        attempt.chmod(0o711)
        directory = attempt / "lesson"
        command = [sys.executable, "-m", "biovideoagent",
                   "--output",str(directory),"--request",topic["request"],"--render-strategy","auto",
                   "--duration",str(args.duration),"--budget",str(args.budget)]
        with (attempt / "run.log").open("w", encoding="utf-8") as log:
            completed = subprocess.run(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=False)
        results[sid] = collect(sid,directory,completed.returncode)
        write_reports(out, settings, results)
    write_reports(out,settings,results)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
