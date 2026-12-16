"""Join run evidence, two teacher scores and arbitration in a private dashboard."""
import argparse
import html
import math
import statistics
from collections import Counter, defaultdict
from decimal import Decimal, InvalidOperation
from pathlib import Path

if __package__:
    from .plan import ARMS, CATEGORIES, read, sha, write
else:
    from plan import ARMS, CATEGORIES, read, sha, write
if __package__:
    from .teacher import WORDS, consensus
else:
    from teacher import WORDS, consensus


def optional(path, default=None):
    return read(path) if path.is_file() else default


def choose_video(lesson, result, blind):
    named = result.get("video_path")
    path = (lesson / named).resolve() if isinstance(named, str) else None
    main = [(path, result.get("video_sha256"))] if path else []
    if blind.get("video_sha256"):
        main += [(p, blind["video_sha256"]) for p in sorted(lesson.glob("harness_assembly/*.mp4"))]
    for path, bound_sha in main:
        path = path.resolve()
        if path.is_relative_to(lesson) and path.is_file() and bound_sha and sha(path) == bound_sha:
            return str(path), bound_sha
    return None, None


def collect_run(job, topic, work):
    root = work / job["id"]
    lesson = (root / "lesson").resolve()
    started = optional(root / "started.json")
    done = optional(root / "finished.json")
    result = optional(lesson / "result.json", {})
    blind = optional(lesson / "blind_fidelity_report.json", {})
    calls = optional(lesson / "calls/model_calls.json")
    path, digest = choose_video(lesson, result, blind)
    published = bool(path and result.get("release_status") == "VIDEO_APPROVED"
                     and result.get("release_approved") is True and result.get("video_sha256") == digest)
    review = str(blind.get("verdict", "")).lower()
    measured = digest and digest == blind.get("video_sha256") and review in {"pass", "fail"}
    uninterrupted = result.get("release_status") in {"VIDEO_APPROVED", "CAPABILITY_GAP", "BLIND_FIDELITY_FAILED"}
    failure = result.get("failure") or {}
    codes = {result.get("release_status"), failure.get("reason"), failure.get("type")}
    if codes & {"SERVICE_INTERRUPTED", "BLIND_FIDELITY_UNMEASURED", "AMBIGUOUS_SUBMISSION"} and (
            codes & {"SERVICE_INTERRUPTED", "AMBIGUOUS_SUBMISSION"} or blind.get("provider_error")):
        service = True
    else:
        service = False if done and uninterrupted else None
    retry_values = [row.get("transport_retries") for row in calls] if calls is not None else []
    retries = sum(retry_values) if calls is not None and all(type(value) is int for value in retry_values) else None
    return job | {key: topic[key] for key in ("request_zh", "reference", "check")} | {
        "started": started is not None, "finished": done is not None, "published": published,
        "run_status": result.get("release_status") or ("缺少任务结果" if done else "执行中或启动后中断" if started else "未启动"),
        "video": path, "video_sha256": digest, "system_review": review if measured else "unmeasured",
        "service_interrupted": service, "elapsed_seconds": done.get("elapsed_seconds") if done else None,
        "queue_seconds": None, "cost_cny": None, "transport_retries": retries,
        "exit_code": done.get("exit_code") if done else None,
        "model_calls": len(calls) if calls is not None else None,
    }


def apply_observations(records, observations):
    indexed = {row["id"]: row for row in records}
    seen = set()
    for update in observations:
        row = indexed[update["id"]]
        if not row["started"] or update["id"] in seen:
            raise ValueError("补充记录必须对应已开始任务且不得重复")
        if not isinstance(update.get("source"), str) or not update["source"].strip():
            raise ValueError("需注明时延、服务中断或费用的记录来源")
        seen.add(update["id"])
        if set(update) - {"id", "source", "service_interrupted", "queue_seconds", "cost_cny"}:
            raise ValueError("补充记录含未知字段")
        for key in ("queue_seconds", "cost_cny"):
            if update.get(key) is not None:
                value = finite_decimal(update[key])
                row[key] = str(value)
        if update.get("service_interrupted") is not None:
            if type(update["service_interrupted"]) is not bool:
                raise ValueError("服务中断必须为布尔值")
            row["service_interrupted"] = update["service_interrupted"]
        row["observation_source"] = update["source"]


def collect(args):
    plan = read(args.plan)
    if sha(plan["suite"]) != plan["suite_sha256"]:
        raise ValueError("题单摘要不匹配")
    topics = {topic["id"]: topic for topic in read(plan["suite"])["topics"]}
    records = [collect_run(job, topics[job["topic"]], Path(plan["work"])) for job in plan["jobs"]]
    if args.observations:
        apply_observations(records, read(args.observations))
    write(args.out, {"scope": "paired", "plan_sha256": sha(args.plan), "records": records})


def finite_decimal(raw):
    try:
        value = Decimal(str(raw))
    except InvalidOperation as error:
        raise ValueError("计量必须使用数值") from error
    if not value.is_finite() or value < 0:
        raise ValueError("计量必须为有限非负数")
    return value


def proportion(numerator, denominator, pending=0):
    values = {"n": numerator, "d": denominator,
              "rate": numerator / denominator if denominator and not pending else None}
    if pending:
        values["pending"] = pending
    return values


def distribution(rows, field):
    values = sorted(float(finite_decimal(row[field])) for row in rows if row.get(field) is not None)
    return {"known": len(values), "total": len(rows),
            "p50": statistics.median(values) if values else None,
            "p95": values[math.ceil(len(values) * 0.95) - 1] if values else None}


def task_result(row):
    if not row["finished"]:
        return "待定"
    if not row["published"]:
        return "未过"
    return {"qualified": "通过", "severe": "未过", "gray": "待定"}.get(row["human"], "待定")


def summarize(rows):
    started = [row for row in rows if row["started"]]
    measured = [row for row in started if row["system_review"] in {"pass", "fail"}]
    clips = [row for row in started if row.get("video")]
    released = [row for row in started if row["published"]]
    severe = [row for row in clips if row["human"] == "severe"]
    qualified = [row for row in clips if row["human"] == "qualified"]
    severe_release = sum(row["human"] == "severe" for row in released)
    human_release = sum(row["human"] in {"qualified", "severe", "gray"} for row in released)
    independent = sum(task_result(row) == "通过" for row in started)
    pending = sum(task_result(row) == "待定" for row in started)
    unknown_service = sum(row["service_interrupted"] is None for row in started)
    costs = [finite_decimal(row["cost_cny"]) for row in started if row.get("cost_cny") is not None]
    cost_sum = sum(costs, Decimal(0)) if costs else None
    total = cost_sum if costs and len(costs) == len(started) else None
    rates = {
        "启动": proportion(len(started), len(rows)),
        "自动交付": proportion(len(released), len(started)),
        "独立合格交付": proportion(independent, len(started), pending),
        "复核错片放行": proportion(sum(row["system_review"] == "pass" for row in severe), len(severe)),
        "复核好片误拒": proportion(sum(row["system_review"] == "fail" for row in qualified), len(qualified)),
        "已知严重错片中未测": proportion(sum(row not in measured for row in severe), len(severe)),
        "已知合格片中未测": proportion(sum(row not in measured for row in qualified), len(qualified)),
        "复核未测（全部启动任务）": proportion(len(started) - len(measured), len(started)),
        "复核未测（已有片）": proportion(sum(row not in measured for row in clips), len(clips)),
        "交付片中严重错误（已完成人审）": proportion(severe_release, human_release),
        "交付片中已知严重错误（全部交付，观测下限）": proportion(severe_release, len(released)),
        "交付片人审覆盖": proportion(human_release, len(released)),
        "人审灰区": proportion(sum(row["human"] == "gray" for row in clips), len(clips)),
        "人审待定": proportion(sum(row["human"] is None for row in clips), len(clips)),
        "服务中断": proportion(sum(row["service_interrupted"] is True for row in started), len(started), unknown_service),
        "服务中断状态未知": proportion(sum(row["service_interrupted"] is None for row in started), len(started)),
    }
    return {
        "rates": rates, "status": dict(Counter(row["run_status"] for row in rows)),
        "distributions": {key: distribution(started, field) for key, field in (
            ("端到端时延（秒）", "elapsed_seconds"), ("队列等待（秒）", "queue_seconds"),
            ("传输层重试（次）", "transport_retries"), ("模型请求记录（条）", "model_calls"))},
        "cost": {"billed_known": len(costs), "started": len(started), "qualifying_videos": None if pending else independent,
                 "known_subtotal_cny": str(cost_sum) if cost_sum is not None else None,
                 "total_cny": str(total) if total is not None else None,
                 "per_qualified_cny": str(total / independent) if total is not None and independent and not pending else None},
    }


def reliability(rows):
    by_topic = defaultdict(dict)
    for row in rows:
        key = (row["topic"], row["pair"], row["category"])
        label = (row["arm"], row["repetition"])
        if label in by_topic[key]:
            raise ValueError("题目、流程与重复次数必须唯一")
        by_topic[key][label] = task_result(row)
    topics = []
    for (topic, pair, category), results in sorted(by_topic.items()):
        if set(results) != {(arm, repetition) for arm in ARMS for repetition in range(1, 4)}:
            raise ValueError("每道题两个流程各需保留三个计划位置")
        arms = {arm: [results[arm, repetition] for repetition in range(1, 4)] for arm in ARMS}
        topics.append({"topic": topic, "pair": pair, "category": category, **arms})

    def counts(selected):
        output = {}
        for arm in ARMS:
            runs = [topic[arm] for topic in selected]
            all_pass = sum(row.count("通过") == 3 for row in runs)
            any_pass = sum("通过" in row for row in runs)
            pending_all = sum("未过" not in row and "待定" in row for row in runs)
            pending_any = sum("通过" not in row and "待定" in row for row in runs)
            output[arm] = {"all_three": proportion(all_pass, len(runs), pending_all),
                           "at_least_one": proportion(any_pass, len(runs), pending_any),
                           "all_three_pending": pending_all, "at_least_one_pending": pending_any}
        duos = [pair for topic in selected for pair in zip(topic["baseline"], topic["intervention"])]
        output["paired_runs"] = {
            "baseline_only": duos.count(("通过", "未过")),
            "intervention_only": duos.count(("未过", "通过")),
            "both_pass": duos.count(("通过", "通过")),
            "neither_pass": duos.count(("未过", "未过")),
            "pending": sum("待定" in duo for duo in duos),
            "scheduled": len(duos),
        }
        return output

    return {"topics": topics, "overall": counts(topics),
            "categories": {cat: counts([topic for topic in topics if topic["category"] == cat]) for cat in CATEGORIES}}


def dashboard_data(records, mapping, a=None, b=None, c=None):
    resolved, disputed, agreement = consensus(mapping, a, b, c)
    rows = []
    items = {clip["record"]: clip for clip in mapping["clips"]}
    if len(items) != len(mapping["clips"]):
        raise ValueError("盲标映射内有重复样本")
    if set(items) != {row["id"] for row in records["records"] if row.get("video")}:
        raise ValueError("盲标映射必须覆盖该结果表的全部可播样本")
    for row in records["records"]:
        item = items.get(row["id"])
        if item and row["video_sha256"] != item["source_sha256"]:
            raise ValueError("成片与教师样本校验码不一致")
        verdict = resolved.get(row["id"], {}).get("verdict")
        rows.append({key: row[key] for key in (
            "id", "topic", "arm", "started", "finished", "published", "run_status", "system_review",
            "service_interrupted", "elapsed_seconds", "queue_seconds", "cost_cny", "transport_retries", "model_calls",
        )} | {"video": bool(row.get("video")), "human": verdict, "blind_id": item["id"] if item else None,
               "pair": row.get("pair"), "category": row.get("category"), "repetition": row.get("repetition"),
               "observation_source": row.get("observation_source"), "exit_code": row.get("exit_code")})
    paired = records["scope"] == "paired"
    return {"scope": records["scope"], "summary": summarize(rows), "records": rows,
            "teacher": {"clips": len(items), "double_scored": len(items) if a is not None else 0,
                        "agreement": agreement, "disagreements": len(disputed),
                        "arbitration_pending": len(disputed) if c is None else 0, "decisions": resolved},
            "arms": {arm: summarize([row for row in rows if row["arm"] == arm]) for arm in ARMS} if paired else {},
            "reliability": reliability(rows) if paired else None}


def text(value):
    return html.escape(str(value if value is not None else "未知"))


def table(headers, rows):
    cells = "".join("<tr>" + "".join(f"<td>{text(value)}</td>" for value in row) + "</tr>" for row in rows)
    return ("<div class='scroll'><table><thead><tr>" + "".join(f"<th>{text(key)}</th>" for key in headers)
            + "</tr></thead><tbody>" + cells + "</tbody></table></div>")


def show_rate(rate):
    if rate.get("pending"):
        return f"待定 {rate['pending']} 项（已确认 {rate['n']} 项，共 {rate['d']} 项）"
    number = rate["rate"]
    return f"{rate['n']}/{rate['d']}" + (f"（{number:.1%}）" if number is not None else "（无分母）")


def page(data):
    sides = {"baseline": "基线流程", "intervention": "新流程", "historical": "历史回放"}
    verdicts = {"pass": "通过", "fail": "拒绝", "unmeasured": "未测"}
    basis = "配对试验" if data["scope"] == "paired" else "历史回放"
    teacher = data["teacher"]
    overview = [
        f"<h1>教学视频评测 · {basis}</h1>",
        "<p>任务级交付和独立教师合格以全部已启动任务为分母。自动复核与最后发布分别统计。"
        "人审灰区和服务中断均单列。以下时延为执行过程实测，百分位只在有记录的任务内计算。</p>",
        f"<p>教师可播样本 {teacher['clips']} 条，双人完成 {teacher['double_scored']} 条，"
        f"评分一致 {teacher['agreement']} 条，分歧 {teacher['disagreements']} 条，"
        f"待仲裁 {teacher['arbitration_pending']} 条。</p>",
    ]
    if data["scope"] == "historical":
        overview.append("<p>本批从历史获批影片中选取，用于复核已发布内容。自动交付比例只描述入选样本。</p>")
    if fingerprints := data.get("input_sha256"):
        overview.append("<details><summary>输入文件校验码</summary>"
                        + table(("输入", "SHA-256"), fingerprints.items()) + "</details>")
    if teacher["double_scored"] == 0:
        overview.append("<p>双人盲标待进行，人工分母为零的指标暂不可估计。</p>")
    for arm, summary in {"合计": data["summary"], **data["arms"]}.items():
        overview.append(f"<h2>{sides.get(arm, arm)}</h2>")
        overview.append(table(("指标", "分子/分母"), ((key, show_rate(rate)) for key, rate in summary["rates"].items())))
        overview.append(table(("运行终态", "任务数"), summary["status"].items()))
        overview.append(table(("运行指标", "记录数/启动数", "中位数", "第 95 百分位"), (
            (key, f"{d['known']}/{d['total']}", f"{d['p50']:.3g}" if d["p50"] is not None else None,
             f"{d['p95']:.3g}" if d["p95"] is not None else None)
            for key, d in summary["distributions"].items())))
        bill = summary["cost"]
        overview.append(table(("账单覆盖", "已核费用小计（元）", "全批总费用（元）", "独立合格交付数", "每部独立合格片（元）"),
                              [(f"{bill['billed_known']}/{bill['started']}", bill["known_subtotal_cny"],
                                bill["total_cny"], bill["qualifying_videos"],
                                "待定" if bill["qualifying_videos"] is None else
                                "无合格交付" if bill["qualifying_videos"] == 0 else bill["per_qualified_cny"])]))
    if series := data["reliability"]:
        overview.append("<h2>按题统计三次可靠性</h2><p>通过须同时满足自动交付和教师独立合格。"
                        "题数为分母，括号中的待定题仍可能改变分子。成对运行比较使用同题同次，重复用于描述波动。</p>")
        groups = {"全部题目": series["overall"]} | series["categories"]
        overview.append(table(("题型", "流程", "三次均过", "均过待定", "至少一次通过", "至少一次待定"), (
            (name, sides[arm], show_rate(group[arm]["all_three"]), group[arm]["all_three_pending"],
             show_rate(group[arm]["at_least_one"]), group[arm]["at_least_one_pending"])
            for name, group in groups.items() for arm in ARMS)))
        overview.append(table(("题型", "仅基线过", "仅新流程过", "均过", "均未过", "待定", "应配对次数"), (
            (name, *(group["paired_runs"][key] for key in
                     ("baseline_only", "intervention_only", "both_pass", "neither_pass", "pending", "scheduled")))
            for name, group in groups.items())))
        overview.append(table(("题号", "条件对", "类别", "基线三次", "新流程三次"), (
            (topic["topic"], topic["pair"], topic["category"], " / ".join(topic["baseline"]),
             " / ".join(topic["intervention"])) for topic in series["topics"])))
    overview.append("<h2>逐任务记录</h2>")
    overview.append(table(("任务", "流程", "运行终态", "已交付", "自动复核", "人工结果", "服务中断", "耗时（秒）", "重试", "费用（元）"), (
        (row["id"], sides[row["arm"]], row["run_status"], "是" if row["published"] else "否",
         verdicts[row["system_review"]], WORDS.get(row["human"], "待定"),
         ("是" if row["service_interrupted"] else "否") if row["service_interrupted"] is not None else None,
         row["elapsed_seconds"], row["transport_retries"], row["cost_cny"]) for row in data["records"])))
    return """<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport"
content="width=device-width, initial-scale=1"><title>教学视频评测</title><style>
body{margin:0;background:#f0f6f2;color:#192f36;font:16px/1.6 system-ui,"Microsoft YaHei",sans-serif}
main{max-width:1100px;margin:auto;padding:24px clamp(12px,4vw,48px);background:white}h2{border-top:1px solid #cddfd8;padding-top:20px;margin-top:28px}
.scroll{overflow:auto;margin:10px 0 24px}table{border-collapse:collapse;width:100%;font-size:14px}th,td{text-align:left;padding:8px 12px;border-bottom:1px solid #dae6e1}th{background:#174b4d;color:white}tr:nth-child(even){background:#f2f8f6}
</style></head><body><main>""" + "\n".join(overview) + "</main></body></html>\n"


def report(args):
    records = read(args.records)
    mapping = read(args.mapping) if args.mapping else {"clips": []}
    received = [read(path) if path else None for path in (args.a, args.b, args.c)]
    data = dashboard_data(records, mapping, *received)
    data["input_sha256"] = {key: sha(path) for key, path in (
        ("records", args.records), ("mapping", args.mapping), ("reviewer_a", args.a),
        ("reviewer_b", args.b), ("arbitration", args.c)) if path}
    args.out.mkdir(mode=0o700)
    write(args.out / "dashboard.json", data)
    (args.out / "dashboard.html").write_text(page(data), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(required=True)
    collector = modes.add_parser("collect")
    collector.add_argument("--observations", type=Path)
    collector.add_argument("--plan", required=True, type=Path)
    collector.add_argument("--out", required=True, type=Path)
    collector.set_defaults(action=collect)
    dashboard = modes.add_parser("dashboard")
    dashboard.add_argument("--records", required=True, type=Path)
    dashboard.add_argument("--out", required=True, type=Path)
    for arg in ("mapping", "a", "b", "c"):
        dashboard.add_argument("--" + arg, type=Path)
    dashboard.set_defaults(action=report)
    args = parser.parse_args()
    args.action(args)


if __name__ == "__main__":
    main()
