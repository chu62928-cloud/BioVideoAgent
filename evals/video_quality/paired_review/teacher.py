"""Create private, offline teacher review pages and validate returned forms."""
import argparse
import base64
import json
import random
import secrets
import subprocess
from pathlib import Path

if __package__:
    from .plan import read, sha, write
else:
    from plan import read, sha, write

ROOT = Path(__file__).resolve().parent
DIMENSIONS = ("fact", "picture", "sequence")
MARKS = {"sound", "partial", "missing", "wrong", "uncertain", "na"}
SEVERITIES = {"none", "minor", "major", "uncertain"}
WORDS = {
    "fact": "科学事实", "picture": "画面支持", "sequence": "关键顺序",
    "sound": "符合", "partial": "部分符合", "missing": "缺失", "wrong": "错误",
    "uncertain": "不确定", "na": "不适用", "none": "无明显误导",
    "minor": "轻度误导", "major": "严重误导", "severity": "误导程度",
    "qualified": "合格", "severe": "严重错误", "gray": "灰区",
}


def verdict(mark):
    if mark["severity"] == "major":
        return "severe"
    if mark["severity"] in {"none", "minor"} and all(mark[key] == "sound" for key in ("fact", "picture"))\
            and mark["sequence"] in {"sound", "na"}:
        return "qualified"
    return "gray"


def finish_score(mark):
    if set(mark) != set(DIMENSIONS) | {"severity", "time", "note"}:
        raise ValueError("标注字段不完整")
    if any(mark[key] not in MARKS for key in DIMENSIONS) or mark["severity"] not in SEVERITIES:
        raise ValueError("评分字段无效")
    if any(mark[key] == "na" for key in ("fact", "picture")):
        raise ValueError("科学事实和画面支持适用于全部影片")
    if mark["severity"] == "none" and any(mark[key] == "wrong" for key in DIMENSIONS):
        raise ValueError("有明确错误时请说明误导严重程度")
    if any(not isinstance(mark[key], str) or len(mark[key]) > limit
           for key, limit in (("time", 120), ("note", 3000))):
        raise ValueError("时间和理由字段无效")
    if (verdict(mark) != "qualified" or mark["severity"] != "none") and (
            not mark["time"].strip() or not mark["note"].strip()):
        raise ValueError("有问题或不确定时请填写时间与理由")
    return mark


def make_page(path, batch, role, clips, choices=None):
    options = []
    for clip in clips:
        video = path.parent / "media" / (clip["id"] + ".mp4")
        if sha(video) != clip["sha256"]:
            raise ValueError(f"Blind copy changed: {clip['id']}")
        options.append({key: clip[key] for key in ("id", "sha256", "request_zh", "reference", "check")} | {
            "video": base64.b64encode(video.read_bytes()).decode("ascii"),
            "choices": [] if choices is None else choices[clip["id"]],
        })
    payload = json.dumps({"schema": 1, "batch": batch, "role": role, "clips": options, "words": WORDS},
                         ensure_ascii=False).replace("<", "\\u003c")
    template = (ROOT / "teacher.html").read_text(encoding="utf-8")
    with path.open("x", encoding="utf-8") as output:
        output.write(template.replace("<!--REVIEW_DATA-->", payload))


def stream_hash(source):
    return subprocess.check_output(
        ["ffmpeg", "-nostdin", "-v", "error", "-xerror", "-threads", "2", "-i", str(source), "-map", "0:v:0",
         "-map", "0:a:0?", "-f", "streamhash", "-hash", "sha256", "-"], text=True)


def anonymize(source, output):
    subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-xerror", "-n", "-i", str(source), "-map", "0:v:0",
         "-map", "0:a:0?", "-map_metadata", "-1", "-map_metadata:s", "-1", "-map_chapters", "-1",
         "-c", "copy", "-movflags", "faststart", str(output)], check=True)
    if stream_hash(source) != stream_hash(output):
        raise ValueError("Teacher copy differs from the original video or audio")


def bundle(records, out):
    available = [row for row in records["records"] if row.get("video")]
    if not available or len({row["id"] for row in available}) != len(available):
        raise ValueError("Expected distinct records with playable video")
    out.mkdir(mode=0o700)
    (out / "media").mkdir(mode=0o700)
    clips = []
    for row in available:
        source = Path(row["video"])
        if sha(source) != row["video_sha256"]:
            raise ValueError(f"Video hash mismatch for {row['id']}")
        blind_id = secrets.token_hex(5).upper()
        output = out / "media" / (blind_id + ".mp4")
        anonymize(source, output)
        clips.append({"id": blind_id, "record": row["id"], "sha256": sha(output),
                      "source_sha256": row["video_sha256"],
                      **{key: row[key] for key in ("request_zh", "reference", "check")}})
    batch = secrets.token_hex(12)
    write(out / "private_map.json", {"schema": 1, "batch": batch, "clips": clips})
    for role in ("A", "B"):
        order = clips.copy()
        random.SystemRandom().shuffle(order)
        make_page(out / f"reviewer-{role.lower()}.html", batch, role, order)
    return clips


def validate_scores(mapping, data, role, subset=None):
    if (data.get("schema"), data.get("batch"), data.get("role")) != (1, mapping["batch"], role):
        raise ValueError(f"标注批次或评审员编号不匹配 {role}")
    scores = {}
    expected = {clip["id"]: clip["sha256"] for clip in mapping["clips"]
                if subset is None or clip["id"] in subset}
    name = data.get("reviewer", "")
    if not isinstance(name, str) or not name.strip() or len(name) > 80:
        raise ValueError("请填写有效的评审员编号")
    for row in data["scores"]:
        if row["id"] in scores or row["id"] not in expected or row["sha256"] != expected[row["id"]]:
            raise ValueError("样本编号、文件校验码或条目重复")
        scores[row["id"]] = finish_score(row["mark"])
    if scores.keys() != expected.keys():
        raise ValueError("请完成这一批全部标注")
    return scores


def consensus(mapping, a, b, c=None):
    clips = mapping["clips"]
    if a is None and b is None and c is None:
        return {}, {}, 0
    if a is None or b is None:
        raise ValueError("两位评审的独立结果必须同时提供")
    if a.get("reviewer", "").strip().casefold() == b.get("reviewer", "").strip().casefold():
        raise ValueError("两位独立评审须使用不同个人编号")
    a_scores = validate_scores(mapping, a, "A")
    b_scores = validate_scores(mapping, b, "B")
    differences, agreed = {}, {}
    scoring = (*DIMENSIONS, "severity")
    for clip in clips:
        item = clip["id"]
        marks = [a_scores[item], b_scores[item]]
        if any(marks[0][key] != marks[1][key] for key in scoring):
            differences[item] = marks
        else:
            agreed[clip["record"]] = {"verdict": verdict(marks[0]), "source": "agreement", "marks": marks}
    if c is not None:
        if c.get("reviewer", "").strip().casefold() in {
                entry["reviewer"].strip().casefold() for entry in (a, b)}:
            raise ValueError("仲裁员须使用独立个人编号")
        final = validate_scores(mapping, c, "C", subset=differences)
        for clip in clips:
            if clip["id"] in final:
                mark = final[clip["id"]]
                agreed[clip["record"]] = {"verdict": verdict(mark), "source": "arbitration",
                                          "marks": differences[clip["id"]] + [mark]}
    return agreed, differences, len(clips) - len(differences)


def arbitration(args):
    mapping = read(args.mapping)
    _, differences, _ = consensus(mapping, read(args.a), read(args.b))
    if not differences:
        print("两位评审一致，无需仲裁。")
        return
    subset = [clip for clip in mapping["clips"] if clip["id"] in differences]
    if args.out.resolve().parent != args.mapping.resolve().parent:
        raise ValueError("请在盲标包的工作目录生成仲裁页")
    make_page(args.out, mapping["batch"], "C", subset, differences)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    pack = commands.add_parser("bundle")
    pack.add_argument("--records", required=True, type=Path)
    pack.add_argument("--out", required=True, type=Path)
    pack.set_defaults(action=lambda args: bundle(read(args.records), args.out))
    arbiter = commands.add_parser("arbitrate")
    for option in ("mapping", "a", "b", "out"):
        arbiter.add_argument("--" + option, required=True, type=Path)
    arbiter.set_defaults(action=arbitration)
    args = parser.parse_args()
    args.action(args)


if __name__ == "__main__":
    main()
