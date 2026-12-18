
import pytest

from evals.video_quality.paired_review.plan import ARMS, CATEGORIES, schedule
from evals.video_quality.paired_review.report import apply_observations, reliability, show_rate, summarize
from evals.video_quality.paired_review.teacher import consensus, finish_score


def suite():
    return [
        dict(id=f"q{group}-{i}", category=category, pair=f"p{group}-{i // 2}",
             title="主题", request="request", request_zh="题干", condition=f"c{i}",
             reference="https://example.edu", check="依据")
        for group, category in enumerate(CATEGORIES) for i in range(4)
    ]


def test_schedule_freezes_six_condition_pairs_three_repetitions():
    topics = suite()
    jobs = schedule(topics, 13)
    assert jobs == schedule(topics, 13)
    assert jobs != schedule(topics, 14)
    assert len(jobs) == len({job["id"] for job in jobs}) == 72
    assert {job["pair"] for job in jobs} == {topic["pair"] for topic in topics}
    for first, second in zip(jobs[::2], jobs[1::2]):
        assert (first["topic"], first["repetition"]) == (second["topic"], second["repetition"])
        assert {first["arm"], second["arm"]} == set(ARMS)
    topics[1]["condition"] = topics[0]["condition"]
    with pytest.raises(ValueError, match="condition pairs"):
        schedule(topics, 13)


def questionnaire(role, mark, digest="a", person=None):
    return {"schema": 1, "batch": "batch", "role": role, "reviewer": person or role,
            "scores": [{"id": "blind1", "sha256": digest, "mark": mark}]}


def test_teacher_arbitrates_only_valid_disagreement():
    mapping = {"batch": "batch", "clips": [{"id": "blind1", "record": "r1", "sha256": "a"}]}
    clean = dict(fact="sound", picture="sound", sequence="sound", severity="none", time="", note="")
    serious = clean | dict(sequence="wrong", severity="major", time="00:02", note="时间顺序相反")
    a, b, c = (questionnaire(role, mark) for role, mark in zip("ABC", (clean, serious, serious)))
    final, disputed, agreement = consensus(mapping, a, b)
    assert final == {} and agreement == 0 and list(disputed) == ["blind1"]
    final, _, agreement = consensus(mapping, a, b, c)
    assert final["r1"]["verdict"] == "severe"
    assert final["r1"]["source"] == "arbitration"
    assert final["r1"]["marks"] == [clean, serious, serious]
    assert agreement == 0
    with pytest.raises(ValueError, match="校验码"):
        consensus(mapping, a, questionnaire("B", serious, digest="different"))
    with pytest.raises(ValueError, match="个人编号"):
        consensus(mapping, a, b, questionnaire("C", serious, person="B"))
    with pytest.raises(ValueError, match="请填写时间"):
        finish_score(serious | {"time": ""})
    final, _, agreement = consensus(mapping, a, questionnaire("B", clean))
    assert agreement == 1 and final["r1"]["verdict"] == "qualified"


def test_confusion_rates_do_not_hide_unmeasured_or_unbilled_tasks():
    done = dict(started=True, finished=True, published=True, run_status="APPROVED", video=True,
                service_interrupted=False, human="qualified", system_review="pass")
    samples = [done | {"id": "a"}, done | dict(id="b", human="severe"),
               done | dict(id="c", human="severe", system_review="unmeasured", service_interrupted=True),
               done | dict(id="d", published=False, system_review="fail"),
               done | dict(id="e", published=False, video=False, human=None, system_review="unmeasured",
                           service_interrupted=None)]
    apply_observations(samples, [{"id": "a", "source": "invoice-1", "cost_cny": "0.30"}])
    report = summarize(samples)
    rates = report["rates"]
    assert rates["自动交付"]["n"] == 3 and rates["自动交付"]["d"] == 5
    assert rates["独立合格交付"]["n"] == 1
    assert rates["复核错片放行"]["rate"] == 0.5
    assert rates["复核好片误拒"]["rate"] == 0.5
    assert rates["已知严重错片中未测"]["rate"] == 0.5
    assert rates["复核未测（全部启动任务）"]["rate"] == 0.4
    assert rates["复核未测（已有片）"]["rate"] == 0.25
    assert rates["交付片中严重错误（已完成人审）"]["n"] == 2
    assert rates["服务中断"]["n"] == 1 and rates["服务中断状态未知"]["n"] == 1
    assert rates["服务中断"]["rate"] is None
    pending_review = summarize([done | dict(human=None, cost_cny="1.5"), done | dict(cost_cny="1")])
    rate = pending_review["rates"]["独立合格交付"]
    assert rate == dict(n=1, d=2, pending=1, rate=None)
    assert "待定" in show_rate(rate) and "%" not in show_rate(rate)
    assert pending_review["cost"]["qualifying_videos"] is None
    assert pending_review["cost"]["per_qualified_cny"] is None
    assert report["cost"]["known_subtotal_cny"] == "0.30"
    assert report["cost"]["total_cny"] is None and report["cost"]["per_qualified_cny"] is None


def test_reliability_counts_topics_and_keeps_pending_separate():
    jobs = schedule(suite(), 13)
    all_rows = [job | dict(finished=True, published=True, human="qualified") for job in jobs]
    for row in all_rows:
        if row["topic"] == "q0-0" and row["arm"] == "baseline":
            row["finished"] = False
        if row["topic"] == "q0-1" and row["arm"] == "intervention" and row["repetition"] == 1:
            row["published"] = False
    result = reliability(all_rows)
    assert result["overall"]["baseline"]["all_three"]["n"] == 11
    assert result["overall"]["baseline"]["all_three"]["d"] == 12
    assert result["overall"]["baseline"]["all_three_pending"] == 1
    assert result["overall"]["baseline"]["all_three"]["rate"] is None
    assert result["categories"][CATEGORIES[0]]["intervention"]["all_three"]["n"] == 3
    assert result["overall"]["intervention"]["at_least_one"]["n"] == 12
    assert result["overall"]["paired_runs"] == dict(baseline_only=1, intervention_only=0,
                                                      both_pass=32, neither_pass=0, pending=3, scheduled=36)


def test_complete_bill_even_with_zero_qualifying_deliveries():
    row = {"started": True, "finished": True, "published": False, "run_status": "CAPABILITY_GAP",
           "video": False, "human": None, "system_review": "unmeasured", "service_interrupted": False,
           "cost_cny": "1.25", "elapsed_seconds": 0, "transport_retries": 0}
    report = summarize([row])
    assert report["cost"]["total_cny"] == "1.25"
    assert report["cost"]["qualifying_videos"] == 0 and report["cost"]["per_qualified_cny"] is None
    assert report["distributions"]["传输层重试（次）"]["p95"] == 0
    assert report["distributions"]["队列等待（秒）"]["p95"] is None


def test_matched_jobs_run_the_entrypoint_for_their_own_source(tmp_path):
    from evals.video_quality.paired_review.plan import command_for
    sources = {arm: str(tmp_path / arm) for arm in ARMS}
    def command(arm):
        return command_for({"sources": sources, "quotas": {}}, {"arm": arm},
                           {"request": "A leaf"}, tmp_path, dry_run=True)
    assert command("intervention")[1:3] == ["-m", "biovideoagent"]
    assert command("baseline")[1] == str(tmp_path / "baseline" / "generate_biology_video.py")
