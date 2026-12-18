from copy import deepcopy
from types import SimpleNamespace

import pytest
from PIL import Image

from biovideoagent.review import blind_fidelity as review
from biovideoagent.review.blind_sampling import sampling_plan
from biovideoagent.state import digest
from biovideoagent.workflows.artifacts import load

SCENES = [{"duration": 4, "states": [{"start": 0, "end": 4}]},
          {"duration": 2, "events": [{"start": .1, "end": .5}], "symbol_legend": [1]}]
FINDING = {"time_s": 1, "frame_evidence": "One dot on right", "explanation": "A dot moved"}
MOTION = {"summary": "Moved", "findings": [FINDING]}
PASS = {"verdict": "PASS", "failure_types": [], "findings": [], "summary": "Consistent"}


def test_global_local_event_and_cut():
    plan = sampling_plan(SCENES, 6, 30)
    assert len(plan["global"]) == 8
    assert set(plan["global"]) <= set(plan["indices"])
    assert plan["cuts"] == [[119, 120]]
    assert plan["windows"][0]["frames"]["early"] == 30
    assert plan["windows"][1]["frames"] == dict(before=122, first=123, early=126, middle=129,
                                                last=134, after=135)
    assert min(plan["legend_frames"]) == 120
    with pytest.raises(ValueError):
        sampling_plan(SCENES, 8, 30)


@pytest.fixture
def run(tmp_path, monkeypatch):
    movie = tmp_path / "film.mp4"
    movie.write_bytes(b"movie")
    monkeypatch.setattr(review, "probe", lambda _: {"duration": 6, "fps": "30/1"})

    def sheet(items, output, columns, **kwargs):
        rows = (len(items) + columns - 1) // columns
        Image.new("RGB", (640 * columns, 392 * rows), "white").save(output)

    monkeypatch.setattr(review, "contact_sheet", sheet)

    def invoke(*responses, scenes=SCENES):
        replies = iter(responses)
        models = SimpleNamespace(vision=lambda *args, context: next(replies))
        return review.run_blind_fidelity_review(models, movie, "prompt", [], tmp_path, scenes=scenes)
    return invoke


def test_bound_rounds_resist_replay(run, tmp_path):
    report = run(MOTION, PASS)
    sha = report["video_sha256"]
    assert review.bound_pass(report, sha)
    assert not review.bound_pass(PASS | {"video_sha256": sha}, sha)
    for stage in ("motion", "comparison"):
        altered = deepcopy(report)
        altered[stage]["video_sha256"] = "f" * 64
        altered.pop("report_sha256")
        altered["report_sha256"] = digest(altered)
        assert not review.bound_pass(altered, sha, allow_legacy=True)
    assert run() == report
    changed = run(MOTION, PASS, scenes=[{"duration": 6}])
    assert changed["review_input_sha256"] != report["review_input_sha256"]
    (tmp_path / "film.mp4").write_bytes(b"another movie")
    assert run(MOTION, PASS)["video_sha256"] != sha


def test_teacher_record_and_invalid_motion(run, tmp_path):
    invalid = run(PASS, PASS)
    assert invalid["verdict"] == "UNMEASURED"
    record = run(MOTION, PASS | {"verdict": "TEACHER_REVIEW", "findings": [FINDING]})
    assert record["verdict"] == "UNMEASURED" and record["teacher_review_required"]
    assert not review.bound_pass(record, record["video_sha256"])
    path = tmp_path / "teacher_review" / record["video_sha256"] / (record["report_sha256"] + ".json")
    assert load(path) == record


def test_budget_exhaustion_keeps_motion(run, tmp_path):
    from biovideoagent.models.gateway import BudgetExhausted

    def interrupted():
        yield MOTION
        raise BudgetExhausted("limit")

    # A service exception during the comparison must leave an unapproved report.
    def call(*_, context):
        return next(stream)

    stream = interrupted()
    movie = tmp_path / "film.mp4"
    result = review.run_blind_fidelity_review(SimpleNamespace(vision=call), movie, "prompt", [],
                                              tmp_path, scenes=SCENES)
    assert result["verdict"] == "UNMEASURED"
    assert result["motion"]["summary"] == "Moved" and result["summary"] == "limit"
    assert not review.bound_pass(result, digest(movie))


def test_local_seconds_relation_and_entity_fraction_after_cut():
    scene = {"duration": 4, "events": [{"start_s": .5}, {"start_s": 1, "end_s": 2}],
             "observable_contract": {"relations": [{"start_frac": .5, "end_frac": 1}],
                                     "entity_states": {"a": {"events": [{"at_frac": .75}]},
                                                       "b": {"visible": False, "events": [{"at_frac": .2}]}}}}
    plan = sampling_plan([{"duration": 2}, scene], 6, 30)
    assert plan["onsets"] == [{"time": 2.5, "frames": {"before": 74, "at": 75, "after": 76}},
                              {"time": 5, "frames": {"before": 149, "at": 150, "after": 151}}]
    assert [(w["start"], w["end"]) for w in plan["windows"]] == [(0, 2), (3, 4), (4, 6)]
