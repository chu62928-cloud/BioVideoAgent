from evals.references.localize_event import window


def test_window_requires_distinct_ordered_frames_and_one_subject():
    frames = ["initial", "partial", "final"]
    valid = dict(before=1, during=2, after=3, same_individual=True, ordered_event=True, landmark="central seed")
    assert window(valid, frames) == frames
    for change in ({"after": 2}, {"before": True}, {"after": 4}, {"same_individual": False}, {"landmark": ""}):
        assert window(valid | change, frames) == []
