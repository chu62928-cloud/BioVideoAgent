import pytest
from biology_expert.review.annotation_repair import positions, apply_positions, apply_source_edits


def test_moves_only_the_text_position_and_preserves_motion():
    baseline = """class Lesson(Scene):
    def construct(self):
        title = Text("Δ")
        title.move_to([1, 2, 0])
        self.play(dot.animate.shift(RIGHT))
"""
    slots = positions(baseline)
    assert apply_positions(baseline, slots, {"4": [-2, 1]}) == baseline.replace("[1, 2, 0]", "[-2, 1, 0]")
    with pytest.raises(ValueError):
        apply_positions(baseline, slots, {"5": [1, 2]})


def test_source_edits_share_one_baseline_and_reject_overlap():
    baseline = "one\ntwo\nthree\n"
    first = {"first_line": 1, "last_line": 2, "replacement": "new"}
    last = {"first_line": 3, "last_line": 3, "replacement": "end"}
    assert apply_source_edits(baseline, [last, first]) == "new\nend\n"
    with pytest.raises(ValueError):
        apply_source_edits(baseline, [first, first])
