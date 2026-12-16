import numpy as np
from biology_expert.rendering.paint_overlap import overlap_reading


def test_opaque_overlap_versus_touch_containment_and_reviewed_projection():
    back = np.zeros((100, 100), bool)
    back[10:50, 10:50] = True
    front = np.zeros_like(back)
    front[40:60, 5:80] = True
    assert overlap_reading(back, front, .85)["covered_fraction"] == .25
    assert overlap_reading(back, front, .85, allowed=True) is None
    assert overlap_reading(back, front, .1) is None
    assert overlap_reading(back, np.roll(front, 10, axis=0), 1) is None
    assert overlap_reading(back, np.ones_like(back), 1)["covered_fraction"] == 1
    assert overlap_reading(np.ones_like(back), back, 1) is None
