import numpy as np
import pytest
from PIL import Image

from biology_expert.review.relative_width import contract_error, edge_width
from biology_expert.workflows.lesson import _repaired_check


def test_pixel_edge_refinement():
    pixels = np.full((80, 400, 3), 160, dtype=np.uint8)
    pixels[:, 155:245] = 5
    image = Image.fromarray(pixels)
    assert edge_width(image, [390, 609, 500]) == 90
    with pytest.raises(ValueError, match="edge not resolved"):
        edge_width(image, [200, 750, 500])


def test_contract_and_repair_check():
    rule = dict(subject="opening", reference="outer ring", direction="increase", start=0, end=3)
    assert contract_error(rule, 5) is None
    assert contract_error(rule | {"end": 6}, 5)
    assert contract_error(rule | {"direction": "open"}, 5)
    assert contract_error(rule | {"subject": "Outer ring "}, 5)
    assert _repaired_check("MOTION", {"checks": {"relative_width": False}}) == "relative_width"


@pytest.mark.parametrize("sizes, flags, status, defect", [
    ([(80,100),(60,100),(40,100)], {"fixed_framing":True}, "PASS", None),
    ([(80,100),(60,75),(40,50)], {"fixed_framing":True}, "REVISE", "framing_drift"),
    ([(80,100),(50,100),(70,100),(40,100)], {"monotonic":True}, "REVISE", "opposite_motion"),
    ([(80,100),(50,100),(70,100),(40,100)], {}, "PASS", None),
])
def test_motion_and_framing_have_distinct_feedback(sizes, flags, status, defect):
    from biology_expert.review.relative_width import classify
    samples = [dict(subject_px=a, reference_px=b, raw_time_s=i) for i,(a,b) in enumerate(sizes)]
    result = classify(dict(subject="inner", reference="outer", direction="decrease", **flags), samples)
    assert (result["status"], result.get("defect")) == (status, defect)
