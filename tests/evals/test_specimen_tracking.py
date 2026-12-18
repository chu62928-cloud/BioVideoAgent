import numpy as np
from PIL import Image
from evals.references.localize_event import review_frames


def test_switch_breaks_measured_identity_despite_positive_model(tmp_path):
    rng = np.random.default_rng(124)
    base, replacement = (rng.integers(0, 240, (96, 96), dtype=np.uint8) for _ in range(2))
    paths = []
    for i, pixels in enumerate((base, np.roll(base, 2, axis=1), replacement, replacement)):
        path = tmp_path / f"{i}.png"
        Image.fromarray(pixels).save(path)
        paths.append(path)
    reply = dict(before=1, during=2, after=4, ordered_event=True, same_individual=True, landmark="seed notch")
    def anchor(*args, context):
        return {"box": [300, 300, 600, 600]}
    result = review_frames(reply, list(range(4)), paths, "seed growth", anchor)
    assert not result["match"] and result["identity"]["failed_pair"] == [2, 3]


def test_switch_before_model_window_is_still_checked(tmp_path):
    rng = np.random.default_rng(32)
    paths = []
    for i in range(5):
        if i <= 1:
            base = rng.integers(0, 240, (128, 128), dtype=np.uint8)
        path = tmp_path / f"{i}.png"
        Image.fromarray(np.roll(base, i, axis=0)).save(path)
        paths.append(path)
    reply = dict(before=2, during=3, after=5, ordered_event=True, same_individual=True, landmark="notch")
    result = review_frames(reply, list(range(5)), paths, "growth", lambda *args, context: {"box": [250,250,750,750]})
    assert not result["match"] and result["identity"]["failed_pair"] == [1, 2]
    still = review_frames(reply, list(range(5)), [paths[-1]] * 5, "growth", None)
    assert still["identity"]["reason"] == "repeated_frames"
