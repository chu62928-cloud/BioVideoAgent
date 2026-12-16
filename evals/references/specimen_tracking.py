"""Verify a subject-bound landmark across ordered reference frames."""
import numpy as np
from PIL import Image
import cv2

ANCHOR_PROMPT = """Locate a distinctive stable landmark ON the individual described below in this
single frame. Return JSON {"box":[left,top,right,bottom]} in normalized 0..1000 coordinates.
Use a textured part of the specimen with enough visible contour to identify it. Exclude other
specimens, arrows, text, background and the growing or folding tip. Choose a compact region
roughly one quarter to one half of the subject width. If ambiguous return {"box":null}."""


def exposure_match(previous, current, region):
    """Cross-check local texture and scene layout across a large exposure change."""
    levels = sorted((float(previous.mean()), float(current.mean())))
    if levels[1] < 2 * max(1, levels[0]):
        return False
    height, width = previous.shape
    x, y, right, bottom = [round(v * size / 1000) for v, size in zip(region, (width, height, width, height))]
    def correlation(x, y, right, bottom):
        x, y = max(0, x), max(0, y)
        right, bottom = min(width, right), min(height, bottom)
        patch = previous[y:bottom, x:right]
        if min(patch.shape) < 8 or patch.std() < 3:
            return 0.
        area = current[max(0,y-8):bottom+8, max(0,x-8):right+8]
        return float(cv2.matchTemplate(area, patch, cv2.TM_CCOEFF_NORMED).max())
    return (correlation(x, y, right, bottom) >= 0.60 and
            correlation(width//12, height//12, width-width//12, height-height//12) >= 0.80)


def track(paths, box):
    """Track the target area from the claimed before frame to the claimed after frame."""
    if (not isinstance(box, list) or len(box) != 4
            or any(type(v) is not int or not 0 <= v <= 1000 for v in box)):
        return {"confirmed": False, "reason": "no_landmark_box"}
    detector = cv2.SIFT_create(contrastThreshold=0.008)
    matcher = cv2.BFMatcher()
    steps = []
    previous = None
    for index, path in enumerate(paths):
        with Image.open(path) as image:
            pixels = np.asarray(image.convert("L"))
        if previous is None:
            height, width = pixels.shape
            x, y, right, bottom = [round(v * size / 1000) for v, size in zip(box, (width, height, width, height))]
            w, h = right - x, bottom - y
            if min(w, h) < 8:
                return {"confirmed": False, "reason": "landmark_too_small"}
        elif pixels.shape != (height, width):
            return {"confirmed": False, "reason": "frame_size_changed"}
        points, descriptors = detector.detectAndCompute(pixels, None)
        if previous is not None:
            old_points, old_descriptors, old_pixels = previous
            vectors = {}
            context = {}
            if old_descriptors is not None and descriptors is not None and len(descriptors) >= 2:
                for first, second in matcher.knnMatch(old_descriptors, descriptors, k=2):
                    px, py = old_points[first.queryIdx].pt
                    qx, qy = points[first.trainIdx].pt
                    if first.distance < 0.75 * second.distance and np.hypot(qx-px, qy-py) <= max(width, height)*0.15:
                        context[round(px/3), round(py/3)] = (qx-px, qy-py)
                    if (x - w/2 <= px <= x + 1.5*w and y - h/2 <= py <= y + 1.5*h
                            and first.distance < 0.75 * second.distance
                            and np.hypot(qx-px, qy-py) <= max(width, height)*0.15):
                        vectors[round(px/3), round(py/3)] = (qx-px, qy-py)
            shifts = np.array(list(vectors.values())).reshape(-1, 2)
            if len(shifts):
                median = np.median(shifts, axis=0)
                shifts = shifts[np.linalg.norm(shifts-median, axis=1) <= max(4, min(w, h)*0.2)]
            region = [round(v * 1000 / size) for v, size in zip((x, y, x+w, y+h), (width, height, width, height))]
            if len(shifts):
                dx, dy = np.median(shifts, axis=0)
                x, y = x + dx, y + dy
            # In a dim frame a single local match can survive. Require corroboration
            # from several unique points moving with it in the surrounding shot.
            contextual = 0
            if len(shifts) and context:
                contextual = int(np.sum(np.linalg.norm(np.array(list(context.values())) - [dx, dy], axis=1) <= 5))
            supported = len(shifts) >= 3 or (len(shifts) >= 1 and contextual >= 8)
            exposure = not supported and len(shifts) >= 1 and exposure_match(old_pixels, pixels, region)
            supported = supported or exposure
            steps.append({"pair": [index, index+1], "points": len(shifts), "context_points": contextual,
                          "supported": supported, "exposure_match": exposure, "region": [min(1000, max(0, v)) for v in region]})
        previous = points, descriptors, pixels
    return {"box": box, "steps": steps, "confirmed": bool(steps) and all(s["supported"] for s in steps)}
