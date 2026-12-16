"""Independent recognition and reference-grounded review of anonymous picture plates."""
import json
import math

from ..state import digest
from ..workflows.artifacts import save

BLIND = """Inspect only the supplied image. Return JSON {identification:string, findings:[{structure,visible_feature,point:[x,y]}],uncertain:string}. Use normalized coordinates from top left. Identify what an unprompted viewer can recognize. Describe concrete outlines, junctions or spatial relationships visible in pixels. If those only suggest generic shapes, explicitly say so. Do not invent anatomical features. Report visible writing separately in a text_cues field."""

REFERENCE = """Image 1 is a textbook reference. For the supplied educational goal and opening viewpoint choose at most four minimally necessary visible landmarks. Return JSON {landmarks:[{id,criterion,reference_point:[x,y]}],optional_details:[string]}. Give unique IDs and normalized coordinates from top left in the whole reference. Focus on recognizable silhouettes, key junctions and relative placement. Fine texture and tiny branches can be optional. Do not put a temporal change into a static opening criterion."""

MATCH = """Image 1 is the unlabeled candidate, image 2 the textbook. Judge ONLY the candidate against the reference criteria and independent blind description. For each criterion provide JSON {identity_recognized:bool,readings:[{id,status:PASS|FAIL|UNMEASURED,point:[x,y],observation:string}]}. Points refer to the whole candidate image with normalized coordinates from top left. Cite the visible feature and location. A generic geometric substitute, disconnected junction, wrong opening pose, or implausible separation can fail even when identity is guessed. Accept an appropriate simple silhouette. If a required feature cannot be located, use UNMEASURED. Set identity_recognized true only if the blind answer identified the principal subject by actual visible features. A caption or color alone is insufficient."""

def valid_point(point):
    return (isinstance(point, list) and len(point) == 2 and
            all(type(v) in (float, int) and math.isfinite(v) and 0 <= v <= 1 for v in point))


def landmark_verdict(criteria, assessment):
    ids = [row["id"] for row in criteria]
    rows = assessment.get("readings")
    if (not ids or len(set(ids)) != len(ids) or not isinstance(rows, list)
            or len(rows) != len(ids) or any(not isinstance(row, dict) for row in rows)
            or {row.get("id") for row in rows} != set(ids)):
        return "UNMEASURED"
    if any(row.get("status") == "FAIL" for row in rows) or assessment.get("identity_recognized") is False:
        return "REVISE"
    if (assessment.get("identity_recognized") is True and all(row.get("status") == "PASS" and
            valid_point(row.get("point")) and isinstance(row.get("observation"), str)
            and row["observation"].strip() for row in rows)):
        return "PASS"
    return "UNMEASURED"


def reference_landmarks(models, goal, reference):
    result = models.vision("recognition_reference", REFERENCE + "\n" + goal, reference, None)
    rows = result.get("landmarks")
    if (not isinstance(rows, list) or not 1 <= len(rows) <= 4 or
            any(not isinstance(r, dict) or not isinstance(r.get("id"), str) or not r["id"].strip()
                or not isinstance(r.get("criterion"), str) or not r["criterion"].strip()
                or not valid_point(r.get("reference_point")) for r in rows)
            or len({r["id"] for r in rows}) != len(rows)):
        raise ValueError("Missing or ambiguous reference landmarks")
    return rows


def assess_plate(models, plate, reference, criteria, target):
    blind = models.vision("recognition_blind", BLIND, plate, None)
    assessment = models.vision("recognition_landmarks", MATCH + "\n" + json.dumps({
        "criteria": criteria, "blind_observation": blind}), plate, None, references=[reference])
    verdict = landmark_verdict(criteria, assessment)
    if not blind.get("findings") and verdict == "PASS":
        verdict = "UNMEASURED"
    result = {"plate_sha256": digest(plate), "reference_sha256": digest(reference),
              "blind": blind, "criteria": criteria, "assessment": assessment, "verdict": verdict}
    save(target, result)
    return result
