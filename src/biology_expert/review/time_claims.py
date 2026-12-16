"""Check time-bound population claims against detections in the encoded scene."""
import re


def _name(label):
    return r"(?<!\w)" + re.escape(label.casefold()).replace(r"\ ", r"\s+") + r"(?!\w)"


def claims(text, ir):
    """Recognize only assertions with identifiable participants. Net rates aren't counts."""
    text = text.casefold()
    for region in ir["regions"]:
        destination = _name(region["label"])
        for species in ir["species"]:
            subject = _name(species["label"])
            loc = rf"(?:in|inside|on|at|into|to)\s+(?:the\s+)?{destination}"
            particles = rf"{subject}(?:\s+(?:molecules|particles|dots))?"
            modes = {
                "zero": (
                    rf"\b(?:zero|no|0)\s+{particles}\s+{loc}",
                    rf"{destination}\s+(?:contains|has|holds)\s+(?:no|zero|0)\s+{particles}",
                    rf"{particles}\s+(?:has|have)\s+not\s+yet\s+(?:entered|reached)\s+(?:the\s+)?{destination}",
                    rf"{particles}\s+{loc}\s+(?:is|are)\s+(?:absent|zero)\b",
                ),
                "all": (rf"\ball\s+(?:the\s+)?{particles}\s+(?:(?:are|is|remain|remains)\s+)?{loc}",),
                "present": (
                    rf"{particles}\s+(?:(?:has|have)\s+)?already\s+(?:entered|reached)\s+(?:the\s+)?{destination}",
                ),
            }
            for kind, patterns in modes.items():
                match = next((m for p in patterns if (m := re.search(p, text))), None)
                if kind == "zero" and not match:
                    match = re.search(rf"\bnone\s+{loc}", text)
                    if match:
                        before = text[:match.start()]
                        names = [r["id"] for r in ir["species"] if re.search(_name(r["label"]), before)]
                        if names != [species["id"]]:
                            continue
                if match:
                    yield species["id"], region["side"], kind, bool(
                        re.search(r"\b(?:initially|at first|at the start|at the outset)\b",
                                  text[:match.start()].split(".")[-1]))


def inspect_claims(scene, ir, events):
    if ir.get("field_mode") not in ("equilibrium_exchange", "selective_membrane"):
        return []
    counts = {r["id"]: r for r in events if "left_counts" in r}
    checks = []
    for cue in [*scene.get("captions", []), *[s | {"text": s["condition_label"]} for s in scene.get("states", [])]]:
        for sid, side, kind, initial in claims(cue["text"], ir):
            row = counts.get(sid, {})
            observed = []
            for t, left, total in zip(row.get("sample_fractions", []), row.get("left_counts", []),
                                      row.get("total_counts", [])):
                sec = round(t * scene["duration"], 5)
                if not (cue["start"] <= sec < cue["end"] or sec == cue["end"] == scene["duration"]):
                    continue
                if initial and sec != cue["start"]:
                    continue
                n = left if side == "left" else total - left
                good = {"zero": n == 0, "all": n == total, "present": n > 0}[kind]
                observed.append({"time_s": sec, "count": n, "total": total,
                                 "passed": good and total == row["expected_total"]})
            checks.append({"text": cue["text"], "species": sid, "side": side, "condition": kind,
                           "interval_s": [cue["start"], cue["end"]], "initial_only": initial,
                           "observations": observed, "passed": bool(observed) and all(o["passed"] for o in observed)})
    return checks


def apply_time_claims(report, scene, ir):
    measured = report["metrics"].get("registered_motion", {})
    checks = inspect_claims(scene, ir, measured.get("events", []))
    if checks:
        report["metrics"]["time_claims"] = checks
        report["checks"]["time_claims"] = all(row["passed"] for row in checks)
        if not report["checks"]["time_claims"]:
            report.update(passed=False, category="TIME_CLAIM_CONFLICT")
