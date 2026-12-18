"""Validate the scientific review against the actual unit and source set."""
import re
from typing import Annotated, Literal, get_args

from pydantic import BaseModel, ConfigDict, Field

from ..models.structured import OutputError, model_issues, problem

Text = Annotated[str, Field(pattern=r"\S")]
Axis = Literal["SUPPORTED", "UNSUPPORTED", "NOT_ASSERTED"]
Decision = Literal["SUPPORTED", "REVIEW"]
DIMENSIONS = ("scope", "timing", "direction")


class ScientificModel(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")


class Citation(ScientificModel):
    source_id: Text
    quote: Annotated[str, Field(min_length=8)]


class Check(ScientificModel):
    unit_id: Text
    subject: Text
    condition: Text
    visual_test: Text
    simplification: Text
    reason: Text
    scope: Axis
    timing: Axis
    direction: Axis
    decision: Decision
    citations: list[Citation]


class ScientificReview(ScientificModel):
    checks: list[Check]


def locate(excerpt, quote):
    """Allow a missing or redundant ASCII space before terminal punctuation only.

    Always return a contiguous slice of the original source, never a rewritten quote.
    Do not normalize decimal points, internal wording, signs, case or digits.
    """
    if len(quote.strip()) < 8:
        return None
    offset = excerpt.find(quote)
    if offset >= 0:
        return offset, quote
    if not re.search(r"[A-Za-z] *[.!?]$", quote):
        return None
    stem = quote[:-1].rstrip(" ")
    pattern = re.escape(stem) + " *" + re.escape(quote[-1]) + r"(?=\s|$)"
    matches = list(re.finditer(pattern, excerpt))
    if len(matches) == 1:
        return matches[0].start(), matches[0].group()
    return None


def validated_checks(reply, units, sources, previous=None):
    """Collect shape and binding failures in one pass, even for partly malformed rows."""
    errors = model_issues(ScientificReview, reply)
    checks = reply.get("checks") if isinstance(reply, dict) else None
    if not isinstance(checks, list):
        raise OutputError(errors)
    by_id = {u["unit_id"]: u for u in units}
    locked = {}
    if isinstance(previous, dict) and isinstance(previous.get("checks"), list):
        for old in previous["checks"]:
            if not isinstance(old, dict) or not isinstance(old.get("unit_id"), str):
                continue
            for key in (*DIMENSIONS, "decision"):
                allowed = get_args(Decision if key == "decision" else Axis)
                if old.get(key) in allowed:
                    locked.setdefault(old["unit_id"], {}).setdefault(key, set()).add(old[key])
    seen, rows = set(), []
    for i, item in enumerate(checks):
        path = ("checks", i)
        if not isinstance(item, dict) or not isinstance(item.get("unit_id"), str):
            continue
        uid = item["unit_id"]
        if uid not in by_id or uid in seen:
            errors.append(problem((*path, "unit_id"), "Use each supplied unit_id once", uid))
            continue
        seen.add(uid)
        for key, values in locked.get(uid, {}).items():
            if isinstance(item.get(key), str) and values != {item[key]}:
                errors.append(problem((*path, key), "Keep the original verdict for " + uid, item.get(key)))
        citations = item.get("citations")
        if not isinstance(citations, list):
            continue
        if not citations and item.get("decision") == "SUPPORTED":
            errors.append(problem((*path, "citations"), "Cite at least one bound excerpt for SUPPORTED"))
        bound = []
        for j, citation in enumerate(citations):
            if not isinstance(citation, dict):
                continue
            loc = (*path, "citations", j)
            key, quote = citation.get("source_id"), citation.get("quote")
            allowed = by_id[uid]["allowed_sources"]
            if not isinstance(key, str) or key not in allowed:
                errors.append(problem((*loc, "source_id"), "Use one of " + ", ".join(allowed), key))
                continue
            if not isinstance(quote, str) or len(quote) < 8:
                continue
            source = sources[key]
            match = locate(source["excerpt"], quote)
            if match is None:
                errors.append(problem((*loc, "quote"), "Copy a verbatim quotation from " + key, quote))
                continue
            offset, original = match
            bound.append(dict(source_id=key, quote=original, offset=offset,
                              **{k: source[k] for k in ("claim_id", "source_url", "location")}))
        rows.append(item | {"citations": bound})
    missing = sorted(set(by_id) - seen)
    if missing:
        errors.append(problem(("checks",), "Include missing unit IDs: " + ", ".join(missing)))
    if errors:
        raise OutputError(errors)
    return rows
