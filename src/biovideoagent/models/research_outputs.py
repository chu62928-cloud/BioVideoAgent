"""Validate the shape of claims before binding evidence or grading the review."""
from typing import Annotated, Literal

from pydantic import BaseModel, Field

from .structured import OutputError, ask_checked, model_issues, problem

Text = Annotated[str, Field(pattern=r"\S")]


class Claim(BaseModel):
    id: Text
    statement: Text
    tier: Literal["mechanism", "instantiation", "commonsense_bridge"]
    passage_id: Text | int
    additional_passage_ids: list[Text | int] = Field(default_factory=list)
    principle_ids: list[Text] = Field(default_factory=list)


class FactSheet(BaseModel):
    claims: list[Claim] = Field(min_length=1)
    learning_objectives: list[Text | dict]
    allowed_simplifications: list[str] = Field(default_factory=list)
    forbidden_outcomes: list[dict] = Field(default_factory=list)


class FactCheck(BaseModel):
    id: Text
    status: Literal["supported", "compatible", "out_of_scope", "contradicted", "insufficient"]
    quote: str | None = None
    reason: str | None = None


class FactReview(BaseModel):
    coverage: bool
    missing_mechanisms: list[str]
    checks: list[FactCheck]
    verified_prohibition_ids: list[int] = Field(default_factory=list)


def draft_facts(ask, instruction, context, bind):
    def check(value, feedback):
        errors = model_issues(FactSheet, value)
        if not errors:
            for i, claim in enumerate(value["claims"]):
                for key in ("passage_id", "additional_passage_ids"):
                    ids = [claim[key]] if key == "passage_id" else claim.get(key, [])
                    for j, pid in enumerate(ids):
                        if str(pid) not in context["passages"]:
                            loc = ("claims", i, key) if key == "passage_id" else ("claims", i, key, j)
                            errors.append(problem(loc, "Select a supplied passage ID", pid))
        if errors:
            raise OutputError(errors)
        try:
            return bind(value)
        except (ValueError, KeyError) as exc:
            raise OutputError([problem(("claims",), str(exc))]) from exc

    return ask_checked(ask, "fact_sheet", instruction, context, check)


def review_facts(ask, instruction, context):
    def check(value, feedback):
        errors = model_issues(FactReview, value)
        old = feedback and feedback["previous_output"]
        if isinstance(old, dict) and isinstance(value, dict):
            if old.get("coverage") is False and value.get("coverage") is True:
                errors.append(problem(("coverage",), "Preserve negative coverage"))
            if old.get("missing_mechanisms") and isinstance(old["missing_mechanisms"], list):
                if not value.get("missing_mechanisms"):
                    errors.append(problem(("missing_mechanisms",), "Keep outstanding gaps"))
            old_checks = old.get("checks")
            for row in old_checks if isinstance(old_checks, list) else []:
                if isinstance(row, dict) and row.get("status") in ("contradicted", "insufficient", "out_of_scope"):
                    if not errors and not any(new["id"] == row.get("id") and new["status"] == row["status"]
                                              for new in value["checks"]):
                        errors.append(problem(("checks",), "Preserve the previous negative finding"))
        if not errors:
            # A negative assessment is a substantive result, not a format error.
            if not value["coverage"] or value["missing_mechanisms"]:
                return value
            expected = sorted(c["id"] for c in context["facts"]["claims"])
            if sorted(c["id"] for c in value["checks"]) != expected:
                errors.append(problem(("checks",), "Check each claim ID once: " + ", ".join(expected)))
        if errors:
            raise OutputError(errors)
        return value

    return ask_checked(ask, "fact_review", instruction, context, check)
