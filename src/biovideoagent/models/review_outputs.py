"""Fixed output contracts for planning and image reviews."""
from typing import Annotated, Literal

from pydantic import AliasChoices, BaseModel, ConfigDict, Field

from .structured import OutputError, decode_object, model_issues, problem


class Review(BaseModel):
    # Preserve optional observations consumed by downstream, purpose-specific checks.
    model_config = ConfigDict(strict=True, extra="allow")


class PlanReview(Review):
    decision: Literal["PASS", "REVISE"]
    blocker_issues: list[Annotated[str, Field(pattern=r"\S")]] = Field(
        validation_alias=AliasChoices("blocker_issues", "issues"))


class KeyframeReview(Review):
    morphology_pass: bool
    initial_state_pass: bool
    no_embedded_text_pass: bool
    spatial_topology_pass: bool


class SpriteReview(Review):
    approved: bool
    reason: str


def flag(name):
    return Field(validation_alias=AliasChoices(name, "return_" + name))


class MotionReview(Review):
    morphology_pass: bool = flag("morphology_pass")
    mechanism_pass: bool = flag("mechanism_pass")
    verdict: Literal["PASS", "UNCERTAIN", "REVISE"]
    findings: list
    actionable_fix: str


class DiagramReview(MotionReview):
    visual_clarity_pass: bool = flag("visual_clarity_pass")


class FootageReview(MotionReview):
    no_embedded_text_pass: bool = flag("no_embedded_text_pass")


def vision_contract(purpose, prompt):
    if purpose == "l1_review":
        return DiagramReview if "visual_clarity_pass" in prompt else FootageReview
    return {"keyframe_review": KeyframeReview, "sprite_review": SpriteReview}.get(purpose)


def review_validator(model):
    """Remember explicit negative decisions across all attempts, even malformed retries."""
    negatives = {}

    def check(raw, feedback):
        value = raw if isinstance(raw, dict) else decode_object(raw)
        issues = model_issues(model, value)
        for key, field in model.model_fields.items():
            received = value.get(key, value.get("return_" + key) if field.validation_alias else None)
            if key in negatives and received != negatives[key]:
                issues.append(problem((key,), "Preserve prior rejection: " + str(negatives[key]), received))
            elif ((field.annotation is bool and received is False)
                  or (key in ("decision", "verdict") and received in ("REVISE", "UNCERTAIN"))):
                negatives[key] = received
        if issues:
            # Invalid cache entries must not constrain an independent, fresh request.
            if raw is value and feedback is None:
                negatives.clear()
            raise OutputError(issues)
        return value

    return check
