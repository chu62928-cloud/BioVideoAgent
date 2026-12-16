"""Collect structured planning errors and enforce field limits."""
from math import isfinite


class PlanStructureError(ValueError):
    def __init__(self, errors, field=None, message=None):
        if isinstance(errors, str):
            errors = [{"scene_id": errors, "field": field, "got": None, "expected": message}]
        self.errors = errors
        self.scene_id, self.field = (errors[0][key] for key in ("scene_id", "field"))
        self.message = self._describe(errors[0])
        super().__init__("\n".join(f"{row['scene_id']}.{row['field']}: {self._describe(row)}" for row in errors))

    @staticmethod
    def _describe(row):
        got = row["got"]
        got = got if isinstance(got, str) and got.endswith(" chars") else repr(got)
        return f"got {got}, expected {row['expected']}"


def _reporter(errors, scene_id):
    def report(field, got, expected):
        errors.append({"scene_id": scene_id, "field": field, "got": got, "expected": expected})
    return report


def _length(value):
    return f"{len(value.strip())} chars" if isinstance(value, str) else value


def _count(value):
    return len(value) if isinstance(value, list) else value


def _text(value):
    return isinstance(value, str) and bool(value.strip())


def _number(value):
    return type(value) in (int, float) and (type(value) is int or isfinite(value))
