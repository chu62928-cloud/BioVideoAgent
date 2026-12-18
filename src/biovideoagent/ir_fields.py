"""Field-level diagnostics for model-authored diagram descriptions."""
from collections.abc import Iterable


def _field_names(value: str | Iterable[str], parameter: str) -> set[str]:
    names = value.split() if isinstance(value, str) else list(value)
    if not all(isinstance(name, str) for name in names):
        raise TypeError(f"check_fields {parameter} must contain only strings")
    return set(names)


def fields(row,path,required,optional=""):
    required=set(required.split())
    allowed=required|set(optional.split())
    if not isinstance(row,dict) or not required<=row.keys()<=allowed:
        received=sorted(row) if isinstance(row,dict) else row
        raise ValueError(f"{path} fields={received!r}; required {sorted(required)}, optional {sorted(allowed-required)}")


def choice(row,path,key,values):
    value=row.get(key)
    if value not in values:
        raise ValueError(f"{path}.{key}={value!r}; allowed values are {list(values)!r}")


class ValidationCollector:
    def __init__(self):
        self.errors = []

    def error(self, message):
        self.errors.append(message)

    def add(self, condition, message):
        if not condition:
            self.error(message)
        return bool(condition)

    def check_fields(self, row, path, required: str | Iterable[str], optional: str | Iterable[str] = ""):
        """Check required and optional keys given as space-separated strings or string iterables."""
        if not self.add(isinstance(row, dict), f"{path}: expected an object"):
            return False
        keys = _field_names(required, "required")
        allowed = keys | _field_names(optional, "optional")
        missing = sorted(keys - row.keys())
        extra = sorted(row.keys() - allowed)
        return self.add(not missing and not extra, f"{path}: missing={missing}, extra={extra}")

    def check_choice(self, row, path, key, values):
        value = row.get(key)
        return self.add(value in values, f"{path}.{key}={value!r}; allowed values are {list(values)!r}")

    def rows(self, ir, key):
        rows = ir.get(key)
        if not self.add(isinstance(rows,list), f"{key}: expected a list"):
            return
        for i,row in enumerate(rows):
            path = f"{key}[{i}]"
            if self.add(isinstance(row,dict), f"{path}: expected an object"):
                yield path,row

    def window(self, row, path, previous=0):
        a,b = row.get("start_frac"),row.get("end_frac")
        if self.add(is_fraction(a) and is_fraction(b) and a<b, f"{path}: invalid time window {a!r}..{b!r}"):
            self.add(a>=previous, f"{path}: window overlaps previous end {previous}")
            return max(previous,b)
        return previous

    def structure(self,row,path,ids):
        import re
        key = row.get("id")
        if self.add(isinstance(key,str) and 0<len(key)<=80, f"{path}.id: expected identifier"):
            self.add(key not in ids,f"{path}.id={key!r} is duplicated")
            ids.add(key)
        label = row.get("label")
        self.add(isinstance(label,str) and 0<len(label)<=120,f"{path}.label: expected 1-120 characters")
        for key in ("color","tint_color"):
            if key in row:
                self.add(isinstance(row[key],str) and re.fullmatch("#[0-9a-fA-F]{6}",row[key]),f"{path}.{key}: expected hex RGB")

    def labels(self,ir,ids,required=()):
        observed=set()
        for path,row in self.rows(ir,"label_events"):
            self.check_fields(row,path,"target_id text start_frac")
            self.check_choice(row,path,"target_id",sorted(ids))
            if isinstance(row.get("target_id"),str):
                observed.add(row["target_id"])
            text=row.get("text")
            self.add(isinstance(text,str) and 0<len(text)<=120,f"{path}.text: expected 1-120 characters")
            start=row.get("start_frac")
            self.add(is_fraction(start) and start<1,f"{path}.start_frac={start!r}; expected [0,1)")
        for target in sorted(set(required)-observed):
            self.add(False,f"label_events: missing required target {target!r}")
        if isinstance(ir.get("label_events"),list):
            self.add(len(ir["label_events"])<=len(ids),"Too many labels")

    def raise_if_any(self, archetype_name):
        if self.errors:
            lines=[f"{archetype_name} validation failed with {len(self.errors)} errors (fix all together in one update_scene_spec call):"]
            lines.extend(f"{i}. {message}" for i,message in enumerate(self.errors,1))
            raise ValueError("\n".join(lines))


def is_fraction(value):
    return type(value) in (int,float) and 0 <= value <= 1
