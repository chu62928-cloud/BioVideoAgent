"""Compile a single synchronized deformation with reusable named stroke segments."""
import math

import numpy as np


GUIDANCE = """For a flat diagram with one synchronized deformation, return JSON {paths,objects,start,end}.
Return {unsupported:true} if it needs other events, in-plate text, a chart or another visual primitive in the scientific plate. The compositor independently supplies captions and titles. Curved shapes can be sampled as polylines; branching strokes can be multiple objects of the same entity; translation, expansion and flattening may happen in one simultaneous deformation.
paths maps arbitrary path IDs to {opening:[[x,y],...],closing:[[x,y],...]?}. List ordered 2D vertices in
scene units. Each path has 2-24 points; a closing pose has the same vertex count. Coordinates use y up.
objects is the back-to-front list of {entity,segments:[path ID,...],filled:bool,stroke_width:number}.
A leading minus on a segment ID traverses the path backwards. Consecutive segments MUST share the exact
endpoint at BOTH poses. A filled object's final point MUST be its first point. For an interface use the
SAME path ID in the filled boundary and the neighboring stroke. Place the tips of the connected branching
path well inside the required target regions at both poses. Use enough points for clear, simple profiles.
Keep every required visible entity and movement from the scene. start and end are seconds within the shot.
Use each exact entity string from the scoped palette as object.entity (multiple objects may use the same entity).
For boundary_follows, define two named open segments per region: a perimeter arc A->B and a contact
edge B->A. The filled object uses both, and the unfilled contacting object reuses the edge alone.
For terminal_inside, use connected strokes of the same source entity whose ends penetrate the filled
targets. Preserve the original scientific scale and required actions. Use this representation only if it can express the complete plate within the original teaching contract."""


def compile_paths(spec, scene):
    paths, objects = spec["paths"], spec["objects"]
    if not isinstance(paths, dict) or not 1 <= len(paths) <= 48 or not isinstance(objects, list) or not 1 <= len(objects) <= 32:
        raise ValueError("Invalid path or object count")
    posed = {}
    for key, value in paths.items():
        if not isinstance(key, str) or not key or key.startswith("-"):
            raise ValueError("Invalid path ID")
        opening = np.asarray(value["opening"], dtype=float)
        closing = np.asarray(value.get("closing", opening), dtype=float)
        if (opening.ndim != 2 or opening.shape[1] != 2 or not 2 <= len(opening) <= 24 or
                closing.shape != opening.shape or not np.isfinite([opening,closing]).all()):
            raise ValueError("Expected matching finite open and close polylines")
        posed[key] = (opening,closing)
    palette = {row["entity"]:row["color"] for row in scene["entity_style_guide"]}
    start,end = spec["start"],spec["end"]
    if not all(type(x) in (float,int) and math.isfinite(x) for x in (start,end)) or not 0 <= start < end <= scene["duration"]:
        raise ValueError("Invalid deformation window")
    lines = ["from manim import *", "class Lesson(Scene):", "    def construct(self):"]
    names, motions = [], []
    for i, obj in enumerate(objects):
        segments = obj["segments"]
        width = obj["stroke_width"]
        if (not isinstance(segments,list) or not 1 <= len(segments) <= 5 or type(obj["filled"]) != bool
            or type(width) not in (int,float) or not 0 < width <= 20):
            raise ValueError("Invalid visible object")
        name = f"path_{i}"
        names.append(name)
        shapes = []
        for pose in (0,1):
            pieces = []
            for key in segments:
                points = posed[key.lstrip("-")][pose]
                points = points[::-1] if key.startswith("-") else points
                if pieces and not np.allclose(pieces[-1][-1],points[0],atol=1.e-5,rtol=0):
                    raise ValueError(f"Disconnected segments in {name}")
                pieces.append(points)
            if obj["filled"] and not np.allclose(pieces[0][0],pieces[-1][-1],atol=1.e-5,rtol=0):
                raise ValueError(f"Unclosed region {name}")
            # Preserve shared vertices exactly, including interior and end control points.
            joined = np.vstack([pieces[0]] + [part[1:] for part in pieces[1:]])
            if len(joined)>64:
                raise ValueError("A single visible silhouette exceeds 64 vertices")
            shapes.append([[round(float(x),5),round(float(y),5),0] for x,y in joined])
        for pose, points in enumerate(shapes):
            if pose and points == shapes[0]:
                continue
            var = name + ("_end" if pose else "")
            color = repr(palette[obj["entity"]])
            lines.append(f"        {var} = VMobject().set_points_as_corners({points!r}).set_fill({color}, {int(obj['filled'])}).set_stroke({color}, {width})")
            if pose:
                motions.append(f"Transform({name}, {var})")
    if not motions:
        raise ValueError("Motion must alter at least one visible path")
    lines.append("        self.add(" + ", ".join(names) + ")")
    if start:
        lines.append(f"        self.wait({start})")
    lines.append("        self.play(" + ", ".join(motions) + f", run_time={end-start})")
    if end < scene["duration"]:
        lines.append(f"        self.wait({scene['duration']-end})")
    return "\n".join(lines) + "\n"
