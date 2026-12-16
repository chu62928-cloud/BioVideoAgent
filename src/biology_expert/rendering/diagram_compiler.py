"""Compile validated diagrams to bounded, audited Manim scenes."""
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import product
import math
import re

from ..canvas_geometry import _segment_intersects
from .diagram_ir import numeric_phrases, validate_diagram_ir

# Manim's Cairo camera paints strokes at 0.01 scene units per width unit.
# The target is edge-to-edge contact between the painted contours.
OUTER_STROKE_WIDTH = 5.5
INNER_STROKE_WIDTH = 3
CAIRO_STROKE_SCALE = .01
HALF_OUTPUT_PIXEL = 8 / 720 / 2

SAFE_X_MAX = 6.72
RAIL_INNER_X = 3.95
MAX_RAIL_WIDTH = SAFE_X_MAX - RAIL_INNER_X


class DiagramLayoutError(ValueError):
    """A valid declaration cannot fit the current deterministic layout."""


@dataclass(frozen=True)
class Shape:
    kind: str
    x: float
    y: float
    width: float
    height: float

    def outline(self):
        if self.kind == "ellipse" or self.kind == "circle":
            points = [(math.cos(i*math.tau/48), math.sin(i*math.tau/48)) for i in range(48)]
        elif self.kind == "detached_organic":
            points = organic_vertices()
        elif self.kind == "rounded_rect":
            radius = min(.14, self.width/6, self.height/6)
            return [(self.x + sx*(self.width/2-radius) + radius*math.cos(angle),
                     self.y + sy*(self.height/2-radius) + radius*math.sin(angle))
                    for sx, sy, start in ((1, 1, 0), (-1, 1, 90), (-1, -1, 180), (1, -1, 270))
                    for angle in (math.radians(start+step*15) for step in range(7))]
        elif self.kind == "triangle":
            points = [(0, 1), (-1, -1), (1, -1)]
        elif self.kind == "diamond":
            points = [(0, 1), (-1, 0), (0, -1), (1, 0)]
        else:
            points = [(-1,-1), (1,-1), (1,1), (-1,1)]
        return [(self.x+u*self.width/2, self.y+v*self.height/2) for u,v in points]


def organic_vertices():
    return [(1, .52), (.88, .83), (.55, 1), (.22, .92), (-.22, .91), (-.61, 1),
            (-.9, .82), (-1, .48), (-.9, 0), (-1, -.48), (-.82, -.87), (-.48, -1),
            (0, -.89), (.48, -1), (.83, -.87), (1, -.48)]


def point(x, y):
    return repr([round(x, 5), round(y, 5), 0])


def norm_color(color):
    return repr(color.upper())


def rgb(color):
    return tuple(int(color[i:i+2], 16)/255 for i in (1, 3, 5))


def luminance(color):
    return sum(weight * (value/12.92 if value <= .04045 else ((value+.055)/1.055)**2.4)
               for value, weight in zip(rgb(color), (.2126, .7152, .0722)))


def bright_outline(color):
    if luminance(color) >= .24:
        return color
    for step in range(1, 21):
        blend = step/20
        candidate = "#" + "".join(f"{round(255*(v+(1-v)*blend)):02X}" for v in rgb(color))
        if luminance(candidate) >= .24:
            return candidate
    return "#FFFFFF"


def force_color(requested, neighbors):
    def clearance(color):
        return min(math.dist(rgb(color), rgb(other)) for other in neighbors)

    if luminance(requested) >= .30 and clearance(requested) >= .24:
        return requested
    return max(("#FFB347", "#F8FAFF", "#9AF9FF", "#FF8DE0"), key=clearance)


def geometry(ir, states):
    archetype = ir["archetype"]
    if archetype == "nested_compartments":
        result = {}
        parent = Shape("rounded_rect", 0, 0, 4.4, 3)
        occupied = {host for r in ir["particle_populations"] for host in r.get("opening_counts", {r["host_id"]: r["count"]})}
        occupied.update(e[k] for e in ir["events"] if e["type"] == "flux" for k in ("from_host", "to_host"))
        radial_budget = sum(.54 if row["id"] in occupied else .10 for row in ir["compartments"][:-1])
        height_budget = max(3., 2*radial_budget + .7)
        for i, row in enumerate(ir["compartments"]):
            state = states[row["id"]]
            kind = row["shape"]
            if i == 0:
                factor = {"expanded": 1.0, "normal": 1.0, "shrunk": .82}[state]
                width, height = max(4.4, height_budget+1.4)*factor, height_budget*factor
            else:
                previous = ir["compartments"][i-1]
                clearance = .54 if previous["id"] in occupied else .10
                margin = clearance + {"normal": 0, "expanded": -.02, "flush_to_parent": 0,
                                      "shrunk": .13, "detached_organic": .42}[state]
                if state in {"normal", "shrunk", "expanded"} and parent.kind == "rounded_rect" and kind == "ellipse":
                    # The corners of a rectangular host remain available for markers even
                    # when an elliptical child approaches the central edges.
                    corner_margin = ({"expanded": .18, "normal": .32, "shrunk": .64}
                                     if previous["id"] in occupied else {"shrunk": .26, "normal": .10, "expanded": .05})
                    margin = min(margin, corner_margin[state])
                flush = (state == "flush_to_parent" or (state in {"normal", "expanded"}
                         and states[previous["id"]] == "flush_to_parent" and previous["id"] not in occupied))
                if flush:
                    outer_stroke = OUTER_STROKE_WIDTH if previous["layer_order"] == 1 and previous["mechanical_mode"] == "rigid" else INNER_STROKE_WIDTH
                    margin = (outer_stroke + INNER_STROKE_WIDTH) * CAIRO_STROKE_SCALE / 2 - HALF_OUTPUT_PIXEL
                width, height = parent.width-2*margin, parent.height-2*margin
                ratio = row.get("parent_width_ratios", {}).get(state)
                if ratio is not None:
                    if flush:
                        raise DiagramLayoutError("Explicit width conflicts with required contact")
                    width, height = parent.width * ratio, parent.height * ratio
                if min(width, height) < .35:
                    raise DiagramLayoutError("Nested layers exceed the available radial capacity")
                if flush:
                    kind = parent.kind
                elif state == "detached_organic":
                    kind = state
                elif parent.kind == "ellipse" and kind == "rounded_rect":
                    width, height = width/math.sqrt(2), height/math.sqrt(2)
            parent = Shape(kind, 0, 0, width, height)
            result[row["id"]] = parent
        return result
    if archetype == "split_membrane":
        vertical = ir["orientation"] == "vertical"
        return {name: Shape("rectangle", sign*1.5 if vertical else 0, 0 if vertical else -sign*.95,
                            2.4 if vertical else 5.4, 3.2 if vertical else 1.3)
                for name, sign in (("side_a", -1), ("side_b", 1))}
    n = len(ir["nodes"])
    rows = 1 if n <= 3 else 2
    cols = math.ceil(n/rows)
    return {row["id"]: Shape(row["shape"], (index%cols-(cols-1)/2)*1.75,
                             (.52 if index//cols == 0 else -.65) if rows == 2 else 0, .83, .83)
            for index, row in enumerate(ir["nodes"])}


def segment_distance(p, a, b):
    x, y = b[0]-a[0], b[1]-a[1]
    length = x*x+y*y
    t = max(0, min(1, ((p[0]-a[0])*x+(p[1]-a[1])*y)/length)) if length else 0
    return math.hypot(p[0]-a[0]-t*x, p[1]-a[1]-t*y)


def boundary(shape):
    points = shape.outline()
    return list(zip(points, points[1:]+points[:1]))


def inside(p, edges):
    x, y = p
    return sum((a[1] > y) != (b[1] > y) and x < a[0] + (b[0]-a[0])*(y-a[1])/(b[1]-a[1])
               for a,b in edges) % 2 == 1


def halton(index, base):
    factor, result = 1, 0
    while index:
        index, digit = divmod(index, base)
        factor /= base
        result += digit*factor
    return result


def shape_expr(shape, color, *, fill=.22, stroke=3, z=0):
    kind = shape.kind
    if kind == "detached_organic":
        vertices = [point(x, y) for x,y in shape.outline()]
        expr = f"VMobject().set_points_smoothly([{', '.join(vertices+[vertices[0]])}])"
    elif kind == "rounded_rect":
        expr = (f"RoundedRectangle(width={shape.width:.5f}, height={shape.height:.5f}, "
                f"corner_radius={min(.14, shape.width/6, shape.height/6):.5f})")
    elif kind in {"ellipse", "circle", "rectangle"}:
        expr = f"{'Rectangle' if kind == 'rectangle' else 'Ellipse'}(width={shape.width:.5f}, height={shape.height:.5f})"
    elif kind == "hexagon":
        vertices = [point(shape.width/2*math.cos(i*math.pi/3), shape.height/2*math.sin(i*math.pi/3)) for i in range(6)]
        expr = f"Polygon({', '.join(vertices)})"
    elif kind == "triangle":
        expr = f"Triangle().scale({shape.width/1.73:.5f})"
    else:
        rotation = ".rotate(PI/4)" if kind == "diamond" else ""
        expr = f"Square(side_length={shape.width:.5f}){rotation}"
    if kind != "detached_organic":
        expr += f".move_to({point(shape.x, shape.y)})"
    col = norm_color(color)
    return f"{expr}.set_fill({col}, {fill}).set_stroke({col}, {stroke}).set_z_index({z})"


def particle_expr(shape, color, p, radius):
    if shape == "circle":
        marker = f"Dot({point(*p)}, radius={radius:.4f}, color={norm_color(color)}).set_z_index(10)"
    else:
        marker = shape_expr(Shape(shape, *p, radius*1.6, radius*1.6), color, fill=1, stroke=0, z=10)
    red, green, blue = rgb(color)
    edge = "#17212B" if .2126*red + .7152*green + .0722*blue > .5 else "#F0F3F6"
    return marker + f".set_stroke({edge!r}, 1.25)"



def particle_extent(kind, radius):
    if kind == "diamond":
        return .8 * math.sqrt(2) * radius
    return radius


def _channel_slots(ir):
    slots = {}
    count = len(ir.get("channels", []))
    for index, row in enumerate(ir.get("channels", [])):
        slots[row["id"]] = (index-(count-1)/2) * (.78 if ir["orientation"] == "vertical" else 1.1)
    return slots


def _on_divider(ir, across, along):
    return (across, along) if ir["orientation"] == "vertical" else (along, across)


@dataclass
class Particle:
    name: str
    row: dict
    host: str
    position: tuple
    radius: float


class DiagramCompiler:
    def __init__(self, ir, seconds, relations=()):
        self.ir = ir
        self.relations = list(relations)
        self.callouts = ir["callouts"]
        self.callout_bindings = {}
        self.leader_bindings = {}
        self.barrier_names = []
        self.frames = round(seconds*30)
        if self.frames <= 0 or abs(self.frames/30-seconds) > .02:
            raise DiagramLayoutError("Scene duration is not representable at 30 fps")
        self.rows = {row["id"]: row for field in ("compartments", "nodes", "channels", "particle_populations")
                     for row in ir.get(field, [])}
        self.states = {row["id"]: row["initial_state"] for row in ir.get("compartments", []) if "initial_state" in row}
        self.shapes = geometry(ir, self.states)
        self.names = {key: f"shape_{index}" for index,key in enumerate(self.shapes)}
        self.slots = _channel_slots(ir)
        self.lines = ["from manim import *", "", "", "class Lesson(Scene):", "    def construct(self):"]
        self.actions = defaultdict(list)
        self.initial = []
        self.particles = []
        self.leaders = []
        self.corridors = []
        for key in {e["through_channel"] for e in ir["events"] if "through_channel" in e}:
            extent = 2.7 if ir["orientation"] == "vertical" else 1.6
            self.corridors.append(tuple(_on_divider(ir, x, self.slots[key]) for x in (-extent, extent)))
        self.radius = .105 if ir["archetype"] == "split_membrane" and any(
            e["type"] == "flux" for e in ir["events"]) else .08
        self.retired = []
        self.shades = {}
        self.representatives = set()
        self.fixed = {}
        self.opening_positions = {}
        self.destinations = {}
        self.movers = set()
        self.force_anchors = {}
        self.force_objects = defaultdict(list)
        self.label_targets = {}
        self.reserved = set()
        self.geometry_tracks = defaultdict(list)
        self.positions = {key: (shape.x, shape.y) for key, shape in self.shapes.items()}
        self.node_changes = defaultdict(list)
        self.initial_shapes = self.shapes.copy()
        self.future = [self.shapes]
        future_states = self.states.copy()
        previous = self.shapes
        for event in ir["events"]:
            if event["type"] != "compartment_transform":
                continue
            future_states[event["target_id"]] = event["to_state"]
            updated = geometry(ir, future_states)
            self.future.append(updated)
            start, end = self.timing(event)
            for key, shape in updated.items():
                if previous[key] == shape:
                    continue
                track = self.geometry_tracks[key]
                if track and start < track[-1][1]:
                    first, stop, _ = track.pop()
                    track.append((first, max(stop, end), shape))
                else:
                    track.append((start, end, shape))
            previous = updated
        self.profiles = [{key: boundary(shape) for key, shape in stage.items()} for stage in self.future]

    def emit(self, line):
        self.lines.append("        " + line)

    def add_shape(self, name, expression, initial=True):
        self.emit(f"{name} = {expression}")
        if initial:
            self.initial.append(name)

    def timing(self, event):
        start, end = (round(event[field]*self.frames) for field in ("start_frac", "end_frac"))
        if end-start < 2:
            raise DiagramLayoutError(f"Event {event['id']} is too short at 30 fps")
        return start, end

    def shape(self, key, shape):
        base_color = self.rows[key]["color"]
        color, opacity = self.shades.get(key, (self.rows[key].get("interior_color", base_color), None))
        if self.ir["archetype"] == "split_membrane":
            fill = Shape(shape.kind, shape.x, shape.y, shape.width-.045, shape.height-.045)
            return shape_expr(fill, color, fill=.36 if opacity is None else opacity, stroke=0, z=0)
        return (shape_expr(shape, color, fill=1 if key in self.states else .54, stroke=0 if key in self.states else 4, z=self.rows[key].get("layer_order", 1))
                + (f".set_fill({norm_color(color)}, {opacity})" if opacity is not None else ""))

    def outline(self, key, shape):
        row = self.rows[key]
        outer_rigid = row["mechanical_mode"] == "rigid" and row["layer_order"] == 1
        color = bright_outline(row["color"])
        if not outer_rigid:
            # Keep the identity hue in the fill and give its silhouette local contrast.
            light = luminance(color) < .45
            color = "#" + "".join(f"{round(255*(v*.65 + .35*int(light))):02X}" for v in rgb(color))
        return shape_expr(shape, color, fill=0,
                          stroke=OUTER_STROKE_WIDTH if outer_rigid else INNER_STROKE_WIDTH,
                          z=7 + (len(self.states)-row["layer_order"])/10)

    def build_structures(self):
        for key, shape in self.shapes.items():
            self.add_shape(self.names[key], self.shape(key, shape))
            if key in self.states:
                self.add_shape("outline_" + self.names[key], self.outline(key, shape))
        if self.ir["archetype"] != "split_membrane":
            return
        self.add_shape("main_frame", shape_expr(Shape("rounded_rect", 0, 0, 5.4, 3.2),
                                                 "#94A9BF", fill=0, z=1))
        barrier = self.ir["barrier"]
        vertical = self.ir["orientation"] == "vertical"
        length = 1.56 if vertical else 2.66
        # Break the divider at each channel so the transport path stays visible.
        gaps = [-length] + [v for center in self.slots.values() for v in (center-.23, center+.23)] + [length]
        for lo, hi in zip(gaps[::2], gaps[1::2]):
            middle = _on_divider(self.ir, 0, (lo+hi)/2)
            size = _on_divider(self.ir, .60, hi-lo)
            self.add_shape(f"band_{len(self.initial)}", shape_expr(
                Shape("rectangle", *middle, *size), barrier["color"], fill=.28, stroke=0, z=2))
            self.barrier_names.append(self.initial[-1])
            for offset in (-.30, .30):
                line = "Line" if barrier["style"] == "bilayer" else "DashedLine"
                self.add_shape(f"edge_{len(self.initial)}", f"{line}({point(*_on_divider(self.ir, offset, lo))}, "
                               f"{point(*_on_divider(self.ir, offset, hi))}, "
                               f"color={norm_color(barrier['color'])}, stroke_width=3).set_z_index(3)")
        for index, row in enumerate(self.ir["channels"]):
            key = row["id"]
            for sign in (-1, 1):
                center = _on_divider(self.ir, 0, self.slots[key]+sign*.24)
                size = _on_divider(self.ir, .86, .18)
                self.add_shape(f"shoulder_{len(self.initial)}", shape_expr(
                    Shape("ellipse", *center, *size), row["color"], fill=.88, stroke=3, z=4))
            self.names[key] = f"gate_{index}"
            self.add_shape(self.names[key], self.gate(key, row["initial_gate"]))

    def gate(self, key, state):
        pieces = []
        for sign in (-1, 1):
            extent = .17 if state == "open" else 0
            a, b = [_on_divider(self.ir, 0, self.slots[key]+sign*v) for v in (extent, .30)]
            pieces.append(f"Line({point(*a)}, {point(*b)}, stroke_width=9, color='#FAF9ED').set_z_index(5)")
        return f"VGroup({', '.join(pieces)})"

    def safe_point(self, host, bound, occupied, *, outer=False, prefer=None, radius=None, kind="circle"):
        radius = self.radius if radius is None else radius
        clearance_required = particle_extent(kind, radius) + (.20 if kind != "circle" else .14)
        if self.ir["archetype"] == "nested_compartments" and host in self.shapes:
            # Clear both the painted marker and the structural outline in narrow tissue bands.
            clearance_required = particle_extent(kind, radius) + .09
        base = self.shapes.get(host)
        if base:
            zones = [(base.x-base.width/2, base.x+base.width/2, base.y-base.height/2, base.y+base.height/2)]
        else:
            zones = [(-2.6, 2.6, 1.94, 2.35), (-2.6, 2.6, -2.35, -1.94)]
        current_edges = {key: boundary(shape) for key, shape in self.shapes.items()}
        candidates = []
        for index in range(1, 1800):
            x0,x1,y0,y1 = zones[(index-1) % len(zones)]
            p = (x0+(x1-x0)*halton(index, 2), y0+(y1-y0)*halton(index, 3))
            if any(segment_distance(p,a,b) < radius+.14 for a,b in self.leaders):
                continue
            if not all(math.dist(p, other) >= 2*radius+.035 for other in occupied):
                continue
            if base and not inside(p, current_edges[host]):
                continue
            if self.ir["archetype"] == "nested_compartments" and base:
                layers = list(self.shapes)
                inner = layers[layers.index(host)+1:]
                if any(inside(p, current_edges[key]) for key in inner):
                    continue
            stages = zip(self.future, self.profiles)
            clearance = math.inf
            for stage, outlines in stages:
                q = self.map_particle(p, base, stage.get(host)) if bound and base else p
                if (base and not inside(q, outlines[host]) or
                    any(segment_distance(q,a,b) < radius+.14 for a,b in self.leaders) or
                    (base and self.ir["archetype"] == "nested_compartments" and
                     any(inside(q, outlines[k]) for k in inner))):
                    clearance = 0
                    break
                clearance = min(clearance, *(segment_distance(q, a, b)
                                             for edges in outlines.values() for a,b in edges))
                if clearance < clearance_required:
                    break
            if clearance >= clearance_required:
                candidates.append(p)
                if len(candidates) >= (32 if prefer else 10):
                    break
        if not candidates:
            raise DiagramLayoutError(f"No safe particle position in {host}; reduce density or use a larger host")
        if prefer is not None:
            return min(candidates, key=lambda p: math.dist(p, prefer))
        if outer:
            return max(candidates, key=lambda p: abs(p[0]))
        return max(candidates, key=lambda p: min((math.dist(p, q) for q in occupied), default=0))

    @staticmethod
    def map_particle(p, source, target):
        return (target.x+(p[0]-source.x)*target.width/source.width,
                target.y+(p[1]-source.y)*target.height/source.height)

    def follows_host(self, row, host):
        if row["bound_to_host"]:
            return True
        if host not in self.states:
            return False
        return not any(e["type"] == "flux" and e["species_id"] == row["id"] and
                       host in (e["from_host"], e["to_host"]) for e in self.ir["events"])

    def build_particles(self):
        for row in self.ir["particle_populations"]:
            counts = row.get("opening_counts", {row["host_id"]: row["count"]})
            hosts = [host for host, count in counts.items() for _ in range(count)]
            offsets = Counter()
            for index, host in enumerate(hosts):
                name = f"particle_{len(self.particles)}"
                radius = self.radius
                observed = self.opening_positions.get(row["id"], {}).get(host, [])
                slot = offsets[host]
                offsets[host] += 1
                pinned = len(observed) == counts[host]
                if pinned and host in self.shapes and self.ir["archetype"] == "nested_compartments":
                    origin = self.shapes[host]
                    spot = tuple(observed[slot])
                    for stage, outlines in zip(self.future, self.profiles):
                        q = self.map_particle(spot, origin, stage[host]) if self.follows_host(row, host) else spot
                        if any(segment_distance(q, a, b) < particle_extent(row["shape"], radius) + .10
                               for edges in outlines.values() for a, b in edges):
                            pinned = False
                            break
                if pinned:
                    p = tuple(observed[slot])
                elif name in self.fixed:
                    p, radius = self.fixed[name]
                else:
                    occupied = [item.position for item in self.particles] + [p for p, _ in self.fixed.values()]
                    occupied.extend(self.destinations.values())
                    try:
                        p = self.safe_point(host, self.follows_host(row, host), occupied, outer=index == 0, kind=row["shape"])
                    except DiagramLayoutError:
                        radius = .065
                        p = self.safe_point(host, self.follows_host(row, host), occupied, outer=index == 0, radius=radius, kind=row["shape"])
                self.add_shape(name, particle_expr(row["shape"], row["color"], p, radius))
                self.particles.append(Particle(name, row, host, p, radius))

    def schedule(self, start, end, expression):
        target = re.match(r"(?:(?:Transform|GrowArrow|FadeIn|FadeOut)\()?([a-zA-Z_]\w*)", expression)[1]
        self.actions[target].append((start, end, expression))

    def flux(self, event, start, end):
        matches = [p for p in self.particles if p.row["id"] == event["species_id"] and p.host == event["from_host"]
                   and p.name not in self.reserved]
        if self.ir["archetype"] == "split_membrane":
            slot = self.slots.get(event.get("through_channel"), 0)
            matches = sorted(matches, key=lambda p: abs(_on_divider(self.ir, *p.position)[1]-slot), reverse=True)
        count = event["count"]
        if self.ir["archetype"] == "split_membrane":
            selected = matches[-count:]
        else:
            selected = matches[min(2, len(matches)-count):][:count]
        planned = [p for p in matches if (event["id"], p.name) in self.destinations]
        if planned:
            selected = sorted(planned, key=lambda p: list(self.destinations).index((event["id"], p.name)))
        if len(selected) != event["count"]:
            raise DiagramLayoutError("No available transport population")
        for index, item in enumerate(selected):
            dest = event["to_host"]
            route_id = (event["id"], item.name)
            target = self.destinations.get(route_id)
            if target is None:
                prefer = None
                if self.ir["archetype"] == "split_membrane":
                    across, along = _on_divider(self.ir, *item.position)
                    prefer = _on_divider(self.ir, -across, self.slots.get(event.get("through_channel"), along))
                target = self.safe_point(dest, False, [p.position for p in self.particles], prefer=prefer, radius=item.radius, kind=item.row["shape"])
                self.destinations[route_id] = target
            self.movers.add(item.name)
            wave = index % event["waves"]
            begin = start + round((end-start)*.18*wave)
            stop = end - round((end-start)*.18*(event["waves"]-1-wave))
            # Stagger complete crossings inside the authorized time window so the
            # first wave visibly establishes direction before the final wave arrives.
            if event["waves"] > 1 and stop - begin > 4:
                stop = max(begin + 3, stop - round((end-start)*.24*(1-wave/(event["waves"]-1))))
            waypoints = [item.position]
            if "through_channel" in event:
                slot = self.slots[event["through_channel"]]
                direction = 1 if self.ir["orientation"] == "vertical" else -1
                if event["from_host"] == "side_b":
                    direction *= -1
                waypoints.extend(_on_divider(self.ir, direction*v, slot) for v in (-.54, .54))
            waypoints.append(target)
            for i, (a,b) in enumerate(zip(waypoints, waypoints[1:])):
                self.corridors.append((a,b))
                n = len(waypoints)-1
                self.schedule(begin+round((stop-begin)*i/n), begin+round((stop-begin)*(i+1)/n),
                              f"{item.name}.animate.move_to({point(*b)})")
            item.host, item.position = dest, target

    def transform(self, start, end, key, updated):
        old = self.shapes[key]
        self.schedule(start, end, f"Transform({self.names[key]}, {self.shape(key, updated)})")
        self.schedule(start, end, f"Transform(outline_{self.names[key]}, {self.outline(key, updated)})")
        for item in self.particles:
            if item.host == key and self.follows_host(item.row, item.host):
                item.position = self.map_particle(item.position, old, updated)
                self.schedule(start, end, f"{item.name}.animate.move_to({point(*item.position)})")
        self.shapes = self.shapes | {key: updated}

    def forces(self, event, start, end):
        target = event["target_id"]
        if target == self.ir.get("barrier", {}).get("id"):
            vertical = self.ir["orientation"] == "vertical"
            shape = Shape("rectangle", 0, 0, .14 if vertical else 5.4, 3.2 if vertical else .14)
            normals = ((-1, 0), (1, 0)) if vertical else ((0, 1), (0, -1))
        else:
            shape = self.shapes[target]
            normals = ((-1, 0), (1, 0), (0, 1), (0, -1))
        inside_wall = event["placement"] == "inside_wall"
        outward = event["direction"] == "outward"
        row = self.rows.get(target) or self.ir["barrier"]
        neighbors = [row["color"]]
        neighbors.extend(layer["color"] for layer in self.ir.get("compartments", []))
        color = force_color(event["color"], neighbors)
        for i, (ux, uy) in enumerate(normals):
            edge = (shape.x + ux*(shape.width/2), shape.y + uy*(shape.height/2))
            tip = (edge[0]+ux*(-.10 if inside_wall else .10), edge[1]+uy*(-.10 if inside_wall else .10))
            foot = (tip[0]+ux*(-.52 if inside_wall else .52), tip[1]+uy*(-.52 if inside_wall else .52))
            a,b = (foot, tip) if inside_wall == outward else (tip, foot)
            name = f"force_{start}_{i}_{len(self.actions)}"
            self.add_shape(name, f"Arrow({point(*a)}, {point(*b)}, buff=0, stroke_width=4.5, "
                                 f"color={norm_color(color)}, tip_length=.17, max_tip_length_to_length_ratio=.35).set_z_index(14)", False)
            self.force_objects[event["id"]].append(name)
            if start == 0:
                self.initial.append(name)
            else:
                self.schedule(start, min(end, start+5), f"FadeIn({name})")
            if end < self.frames:
                self.schedule(max(start+1, end-1), end, f"FadeOut({name})")
            if ux:
                self.force_anchors.setdefault(event["id"], []).append((ux, ((a[0]+b[0])/2, (a[1]+b[1])/2), None, 0))
            elif not any(nx for nx, _ in normals):
                self.force_anchors.setdefault(event["id"], []).extend(
                    (side, ((a[0]+b[0])/2, (a[1]+b[1])/2), None, 0) for side in (-1, 1))

    def interact(self, event, start, end):
        actor, target = event["actor_id"], event["target_id"]
        a, b = self.positions[actor], self.positions[target]
        dx, dy = a[0]-b[0], a[1]-b[1]
        length = math.hypot(dx, dy) or 1
        action = event["action"]
        if action == "conform_change":
            shape = self.shapes[target]
            changed = Shape("ellipse" if shape.kind != "ellipse" else "rounded_rect",
                            *b, shape.width*1.3, shape.height*.75)
            self.schedule(start, end, f"Transform({self.names[target]}, {self.shape(target, changed)})")
            self.shapes[target] = changed
            self.node_changes[target].append((start, end, changed))
        else:
            distance = 1.5 if action == "release" else .67
            p = (b[0]+dx/length*distance, b[1]+dy/length*distance)
            self.schedule(start, end, f"{self.names[actor]}.animate.move_to({point(*p)})")
            self.positions[actor] = p
            old = self.shapes[actor]
            changed = Shape(old.kind, *p, old.width, old.height)
            self.shapes[actor] = changed
            self.node_changes[actor].append((start, end, changed))

    def states_at(self, frame):
        states = {row["id"]: row["initial_state"] for row in self.ir.get("compartments", [])
                  if "initial_state" in row}
        for event in self.ir["events"]:
            if event["type"] == "compartment_transform" and round(event["end_frac"]*self.frames) <= frame:
                states[event["target_id"]] = event["to_state"]
        return states

    def tint(self, event, start, end):
        key, shade = event["target_id"], event["to_shade"]
        base = self.rows[key]["color"]
        opacity = .36 if self.ir["archetype"] == "split_membrane" else .54
        if shade in {"lighter", "darker"}:
            blend = 255 if shade == "lighter" else 0
            color = "#" + "".join(f"{round(.52*int(base[i:i+2],16)+.48*blend):02X}"
                                  for i in (1, 3, 5))
            opacity += .14 if shade == "lighter" else -.08
        else:
            color = base if shade == "neutral" else shade
        self.shades[key] = color, opacity
        self.schedule(start, end, f"{self.names[key]}.animate.set_fill({norm_color(color)}, {opacity})")

    def build_events(self):
        operations = []
        for key, track in self.geometry_tracks.items():
            operations.extend((start, end, "geometry", (key, shape)) for start, end, shape in track)
        operations.extend((*self.timing(event), event["type"], event) for event in self.ir["events"]
                          if event["type"] != "compartment_transform")
        tint_end = {}
        for start, end, kind, event in sorted(operations, key=lambda row: row[0]):
            if kind == "geometry":
                self.transform(start, end, *event)
            elif kind == "flux":
                self.flux(event, start, end)
            elif kind == "compartment_tint":
                key = event["target_id"]
                start = max(start, tint_end.get(key, 0))
                # A fill transform already owns the geometry track during these windows.
                for first, stop, _ in self.geometry_tracks[key]:
                    if start < stop and end > first:
                        start = stop
                if start < self.frames:
                    stop = min(self.frames, max(start+1, end))
                    self.tint(event, start, stop)
                    tint_end[key] = stop
            elif kind == "boundary_forces":
                self.forces(event, start, end)
            elif kind == "gate_change":
                key = event["channel_id"]
                self.schedule(start, end, f"Transform({self.names[key]}, {self.gate(key, event['to_gate'])})")
            else:
                self.interact(event, start, end)

    def prepare(self):
        self.build_structures()
        self.build_particles()
        labelled = {callout["target_id"] for callout in self.callouts}
        transported = {event["species_id"] for event in self.ir["events"] if event["type"] == "flux"}
        for species in labelled & transported:
            pool = [p for p in self.particles if p.row["id"] == species]
            self.reserved.add(pool[0].name)
        self.opening_particles = [Particle(p.name, p.row, p.host, p.position, p.radius) for p in self.particles]
        self.build_events()

    def compile(self):
        self.prepare()
        self.build_callouts()
        if self.leaders and self.particles:
            final = DiagramCompiler(self.ir, self.frames/30, self.relations)
            final.opening_positions = self.opening_positions
            final.callouts = self.callouts
            final.leaders = self.leaders.copy()
            final.fixed = {p.name: (p.position, p.radius) for p in self.opening_particles
                           if p.name in self.movers or p.name in self.reserved or p.position in self.representatives}
            final.representatives = self.representatives.copy()
            final.destinations = self.destinations.copy()
            final.prepare()
            _emit_callouts(final, self.solution, self.leader_paths)
            source = final.finish()
            self.audit_targets = final.audit_targets
            self.leader_bindings = final.leader_bindings
            return source
        return self.finish()

    def finish(self):
        self.build_ambient_drift()
        if "state_trace" in self.ir:
            self.build_trace(self.ir["state_trace"])
        self.audit_targets = {name: ["outline", key] for key, name in self.names.items()
                              if key in self.shapes}
        self.audit_targets.update({f"outline_{self.names[key]}": ["contour", key] for key in self.states})
        self.audit_targets.update({name: ["boundary", self.ir["barrier"]["id"]] for name in self.barrier_names})
        self.audit_targets.update({item.name: ["particle", item.row["id"]] for item in self.particles})
        self.audit_targets.update(self.callout_bindings)
        self.audit_targets.update({name: ["label", label] for name, label in self.label_targets.items()})
        for event_id, names in self.force_objects.items():
            self.audit_targets.update({name: ["force_arrow", event_id] for name in names})
        if "state_trace" in self.ir:
            name = "indicator_marker" if self.ir["state_trace"].get("display") == "indicator" else "trace_dot"
            self.audit_targets[name] = ["trace", self.ir["state_trace"]["label"]]
        for channel in self.ir.get("channels", []):
            self.audit_targets[self.names[channel["id"]]] = ["gate", channel["id"]]
        if "state_trace" in self.ir:
            prefix = "indicator_tick" if name == "indicator_marker" else "reference"
            for index in range(1 + len(self.ir["state_trace"]["reference_levels"])):
                self.audit_targets[f"{prefix}_{index}"] = ["reference", f"level_{index}"]
        self.emit(f"self.add({', '.join(self.initial)})")
        self.emit_timeline()
        if self.retired:
            self.emit(f"self.remove({', '.join(self.retired)})")
        return "\n".join(self.lines) + "\n"

    def build_ambient_drift(self):
        active = sorted((self.timing(e) for e in self.ir["events"]
                         if e["type"] in {"flux", "compartment_transform"}))
        cursor = 0
        gaps = []
        for start, end in active:
            gaps.append(start-cursor)
            cursor = max(cursor, end)
        gaps.append(self.frames-cursor)
        moving = sum(bool(self.actions.get(p.name)) for p in self.opening_particles)
        if moving >= 8 and max(gaps) <= 45:
            return
        hosts = defaultdict(list)
        for p in self.opening_particles:
            if not self.actions.get(p.name) and p.position not in self.representatives:
                hosts[p.host].append(p)
        barriers = [*self.leaders, *self.corridors]
        for profile in self.profiles:
            barriers.extend(edge for outline in profile.values() for edge in outline)
        for particles in hosts.values():
            for _ in range(2):
                if not particles:
                    break
                choices = []
                for distance in (.30, .24, .18):
                    for angle in (0, math.pi/2, math.pi/4, -math.pi/4):
                        dx, dy = distance*math.cos(angle), distance*math.sin(angle)
                        group = [p for p in particles if self.drift_is_safe(p, dx, dy, barriers)]
                        choices.append((len(group)*distance, group, dx, dy))
                _, group, dx, dy = max(choices, key=lambda row: row[0])
                if not group:
                    break
                particles = [p for p in particles if p not in group]
                self.add_drift_group(group, dx, dy)

    def drift_is_safe(self, particle, dx, dy, barriers):
        x, y = particle.position
        extent = particle_extent(particle.row["shape"], particle.radius)
        padding = extent + .20
        a, b = (x-dx,y-dy), (x+dx,y+dy)
        if any(_crosses(a,b,c,d) or min(segment_distance(q,c,d) for q in (a,b)) < padding
               or min(segment_distance(q,a,b) for q in (c,d)) < padding for c,d in barriers):
            return False
        return all(segment_distance(q,a,b) >= padding for q in self.representatives)

    def add_drift_group(self, particles, dx, dy):
        name = f"drift_group_{particles[0].name}"
        self.add_shape(name, f"VGroup({', '.join(p.name for p in particles)})", False)
        cycles = min(7, max(1, round(self.frames / 21)))
        samples = [point(dx*math.sin(step*math.tau/8), dy*math.sin(step*math.tau/8))
                   for step in range(8*cycles+1)]
        path = f"VMobject().set_points_as_corners([{', '.join(samples)}]).shift({name}.get_center())"
        self.actions[name].append((0, self.frames, f"MoveAlongPath({name}, {path}, rate_func=linear)"))

    def build_indicator(self, trace):
        def level_y(level):
            return 2.63 + .58*level

        color = norm_color(trace["color"])
        self.add_shape("indicator_rail", "VMobject().set_points_as_corners([[0,2.6,0],[0,3.25,0]]).set_stroke('#AFC1D4', 5)")
        for i, level in enumerate([trace["baseline_level"], *trace["reference_levels"]]):
            y = level_y(level)
            tick = [point(x,y) for x in (-.21,.21)]
            self.add_shape(f"indicator_tick_{i}", f"VMobject().set_points_as_corners([{tick[0]}, {tick[1]}]).set_stroke('#AFC1D4', 2)")
        opening = level_y(trace["segments"][0]["start_level"])
        self.add_shape("indicator_marker", "Rectangle(width=.55, height=.10)"
                       f".move_to({point(0,opening)}).set_fill({color}, 1).set_stroke({color}, 0).set_z_index(14)")
        for segment in trace["segments"]:
            start, end = self.timing(dict(segment, id="state indicator"))
            dest = point(0, level_y(segment["end_level"]))
            self.schedule(start, end, f"indicator_marker.animate(rate_func=linear).move_to({dest})")

    def build_trace(self, trace):
        # Reserve a separate top strip, outside the mechanism and both label rails.
        def xy(t, level):
            return point(-1.35 + 3.75*t, 2.64 + .52*level)

        def progress(t, level):
            return xy(.12 + .88*t, level)
        color = norm_color(trace["color"])
        self.add_shape("trace_panel", "RoundedRectangle(width=5.5, height=1.25, corner_radius=.12)"
                       ".move_to([0,3.12,0]).set_fill('#17283C', .55).set_stroke('#647B94', 1)")
        self.add_shape("trace_title", f"Text({trace['label']!r}, font_size=17, color='#F8FAFC')"
                       ".move_to([0,3.52,0])")
        self.emit("if trace_title.get_width() > 4.8:")
        self.emit("    trace_title.scale_to_fit_width(4.8)")
        if trace.get("display") == "indicator":
            self.build_indicator(trace)
            return
        self.add_shape("trace_axes", "VMobject().set_points_as_corners([[-1.5,3.24,0],"
                       "[-1.5,2.56,0],[2.45,2.56,0]]).set_stroke('#D1DEEF', 2)")
        opening = trace["segments"][0]["start_level"]
        self.add_shape("trace_opening", f"VMobject().set_points_as_corners([{xy(0, opening)}, "
                       f"{progress(0, opening)}]).set_stroke({color}, 4)")
        self.add_shape("trace_dot", f"Dot({progress(0, opening)}, "
                       f"radius=.055, color={color}).set_z_index(14)")
        for index, level in enumerate([trace["baseline_level"], *trace["reference_levels"]]):
            self.add_shape(f"reference_{index}", f"DashedLine({xy(0,level)}, {xy(1,level)}, "
                           f"stroke_width=1, color='#8092A6')")
        cursor = 0.
        for i, seg in enumerate(trace["segments"]):
            start, end = self.timing(dict(seg, id="state_trace"))
            if seg["start_frac"] > cursor:
                self.trace_segment(f"hold_{i}", progress(cursor, seg["start_level"]), progress(seg["start_frac"], seg["start_level"]),
                                   round(cursor*self.frames), start, color)
            self.trace_segment(f"trend_{i}", progress(seg["start_frac"], seg["start_level"]),
                               progress(seg["end_frac"], seg["end_level"]), start, end, color)
            cursor = seg["end_frac"]
        if cursor < 1:
            level = trace["segments"][-1]["end_level"]
            self.trace_segment("hold_final", progress(cursor, level), progress(1, level), round(cursor*self.frames),
                               self.frames, color)

    def rail_text(self, name, text, side, y, size=22):
        # Fit actual glyph bounds before aligning the text to its rail.
        self.add_shape(name, f"Text({text!r}, font_size={size}, color='#F8FAFC').set_z_index(20)", False)
        self.emit(f"if {name}.get_width() > {MAX_RAIL_WIDTH:.4f}:")
        self.emit(f"    {name}.scale_to_fit_width({MAX_RAIL_WIDTH:.4f})")
        self.emit(f"{name}.next_to({point(side*RAIL_INNER_X, y)}, {'RIGHT' if side > 0 else 'LEFT'}, buff=0)")
        self.emit(f"{name}.shift(RIGHT * (max(0, -{SAFE_X_MAX} - {name}.get_left()[0])"
                  f" - max(0, {name}.get_right()[0] - {SAFE_X_MAX})))")

    def trace_segment(self, name, a, b, start, end, color):
        if end <= start:
            return
        self.add_shape(name, f"VMobject().set_points_as_corners([{a}, {b}]).set_stroke({color}, 4)", False)
        self.actions[name].append((start, end, f"Create({name}, rate_func=linear)"))
        self.actions["trace_dot"].append((start, end, f"trace_dot.animate(rate_func=linear).move_to({b})"))

    def build_callouts(self):
        _build_callouts(self)

    def emit_timeline(self):
        # A single delayed track owns each object for the entire timeline.
        tracks = []
        for target, windows in self.actions.items():
            parts, cursor = [], 0
            for start, end, animation in sorted(windows):
                if start < cursor or end <= start:
                    raise DiagramLayoutError(f"Overlapping or empty animation for {target}")
                if start > cursor:
                    parts.append(f"Wait({(start-cursor)/30:.8f})")
                parts.append(f"AnimationGroup({animation}, run_time={(end-start)/30:.8f})")
                cursor = end
            if cursor < self.frames:
                parts.append(f"Wait({(self.frames-cursor)/30:.8f})")
            # Delayed callouts enter the scene only when their FadeIn is set up.
            group = ", group=Group()" if target.startswith(("callout_", "leader_")) else ""
            tracks.append(f"Succession({', '.join(parts)}{group})" if len(parts) > 1 else parts[0])
        if not tracks:
            self.emit(f"self.wait({self.frames/30:.8f})")
            return
        self.emit("self.play(AnimationGroup(")
        for track in tracks:
            self.emit(f"    {track},")
        self.emit(f"    lag_ratio=0), run_time={self.frames/30:.8f})")


def compile_diagram_ir_to_manim(ir, registry, expected_duration, *, style_guide=(), relations=(), avoid_leaders=(), use_symbol_legend=False, opening_positions=None):
    normalized = validate_diagram_ir(ir, style_guide=style_guide)
    if normalized["archetype"] == "unsupported":
        raise DiagramLayoutError("Unsupported diagram archetype")
    if registry is not None:
        registry.lock(normalized, style_guide)
    labels = [row["text"] for row in normalized["callouts"]]
    labels.extend(e["label"] for e in normalized["events"] if e.get("label"))
    for field in ("compartments", "channels"):
        labels.extend(row["label"] for row in normalized.get(field, []))
    for field in ("barrier", "state_trace"):
        if field in normalized:
            labels.append(normalized[field]["label"])
    numeric_labels = [label for label in labels if (phrases := numeric_phrases(label))
                      and phrases <= normalized.numbers]
    for relation in relations:
        if relation["kind"] not in ("contact", "separation"):
            continue
        target, parent = relation["entities"]
        layers = [row["id"] for row in normalized.get("compartments", [])]
        if (normalized["archetype"] == "split_membrane" and relation["kind"] == "separation"
                and set(relation["entities"]) == {"side_a", "side_b"} and relation["side"] == "all"):
            continue
        if normalized["archetype"] != "nested_compartments" or target not in layers or layers.index(target) == 0 or layers[layers.index(target)-1] != parent:
            raise DiagramLayoutError(f"Contour relationship {relation['id']} needs directly nested outlines")
    compiler = DiagramCompiler(normalized, expected_duration, relations)
    compiler.opening_positions = opening_positions or {}
    if use_symbol_legend:
        compiler.callouts = presentation_callouts(normalized, relations, expected_duration)
    compiler.avoid_leaders_by_target = dict(avoid_leaders)
    compiler.avoid_leaders = set(compiler.avoid_leaders_by_target)
    source = compiler.compile()
    return CompiledDiagram(source, labels, numeric_labels, compiler.audit_targets, normalized,
                           compiler.leader_bindings)


class CompiledDiagram(str):
    def __new__(cls, source, labels, numeric_labels=(), audit_targets=None, declaration=None, leader_bindings=None):
        value = super().__new__(cls, source)
        value.labels = tuple(labels)
        value.numeric_labels = frozenset(numeric_labels)
        value.audit_targets = audit_targets or {}
        value.declaration = declaration or {}
        value.leader_bindings = leader_bindings or {}
        return value


def _separated_rows(desired):
    values = []
    for y in sorted(desired, reverse=True):
        values.append(min(2., y, values[-1]-.68 if values else 2.))
    if values and values[-1] < -2:
        shift = -2-values[-1]
        values = [value+shift for value in values]
    if values and values[0] > 2:
        raise DiagramLayoutError("Too many labels on one side")
    return values


def _crosses(a, b, c, d):
    def turn(p, q, r):
        return (q[0]-p[0])*(r[1]-p[1])-(q[1]-p[1])*(r[0]-p[0])
    return (turn(a,b,c)*turn(a,b,d) <= 0 and turn(c,d,a)*turn(c,d,b) <= 0
            and all(max(min(a[k],b[k]),min(c[k],d[k])) <= min(max(a[k],b[k]),max(c[k],d[k]))
                    for k in (0,1)))


def _shape_anchor(shape, side, fraction):
    edges = boundary(shape)
    y = shape.y + fraction*shape.height/2
    xs = [a[0]+(b[0]-a[0])*(y-a[1])/(b[1]-a[1]) for a,b in edges if min(a[1],b[1]) <= y < max(a[1],b[1])]
    return side*max((side*x for x in xs), default=side*shape.x), y


def presentation_callouts(ir, relations, seconds):
    required = {entity for relation in relations if relation["kind"] == "leader"
                for entity in relation["entities"]}
    required.update(event["channel_id"] for event in ir.get("events", []) if event["type"] == "gate_change")
    symbols = {row["id"]: row["label"].strip().casefold() for row in ir["particle_populations"]}
    labels = [row for row in ir["callouts"] if row["target_id"] in required or
              symbols.get(row["target_id"]) != row["text"].strip().casefold()]
    # Introduce stable identities in pairs. Authored events, changing labels,
    # and explicitly bound leaders retain their original time windows.
    structures = {row["id"]: row["label"].strip().casefold() for field in ("compartments", "channels", "nodes")
                  for row in ir.get(field, [])}
    if ir.get("barrier"):
        structures[ir["barrier"]["id"]] = ir["barrier"]["label"].strip().casefold()
    eligible = [row for row in labels if row["target_id"] not in required and row["appear_frac"] == 0
                and structures.get(row["target_id"]) == row["text"].strip().casefold()
                and sum(other["target_id"] == row["target_id"] for other in labels) == 1]
    groups = (len(eligible)+1)//2
    if groups < 2 or seconds/groups < 1.25:
        return labels
    windows = {row["target_id"]: (index//2/groups, (index//2+1)/groups)
               for index, row in enumerate(eligible)}
    return [row | {"appear_frac": window[0], "stop_frac": window[1]}
            if (window := windows.get(row["target_id"])) else row for row in labels]


def _build_callouts(compiler):
    ir = compiler.ir
    events = {event["id"]: event for event in ir["events"]}
    callouts = list(compiler.callouts)
    labelled = {label["target_id"] for label in callouts}
    text_labels = {label["text"].casefold() for label in callouts}
    for event in events.values():
        if event["type"] == "boundary_forces" and event.get("label") and event["id"] not in labelled and event["label"].casefold() not in text_labels:
            callouts.append({"target_id": event["id"], "text": event["label"], "appear_frac": event["start_frac"],
                             "stop_frac": event["end_frac"]})
    merged = {}
    for label in sorted(callouts, key=lambda row: (row["appear_frac"], row["text"])):
        group = merged.setdefault(label["target_id"], [])
        if group and label["appear_frac"] - group[-1]["appear_frac"] < .15:
            group[-1] = label
        else:
            group.append(label)
    callouts = [label for group in merged.values() for label in group]
    if len(callouts) > 6:
        raise DiagramLayoutError("Too many callouts")
    if not callouts:
        return
    positions = {p.name: p.position for p in compiler.particles}
    rows = []
    for index, label in enumerate(sorted(callouts, key=lambda row: (row["target_id"], row["text"]))):
        key = label["target_id"]
        event = events.get(key)
        target = (event.get("target_id", event.get("channel_id", key))
                  if event and event["type"] != "boundary_forces" else key)
        if target == "exterior":
            from .diagram_ir import exterior_callout_available

            if not exterior_callout_available(ir):
                raise DiagramLayoutError("The exterior callout requires a drawn enclosing structure")
            outer = next(iter(compiler.initial_shapes.values()))
            options = [(side, (side * (outer.width / 2 + .42), y), None, 0)
                       for side in (-1, 1) for y in (1.32, -1.32, .66, -.66)
                       if outer.width / 2 + .42 < 3.65]
        elif key in compiler.force_anchors:
            options = compiler.force_anchors[key]
        elif target in compiler.initial_shapes:
            shape = compiler.initial_shapes[target]
            options = [(side, _shape_anchor(shape, side, fraction),
                         None if ir["archetype"] == "split_membrane" else target, fraction)
                       for fraction in (.54, -.54, .0, .77, -.77, .27, -.27)
                       for side in (-1,1) if side*shape.x >= 0]
        elif target in compiler.slots:
            slot = compiler.slots[target]
            options = [(side, _on_divider(ir, 0., slot+direction*.30), None, 0)
                       for side in (-1, 1) if ir["orientation"] == "vertical" or side*slot >= 0
                       for direction in (side, -side)]
        elif ir.get("barrier", {}).get("id") == target:
            vertical = ir["orientation"] == "vertical"
            options = [(side, (.30*side, along) if vertical else (side*along, .30*edge), None, 0)
                       for side in (-1,1)
                       for along in ((1.4, -1.4, 1.23, -1.23) if vertical else (2.51, 2.35, 2.18))
                       for edge in ((1,) if vertical else (1, -1))]
            if vertical:
                options += [(side, (.30*side, edge*1.56), None, 0)
                            for edge in (1,-1) for side in (-1,1)]
        else:
            options = [(1 if p.position[0]>=0 else -1, p.position, None, 0)
                       for p in compiler.opening_particles if p.row["id"] == target
                       and p.name not in compiler.movers and p.position == positions[p.name]
                       and not compiler.actions.get(p.name)]
            options.sort(key=lambda choice: -abs(choice[1][0]))
        if not options:
            raise DiagramLayoutError(f"No stationary callout anchor for {key}")
        rows.append((index, label, options))
    solution = None
    crossings = {row["entities"][0]: row.get("allow_crossing", []) for row in compiler.relations
                 if row["kind"] == "leader"}
    from itertools import islice
    compiler.representatives = set()
    if ir["archetype"] == "split_membrane":
        # Enumerate rail assignments by load before exploring anchor heights.
        sides = [tuple(dict.fromkeys(option[0] for option in options)) for _,_,options in rows]
        assignments = sorted(product(*sides), key=lambda pins: abs(sum(pins)))
        candidates = (choices for pins in assignments
                      if len(rows) < 4 or abs(sum(pins)) < len(rows)
                      for choices in islice(product(*(
                          [option for option in options if option[0] == side]
                          for (_,_,options), side in zip(rows,pins))), 1500))
    else:
        candidates = product(*(options for _,_,options in rows))
    for choices in islice(candidates, 20000):
        located = []
        for side in (-1,1):
            group = sorted([(index,label,choice) for (index,label,_),choice in zip(rows, choices)
                            if choice[0] == side], key=lambda item: -item[2][1][1])
            for (index,label,choice),y in zip(group,_separated_rows([item[2][1][1] for item in group])):
                near = (side*3.80, y)
                far = choice[1]
                located.append((index,label,choice,near,far))
        paths = []
        for index, label, choice, near, far in located:
            key = label["target_id"]
            permitted = set(crossings.get(key, ()))
            # A representative marker is drawn within its declared host.
            permitted.update(p.host for p in compiler.opening_particles
                             if p.row["id"] == key and p.position == far)
            if ir["archetype"] == "nested_compartments" and key not in crossings:
                # Preserve the existing nested-label convention during local reroutes:
                # reaching an interior target necessarily traverses its enclosing layers.
                layers = list(compiler.initial_shapes)
                if key in layers:
                    permitted.update(layers[:layers.index(key)])
            obstacles = {name: shape for name, shape in compiler.initial_shapes.items()
                         if name != (choice[2] or key) and name not in permitted}
            # Choose the route over the same shapes at interpolated motion checkpoints.
            sample_shapes = [obstacles]
            for name, shape in obstacles.items():
                previous = shape
                for _, _, changed in compiler.geometry_tracks[name] + compiler.node_changes[name]:
                    for part in (.25, .5, .75, 1):
                        box = Shape(changed.kind, *(getattr(previous, attr)*(1-part) + getattr(changed, attr)*part
                                                     for attr in ("x", "y", "width", "height")))
                        sample_shapes.append({name: box})
                    previous = changed
            options = [(near, far)]
            if getattr(compiler, "avoid_leaders", ()) or ir["archetype"] == "split_membrane":
                for rail in sorted((2.22, -2.22, 2.6, -2.6), key=lambda y: abs(y-far[1])):
                    options.append((near, (near[0] - choice[0]*.34, rail), (far[0], rail), far))
            def swept_paths(path, target_choice):
                side, _, entity, height = target_choice
                if not entity:
                    return [path]
                track = sorted(compiler.geometry_tracks[entity] + compiler.node_changes[entity])
                moments = sorted({frame for start, stop, _ in track for frame in
                                  (start, (3*start+stop)//4, (start+stop)//2, (start+3*stop)//4, stop)})
                return [path] + [(*path[:-1], _tracked_anchor(compiler.initial_shapes[entity], track, frame,
                                                             side, height)) for frame in moments]

            def legal(path):
                if (key in getattr(compiler, "avoid_leaders", ())
                        and len(path) == len(compiler.avoid_leaders_by_target[key])
                        and all(abs(x-y) < .0001 for a,b in zip(path, compiler.avoid_leaders_by_target[key]) for x,y in zip(a,b))):
                    return False
                for p, q in zip(path, path[1:]):
                    for stage in sample_shapes:
                        for shape in stage.values():
                            # A nested target may require an explicitly declared crossing.
                            # Existing unspecified nested diagrams keep their inherited routing.
                            if ir["archetype"] == "nested_compartments" and key not in crossings and key not in getattr(compiler, "avoid_leaders", ()):
                                continue
                            box = (shape.x-shape.width/2+.01, shape.y-shape.height/2+.01,
                                   shape.x+shape.width/2-.01, shape.y+shape.height/2-.01)
                            if _segment_intersects(p, q, box, inset=0):
                                return False
                    if any(_crosses(p,q,a,b) or min(segment_distance(v,a,b) for v in (p,q)) < .12
                           or min(segment_distance(v,p,q) for v in (a,b)) < .12 for a,b in compiler.corridors):
                        return False
                    if any(_crosses(p,q,a,b) for _, earlier, _, other in paths
                           if earlier["target_id"] != key or earlier["appear_frac"] == label["appear_frac"]
                           for a,b in zip(other,other[1:])):
                        return False
                for _, other_label, other_choice, other_path in paths:
                    if other_label["target_id"] == key:
                        continue
                    for candidate_path in swept_paths(path, choice):
                        for previous_path in swept_paths(other_path, other_choice):
                            if any(_crosses(a, b, c, d) for a,b in zip(candidate_path,candidate_path[1:])
                                   for c,d in zip(previous_path,previous_path[1:])):
                                return False
                return True
            path = next((path for path in options if legal(path)), None)
            if not path:
                break
            paths.append((index, label, choice, path))
        if len(paths) != len(located):
            continue
        representatives = {path[-1] for _,label,_,path in paths if
                           label["target_id"] in {r["id"] for r in ir["particle_populations"]}}
        if any(p != path[-1] and segment_distance(p,a,b) < compiler.radius+.14
               for _,_,_,path in paths for a,b in zip(path,path[1:]) for p in representatives):
            continue
        compiler.representatives = representatives
        solution = paths
        break
    if solution is None:
        raise DiagramLayoutError("No non-crossing callout layout for targets: " + ", ".join(label["target_id"] for _,label,_ in rows))
    compiler.solution = [(index, label, choice, path[0], path[-1])
                         for index, label, choice, path in solution]
    compiler.leader_paths = {index: path for index, _, _, path in solution}
    _emit_callouts(compiler, compiler.solution, compiler.leader_paths)


def _emit_callouts(compiler, solution, paths):
    ir = compiler.ir
    events = {event["id"]: event for event in ir["events"]}
    for index, label, (side, _, key, fraction), near, far in solution:
        path = paths[index]
        compiler.leaders.extend(zip(path, path[1:]))
        label_name, leader = f"label_{index}",f"leader_{index}"
        appear = round(label["appear_frac"]*compiler.frames)
        event = events.get(label["target_id"])
        if event and event["type"] == "boundary_forces":
            # Force and its label may fade in together because the arrow geometry is present.
            start, _ = compiler.timing(event)
            appear = max(appear, start)
        if appear >= compiler.frames and event:
            # An endpoint-only result cannot be drawn before it exists.
            continue
        latest_bright = math.floor(.85*compiler.frames)
        if not event:
            appear = min(appear, max(0, latest_bright-5))
        initial = appear == 0
        track = sorted(compiler.geometry_tracks[key] + compiler.node_changes[key]) if key else []
        if track:
            far = _tracked_anchor(compiler.initial_shapes[key], track, appear, side, fraction)
            compiler.leaders.append((path[-2], far))
        later = [round(other["appear_frac"]*compiler.frames) for _,other,*_ in solution
                 if other["target_id"] == label["target_id"] and other["appear_frac"] > label["appear_frac"]]
        if label.get("stop_frac", 1) < 1:
            later.append(round(label["stop_frac"]*compiler.frames))
        stop = min(later, default=compiler.frames)
        fade = min(5, (stop-appear-12)//(int(not initial)+int(bool(later)) or 1))
        if not initial and appear < latest_bright:
            fade = min(fade, latest_bright-appear)
        if stop-appear < 12 or (not initial or later) and fade < 1:
            raise DiagramLayoutError("Callout lacks 0.4 seconds of fully visible time")
        group = f"callout_{index}"
        compiler.rail_text(label_name, label["text"], side, near[1])
        compiler.add_shape(leader, _leader(*path[:-1], far), False)
        target = label["target_id"]
        observation_id = f"leader:{target}:{index}"
        compiler.callout_bindings[leader] = ["leader", observation_id]
        compiler.leader_bindings[observation_id] = {
            "target": target, "path": path, "active_from_frac": appear / compiler.frames,
            "active_to_frac": stop / compiler.frames, "index": index,
            "route": "polyline" if len(path) > 2 else "straight",
            "check_obstacles": ir["archetype"] != "nested_compartments" or any(
                row["kind"] == "leader" and row["entities"] == [target] for row in compiler.relations),
        }
        members = [leader, label_name]
        if label["target_id"] == "exterior":
            marker = f"region_{index}"
            compiler.add_shape(marker, shape_expr(Shape("rounded_rect", *far, .44, .27),
                                                  "#698AAA", fill=.52, stroke=0, z=3), False)
            members.insert(0, marker)
        compiler.label_targets[label_name] = label["text"]
        compiler.add_shape(group, f"VGroup({', '.join(members)})", initial)
        if not initial:
            compiler.actions[group].append((appear, appear+fade, f"FadeIn({group})"))
        if later:
            compiler.actions[group].append((stop-fade, stop, f"FadeOut({group})"))
            compiler.retired.append(group)
        for start, end, updated in track:
            first, last = max(start, appear), min(end, stop)
            if first >= last:
                continue
            if (first, last) == (start, end):
                anchor = _shape_anchor(updated, side, fraction)
                compiler.actions[leader].append((start, end, f"Transform({leader}, {_leader(*path[:-1], anchor)})"))
                compiler.leaders.append((path[-2], anchor))
                continue
            # Sample the original easing curve when only part of a transform is visible.
            for frame in range(first, last, 3):
                following = min(frame + 3, last)
                anchor = _tracked_anchor(compiler.initial_shapes[key], track, following, side, fraction)
                compiler.leaders.append((path[-2], anchor))
                expression = f"Transform({leader}, {_leader(*path[:-1], anchor)}, rate_func=linear)"
                compiler.actions[leader].append((frame, following, expression))


def _tracked_anchor(initial, track, frame, side, fraction):
    previous = _shape_anchor(initial, side, fraction)
    for start, end, shape in track:
        if frame <= start:
            break
        following = _shape_anchor(shape, side, fraction)
        if frame < end:
            # Manim's default smooth transform uses a normalized logistic curve.
            t = (frame - start) / (end - start)
            low = 1 / (1 + math.exp(5))
            progress = (1 / (1 + math.exp(5 - 10*t)) - low) / (1 - 2*low)
            return tuple(a + (b-a)*progress for a, b in zip(previous, following))
        previous = following
    return previous


def _leader(*path):
    if len(path) == 2:
        near, far = path
        return f"Line({point(*near)}, {point(*far)}, stroke_width=2, color='#CBD5E1').set_z_index(8)"
    vertices = ", ".join(point(*p) for p in path)
    return f"VMobject().set_points_as_corners([{vertices}]).set_stroke('#CBD5E1', 2).set_z_index(8)"
