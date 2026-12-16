"""Abstract authoring example. CI assembles and verifies these exact strings."""

EXEMPLAR_MANIFEST = {
    "name": "parallel_track_motion",
    "summary": "Colored markers travel on two fixed parallel tracks.",
    "visual_conventions": "Each marker keeps its color. The host places labels in the safe margins.",
    "prompt": "Use exactly two tracks with distinct hex colors and one label event per track.",
    "visual_limits": {
        "max_reference_colors": 1, "max_output_colors": 2, "max_managed_labels": 2,
        "supports_extra_sprites": False, "supports_direction_arrows": False,
        "supports_independent_object_translation": False,
        "grammar_constraints": ["Keep two fixed tracks. Move one colored marker along each track."],
    },
    "example_spec": {
        "tracks": [
            {"id": "upper", "label": "Upper track", "color": "#FF8A35"},
            {"id": "lower", "label": "Lower track", "color": "#42CBE2"},
        ],
        "label_events": [
            {"target_id": "upper", "text": "Upper track", "start_frac": 0},
            {"target_id": "lower", "text": "Lower track", "start_frac": 0},
        ],
    },
}

EXEMPLAR_LOGIC_CODE = """def validate_payload(payload):
    c = ValidationCollector()
    if not c.check_fields(payload, NAME, ["tracks"]):
        c.raise_if_any(NAME)
    ids, colors = set(), set()
    tracks = list(c.rows(payload, "tracks"))
    c.add(len(tracks) == 2, "Expected two tracks")
    for path, track in tracks:
        if c.check_fields(track, path, ["id", "label", "color"]):
            c.structure(track, path, ids)
            if isinstance(track["color"], str):
                colors.add(track["color"].lower())
    c.add(len(colors) == 2, "Track colors must be distinct")
    c.raise_if_any(NAME)
    return ids

def compile_ir(ir, scene, folder, ctx):
    payload = validate(ir, labels_required=bool(scene.get("diagram_labels")))
    tracks = payload["tracks"]
    anchors = [{"id": event["target_id"], "text": event["text"],
                "target": (370, 255 + 140 * i), "side": "left"}
               for i, track in enumerate(tracks)
               for event in payload.get("label_events", []) if event["target_id"] == track["id"]]
    layout = allocate_label_slots(anchors)
    objects = [track | {"role": "track"} | layout.get(track["id"], {}) for track in tracks]
    return compile_scene(payload, scene, folder, ctx, {"objects": objects}, draw_frame)

def draw_frame(draw, r, t):
    tracks = [obj for obj in r["objects"] if obj["role"] == "track"]
    for i, obj in enumerate(tracks):
        y = 255 + 140 * i
        draw.line((324, y, 956, y), fill="#546475", width=3)
        x = 350 + 550 * t
        draw.ellipse((x - 22, y - 22, x + 22, y + 22), fill=obj["color"])

def audit(video, r):
    samples = Samples(video)
    try:
        start, end = samples.frame(0), samples.frame(1)
        events = []
        for obj in r["objects"]:
            if obj["role"] != "track":
                continue
            a = np.where(mask(start, obj["color"]))[1]
            b = np.where(mask(end, obj["color"]))[1]
            dx = float(b.mean() - a.mean()) if a.size and b.size else 0.0
            passed = bool(a.size >= 100 and b.size >= 100 and dx > 500)
            events.append({"id": obj["id"], "passed": passed, "dx": dx,
                           "start_pixels": int(a.size), "end_pixels": int(b.size)})
        return {"passed": all(event["passed"] for event in events), "events": events}
    finally:
        samples.cap.release()
"""


# Host-maintained SDK exemplar for independently controlled stages.
from .behavior_checks import DELAYED_PROBE as _DELAYED_PROBE, PROBE_NAMES as _PROBE_NAMES

_CONTROL_COLORS = {"reference": "#A8A8A8", "output": "#2588EB", "connector": "#526370"}
_CONTROL_CAPABILITIES = ["continuous_track", "local_opening", "template_guided_growth", "independent_stage_control"]
_CONTROL_SPEC = {
    "opening_mode": "full", "opening": [0.0, 1.0], "local_window": [.12, .88],
    "opening_window":[0,.9], "growth_window":[0,1],
    "growth": [0.0, 1.0], "channels": 2, "colors": _CONTROL_COLORS,
    "label_events": [
        {"target_id":"upper", "text":"Upper path", "start_frac": 0},
        {"target_id":"lower", "text":"Lower path", "start_frac": 0},
    ],
}
_CONTROL_PROBES = {
    "connector_color": _CONTROL_COLORS["connector"],
    "product_color": _CONTROL_COLORS["output"],
    "reference_colors": [_CONTROL_COLORS["reference"]],
    "disjoint_color_counts": {_CONTROL_COLORS[role]: 2 for role in ("reference", "output")},
    _DELAYED_PROBE: _CONTROL_SPEC | {"opening_window":[.45,.85], "growth_window":[.55,.9]},
    **dict(zip(_PROBE_NAMES, (
        _CONTROL_SPEC | {"channels":0, "growth":[0,0]},
        _CONTROL_SPEC | {"channels":1, "opening_mode":"local", "opening":[1,1], "growth":[.3,1]},
        _CONTROL_SPEC | {"opening":[1,1], "growth":[.3,1]},
        _CONTROL_SPEC | {"opening":[1,1], "growth":[1,1]},
    ))),
}
CONTROLLED_EXEMPLAR_MANIFEST = {
    "name":"paired_path_progress",
    "summary":"Two paths open together and independently support zero, one, or two growth traces.",
    "visual_conventions":"Two neutral reference paths remain visible. Colored output grows on the exposed inner side of each enabled path, inside local_window in local mode.",
    "prompt":"opening and growth are normalized [start,end] endpoint pairs. opening_window and growth_window independently control the normalized onset and completion time, default [0,1]. opening_mode is full or local. local_window is the normalized affected span. channels is 0, 1, or 2. colors provides reference, output and background connector hex colors. Use upper and lower label IDs.",
    "example_spec":_CONTROL_SPEC,
    "capabilities":_CONTROL_CAPABILITIES,
    "behavior_probes":_CONTROL_PROBES,
    "visual_limits":{
        "max_reference_colors":1, "max_output_colors":1, "max_managed_labels":2,
        "supports_extra_sprites":False, "supports_direction_arrows":False,
        "supports_independent_object_translation":False,
        "grammar_constraints":[
            "Draw two reference tracks in one shared color and grow one or two traces in one shared output color.",
            "Keep each trace on its own exposed inner side. In local mode confine outputs to local_window and preserve paired flanks.",
            "Use two managed path labels. Explain auxiliary shapes and cues in captions."
        ],
    },
}

CONTROLLED_EXEMPLAR_LOGIC = """def validate_payload(payload):
    c = ValidationCollector()
    if not c.check_fields(payload, NAME, "opening_mode opening local_window growth channels colors", "opening_window growth_window"):
        c.raise_if_any(NAME)
    c.check_choice(payload, NAME, "opening_mode", ["full", "local"])
    n = payload["channels"]
    c.add(type(n) is int and 0 <= n <= 2, "channels must be an integer from 0 to 2")
    for key in ("opening", "growth", "local_window"):
        pair = payload[key]
        c.add(isinstance(pair, list) and len(pair) == 2 and all(fraction(v) for v in pair),
              f"{key} requires two fractions")
    for key in ("opening_window", "growth_window"):
        pair = payload.get(key, [0,1])
        c.add(isinstance(pair, list) and len(pair) == 2 and all(fraction(v) for v in pair) and pair[0] < pair[1],
              f"{key} requires a strictly increasing pair of fractions")
    colors = payload["colors"]
    if c.check_fields(colors, "colors", "reference output connector"):
        for key in ("reference", "output", "connector"):
            color = colors[key]
            c.add(isinstance(color,str) and len(color) == 7 and color[0] == "#"
                  and all(ch in "0123456789abcdefABCDEF" for ch in color[1:]), f"Invalid {key} color")
    c.raise_if_any(NAME)
    keys = ("reference", "output", "connector")
    for index, left in enumerate(keys):
        for right in keys[index+1:]:
            a, b = colors[left], colors[right]
            delta = max(abs(int(a[i:i+2],16)-int(b[i:i+2],16)) for i in (1,3,5))
            c.add(delta >= 60, f"colors.{left} ({a}) and colors.{right} ({b}) must be distinct (RGB channel diff >= 60)")
    c.add(payload["local_window"][0] < payload["local_window"][1], "Inverted local window")
    c.raise_if_any(NAME)
    return ["upper", "lower"]

def compile_ir(ir, scene, folder, ctx):
    spec = validate(ir, labels_required=bool(scene.get("diagram_labels")))
    ys = {"upper": 313, "lower": 407}
    slots = allocate_label_slots([
        {"id": event["target_id"], "text":event["text"],
         "target":(355, ys[event["target_id"]]), "side":"left"}
        for event in spec.get("label_events", [])
    ])
    objects = [{"id":key, "role":"path"} | slots.get(key, {}) for key in ys]
    return compile_scene(spec, scene, folder, ctx, {"objects":objects, "control": spec}, draw_frame)

def at_window(t, window):
    start, end = window
    return max(0, min(1, (t-start)/(end-start)))

def draw_frame(draw, r, t):
    spec = r["control"]
    op = spec["opening"]
    growth = spec["growth"]
    opening = op[0] + at_window(t, spec.get("opening_window", [0,1]))*(op[1]-op[0])
    progress = growth[0] + at_window(t, spec.get("growth_window", [0,1]))*(growth[1]-growth[0])
    start, end = spec["local_window"]
    local = spec["opening_mode"] == "local"
    first_x = math.ceil(520*start)+3 if local else 0
    last_x = math.floor(520*end)-3 if local else 520
    paths, traces = [], []
    for i, sign in enumerate((-1, 1)):
        path = []
        for x in range(380, 901):
            u = (x-380)/520
            effect = 1
            if spec["opening_mode"] == "local":
                effect = max(0, min(1, (u-start)/.015, (end-u)/.015))
            y = 360 + sign*(32 + 24*opening*effect)
            path.append((x,y))
        paths.append(path)
        if i < spec["channels"] and progress > 0 and last_x > first_x:
            length = max(2, round((last_x-first_x+1)*progress))
            trace = [(x, y-12*sign) for x,y in path[first_x:first_x+length]]
            traces.append(trace)
            for x, y in trace[6::42]:
                draw.line((x,y+12*sign,x,y), fill=spec["colors"]["connector"], width=2)

    # Draw inter-track connectors only where the reference tracks remain paired.
    for index in range(12, len(paths[0])-12, 28):
        u = index/520
        if opening <= .15 or (spec["opening_mode"] == "local" and (u < start or u > end)):
            draw.line((paths[0][index], paths[1][index]), fill=spec["colors"]["connector"], width=3)

    # Paint all secondary connectors before the primary strokes they join.
    for path in paths:
        draw.line(path, fill=spec["colors"]["reference"], width=11)
    for trace in traces:
        draw.line(trace, fill=spec["colors"]["output"], width=6)

def audit(video, r):
    spec = r["control"]
    samples = Samples(video)
    try:
        def stats(t):
            image = samples.frame(t)[184:536, 380:901]
            ref = np.where(mask(image,spec["colors"]["reference"]))[0]
            output = np.count_nonzero(mask(image,spec["colors"]["output"]))
            spread = float(np.percentile(ref,95)-np.percentile(ref,5)) if ref.size else 0.0
            return int(ref.size), spread, int(output)

        o_start,o_end = spec.get("opening_window", [0,1])
        g_start,g_end = spec.get("growth_window", [0,1])
        first, final = stats(0), stats(1)
        before_open, after_open = stats(max(0,o_start-.035)), stats(min(1,o_end+.035))
        before_growth, after_growth = stats(max(0,g_start-.035)), stats(min(1,g_end+.035))
        ref = min(first[0], final[0], before_open[0], after_open[0]) > 300
        opening = spec["opening"][1]-spec["opening"][0]
        geometry = abs(opening) <= .2 or (after_open[1]-before_open[1])*opening > 5
        geometry = geometry and abs(first[1]-before_open[1]) <= 3 and abs(final[1]-after_open[1]) <= 3
        growth = spec["growth"][1]-spec["growth"][0]
        if spec["channels"] == 0 or max(spec["growth"]) == 0:
            measured = max(first[2], final[2], before_growth[2], after_growth[2]) <= 15
        elif abs(growth) > .1:
            measured = (after_growth[2]-before_growth[2])*growth > 50
            if spec["growth"][0] == 0:
                measured = measured and before_growth[2] <= 15
        else:
            measured = min(first[2], before_growth[2], after_growth[2], final[2]) >= 25
        events = [{"id":"reference", "passed":bool(ref and geometry), "window":[o_start,o_end]},
                  {"id":"output", "passed":bool(measured), "window":[g_start,g_end],
                   "pixels":[first[2],before_growth[2],after_growth[2],final[2]]}]
        return {"passed":all(event["passed"] for event in events), "events":events}
    finally:
        samples.cap.release()
"""


# This source is a CI fixture and documentation for the author. The registry never
# loads it as a production primitive.
_SPAN_COLORS = {"reference":"#A8A8A8", "output":"#2588EB", "attachment":"#F8C034", "connector":"#59406F"}
_SPAN_SPEC = {
    "separation":[0,1], "attachment":[0,1], "growth":[0,1],
    "separation_window":[.10,.28], "attachment_window":[.37,.52], "growth_window":[.62,.87],
    "opposite_direction":True, "colors":_SPAN_COLORS,
    "label_events":[{"target_id":role,"text":f"{role.title()} track","start_frac":0}
                    for role in ("upper","lower")],
}
_SPAN_GROWTH = _SPAN_SPEC | {"separation":[1,1],"attachment":[0,0],"growth":[0,1],
                            "separation_window":[0,1],"attachment_window":[0,1],"growth_window":[0,.82]}
SEPARATION_EXEMPLAR_MANIFEST = {
    "name":"parallel_detach_dock",
    "summary":"Two aligned paths detach along their whole span, receive optional short marks, and extend their own output.",
    "visual_conventions":"Draw paired paths with crossbars, then remove the crossbars as the full paths separate. "
                         "A short independent mark can approach the inner face of each path. Each full output hugs its own path.",
    "prompt":"Use three endpoint pairs separation, attachment, growth and corresponding timing pairs ending in _window. "
             "Static phases use equal endpoints and full windows; post-cut shots can start with existing detached paths or marks. "
             "Set attachment endpoints to zero when the shot needs no marks. opposite_direction places the two origins "
             "at opposite horizontal ends. colors has reference, output, attachment and connector. The path label IDs are upper and lower.",
    "example_spec":_SPAN_SPEC,
    "capabilities":["continuous_track","full_span_separation","independent_attachment",
                    "template_guided_growth","independent_stage_control"],
    "behavior_probes":{
        "reference_colors":[_SPAN_COLORS["reference"]], "product_color":_SPAN_COLORS["output"],
        "attachment_color":_SPAN_COLORS["attachment"], "connector_color":_SPAN_COLORS["connector"],
        "disjoint_color_counts":{_SPAN_COLORS[role]:2 for role in ("reference","output")},
        "separate_only_spec":_SPAN_SPEC | {"attachment":[0,0],"growth":[0,0],
                                          "attachment_window":[0,1],"growth_window":[0,1]},
        "dual_full_duplex_spec":_SPAN_GROWTH,
        "attachment_off_spec":_SPAN_GROWTH,
        "attachment_only_spec":_SPAN_GROWTH | {"attachment":[0,1],"attachment_window":[.38,.66],
                                               "growth":[0,0],"growth_window":[0,1]},
        "full_sequence_spec":_SPAN_SPEC,
    },
    "visual_limits":{
        "max_reference_colors":1, "max_output_colors":1, "max_attachment_colors":1, "max_managed_labels":2,
        "supports_extra_sprites":True, "supports_direction_arrows":False,
        "supports_independent_object_translation":False,
        "grammar_constraints":[
            "Move both continuous tracks apart across their entire length. Connectors only link the paired starting tracks.",
            "Each track can receive one independent short mark toward its inner face. Draw no other independent object.",
            "Extend output on each detached path; keep a clear empty band between the two completed pairs.",
        ],
    },
}
SEPARATION_EXEMPLAR_LOGIC = """def validate_payload(payload):
    c = ValidationCollector()
    fields = "separation attachment growth separation_window attachment_window growth_window colors opposite_direction"
    if not c.check_fields(payload, NAME, fields):
        c.raise_if_any(NAME)
    for key in ("separation", "attachment", "growth"):
        values = payload[key]
        c.add(isinstance(values,list) and len(values) == 2 and all(fraction(v) for v in values),
              f"{key} needs two normalized endpoint values")
        window = payload[key + "_window"]
        c.add(isinstance(window,list) and len(window) == 2 and all(fraction(v) for v in window)
              and window[0] < window[1], f"{key}_window needs two increasing normalized values")
    c.add(type(payload["opposite_direction"]) is bool, "opposite_direction must be a boolean")
    colors = payload["colors"]
    keys = ("reference","output","attachment","connector")
    if c.add(isinstance(colors,dict) and set(colors) == set(keys), "Use the four role colors"):
        rgb = {}
        for key in keys:
            value = colors[key]
            if c.add(isinstance(value,str) and len(value) == 7 and value[0] == "#" and
                     all(ch in "0123456789abcdefABCDEF" for ch in value[1:]), f"colors.{key} must be #RRGGBB"):
                rgb[key] = [int(value[i:i+2],16) for i in (1,3,5)]
        for i,key in enumerate(keys):
            for other in keys[i+1:]:
                if key in rgb and other in rgb:
                    c.add(max(abs(x-y) for x,y in zip(rgb[key],rgb[other])) >= 60,
                          f"colors.{key} {colors[key]} and colors.{other} {colors[other]} need RGB channel diff >=60")
    c.raise_if_any(NAME)
    return ["upper","lower"]

def compile_ir(ir, scene, folder, ctx):
    spec = validate(ir, labels_required=bool(scene.get("diagram_labels")))
    anchors = {"upper":(355,290),"lower":(355,430)}
    slots = allocate_label_slots([{"id":e["target_id"],"text":e["text"],"target":anchors[e["target_id"]],"side":"left"}
                                 for e in spec.get("label_events",[])])
    objects = [{"id":key,"role":"track"} | slots.get(key,{}) for key in anchors]
    return compile_scene(spec,scene,folder,ctx,{"objects":objects,"control":spec},draw_frame)

def phase(spec,key,t):
    start,end = spec[key+"_window"]
    first,last = spec[key]
    return first+(last-first)*max(0,min(1,(t-start)/(end-start)))

def draw_frame(draw,r,t):
    spec = r["control"]
    color = spec["colors"]
    separation = phase(spec,"separation",t)
    docking = phase(spec,"attachment",t)
    growth = phase(spec,"growth",t)
    top,bottom = [round(360+s*(14+88*separation)) for s in (-1,1)]
    if separation < .15:
        for x in range(400,896,26):
            draw.line((x,top,x,bottom),fill=color["connector"],width=4)
    for index,y in enumerate((top,bottom)):
        inward = 1 if index == 0 else -1
        backwards = index == 1 and spec["opposite_direction"]
        origin,end = (900,380) if backwards else (380,900)
        step = -1 if backwards else 1
        if docking > 0:
            other = origin + round(24*docking)*step
            dy = round(y+inward*(14+16*(1-docking)))
            draw.rectangle((min(origin,other),dy-4,max(origin,other),dy+4),fill=color["attachment"])
        start = origin + step*25 if docking >= .99 else origin
        if growth > 0:
            tip = round(start + growth*(end-start))
            py = y + inward*14
            draw.line((start,py,tip,py),fill=color["output"],width=9)
    draw.line((380,top,900,top),fill=color["reference"],width=11)
    draw.line((380,bottom,900,bottom),fill=color["reference"],width=11)

def audit(video,r):
    spec = r["control"]
    samples = Samples(video)
    try:
        def metrics(t):
            image = samples.frame(t)[184:536,376:906]
            ref = np.where(mask(image,spec["colors"]["reference"]))[0]
            return [int(ref.size),float(np.percentile(ref,95)-np.percentile(ref,5)) if ref.size else 0,
                    int(np.count_nonzero(mask(image,spec["colors"]["attachment"]))),
                    int(np.count_nonzero(mask(image,spec["colors"]["output"])))]

        events = []
        for i,key in enumerate(("separation","attachment","growth"),1):
            start,end = spec[key+"_window"]
            first,last = spec[key]
            before,after = metrics(max(0,start-.04)),metrics(min(1,end+.04))
            change = last-first
            observed = after[i]-before[i]
            valid = min(before[0],after[0]) > 300
            if i == 1:
                valid = valid and (abs(observed) < 7 if abs(change) <= .05 else observed*change > 8)
            elif max(first,last) == 0:
                valid = valid and max(before[i],after[i]) <= 15
            elif abs(change) > .05:
                valid = valid and observed*change > 24
            else:
                valid = valid and min(before[i],after[i]) >= 20
            events.append({"id":key,"passed":bool(valid),"observed":[before[i],after[i]]})
        return {"passed":all(event["passed"] for event in events),"events":events}
    finally:
        samples.cap.release()
"""
