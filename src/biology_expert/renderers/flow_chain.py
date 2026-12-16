"""Topology-only contract and bounded label layout for rigid-subject diagrams."""
import math
from dataclasses import dataclass

from ..rendering.overlay_composer import font, WIDTH, TITLE_HEIGHT, STAGE_HEIGHT


FLOW_PROMPT = """When the shot teaches directed transfer or regulation between rigid subjects,
return {archetype:"flow_chain", nodes:[{id,entity_name,role_label,visual_kind}],
edges:[{from,to,edge_type,start_frac,end_frac,initial_state?}], node_events:[{node_id,start_frac}]}.
initial_state is an optional per-edge field ("hidden"|"dim"|"visible"), NEVER a top-level key. For each edge require start_frac < end_frac even for concurrent activations. Use the duration of the reveal state for the activation interval. Convert every explicit state boundary into fractions of scene duration. An empty connector opening must last through the entire specified hold. Activate concurrent role labels together at their state boundary. Use the frozen scene's display order, English names, timing and relations. visual_kind is
organism or symbol. role_label is empty unless the scene asks for it. A node event reveals
its role label and keeps it visible. Include exactly one node_event per nonempty role_label. Set role_label="" if that role is not revealed within this shot; a start_frac of 1.0 has no visible frame. Context nodes may remain unconnected until a later scene. Use organism for real individuals, animals, plants and organs (reviewed silhouettes); reserve symbol for abstract signals, substances, energy sources and compartments. edge_type is
energy, matter, signal or inhibition. initial_state is hidden (default) or dim for a placeholder or visible for an inherited complete edge. Edges remain visible after their activation.
Supply no coordinates. For other mechanisms use the other diagram archetypes below.
"""


TOP_LEVEL_REQUIRED = "archetype nodes edges node_events"
TOP_LEVEL_OPTIONAL = ""
ALLOWED_FIELDS = frozenset((TOP_LEVEL_REQUIRED + " " + TOP_LEVEL_OPTIONAL).split())


def validate_flow(ir):
    from ..ir_fields import ValidationCollector, is_fraction
    c = ValidationCollector()
    ir = dict(node_events=[]) | ir if isinstance(ir,dict) else {}
    c.check_fields(ir,"flow_chain",TOP_LEVEL_REQUIRED,TOP_LEVEL_OPTIONAL)
    if "initial_state" in ir:
        c.error("initial_state belongs inside each edges[i] item, not at the top level of flow_chain")
    c.check_choice(ir,"flow_chain","archetype",["flow_chain"])
    nodes = {}
    for path,node in c.rows(ir,"nodes"):
        c.check_fields(node,path,"id entity_name role_label visual_kind")
        for key in ("id","entity_name","role_label"):
            value=node.get(key)
            c.add(isinstance(value,str) and (key=="role_label" or value.strip()),f"{path}.{key}: expected text")
        c.check_choice(node,path,"visual_kind",("organism","symbol"))
        key=node.get("id")
        if isinstance(key,str):
            c.add(key not in nodes,f"{path}.id={key!r} already registered")
            nodes[key]=node
    used=set()
    for path,edge in c.rows(ir,"edges"):
        c.check_fields(edge,path,"from to edge_type start_frac end_frac","initial_state")
        if "initial_state" in edge:
            c.check_choice(edge,path,"initial_state",("hidden","dim","visible"))
        c.check_choice(edge,path,"edge_type",("energy","matter","signal","inhibition"))
        for key in ("from","to"):
            if c.check_choice(edge,path,key,list(nodes)):
                used.add(edge[key])
        c.add(edge.get("from")!=edge.get("to"),f"{path}: endpoints must differ")
        c.window(edge,path)
    c.add(bool(used),"At least one relation with declared endpoints is required")
    roles={k for k,v in nodes.items() if v.get("role_label")}
    starts=set()
    for path,event in c.rows(ir,"node_events"):
        c.check_fields(event,path,"node_id start_frac")
        if c.check_choice(event,path,"node_id",sorted(roles)):
            key=event["node_id"]
            c.add(key not in starts,f"{path}: duplicate role activation for {key}")
            starts.add(key)
        start=event.get("start_frac")
        c.add(is_fraction(start) and start<1,f"{path}.start_frac={start!r}; expected [0,1)")
    c.add(starts==roles,f"Missing role activation for {sorted(roles-starts)}")
    c.raise_if_any("flow_chain")
    return ir


class LayoutConflict(ValueError):
    def __init__(self, object_ids, time_window, overflow_px):
        self.details = dict(object_ids=list(object_ids), time_window=time_window, overflow_px=math.ceil(overflow_px))
        super().__init__(f"Reduce simultaneous content or split the shot: {self.details}")


@dataclass(frozen=True)
class SmartLabel:
    lines: tuple
    size: int
    center: tuple
    box: tuple

    @classmethod
    def fit(cls, text, object_id, slots, time_window, occupied, nominal=34, minimum=23):
        words = text.split()
        if not words:
            raise ValueError("Empty label")
        splits = [(text,)] + [( " ".join(words[:i]), " ".join(words[i:])) for i in range(1,len(words))]
        conflicts = {object_id}
        overflow = math.inf
        for left, top, right, bottom in slots:
            x, y = (left+right)/2, (top+bottom)/2
            for size in range(nominal, minimum-1, -1):
                face = font(size)
                for lines in sorted(splits, key=lambda s: (len(s), max(face.getlength(t) for t in s))):
                    w = max(face.getlength(t) for t in lines) + 8
                    h = len(lines)*(size+5)
                    box = (x-w/2, y-h/2, x+w/2, y+h/2)
                    excess = max(w-(right-left), h-(bottom-top), 0)
                    for key, (a,b,c,d), (start,end) in occupied:
                        if max(time_window[0],start) < min(time_window[1],end):
                            overlap = min(min(c,box[2])-max(a,box[0]), min(d,box[3])-max(b,box[1]))
                            if overlap > 0:
                                conflicts.add(key)
                                excess = max(excess, overlap)
                    overflow = min(overflow, excess)
                    if excess == 0:
                        occupied.append((object_id,box,time_window))
                        return cls(lines, size, (x,y), box)
        raise LayoutConflict(sorted(conflicts), time_window, overflow)


def compile_flow(ir, scene, folder, run, replacements=None):
    from PIL import Image
    from ..rendering.diagram_compiler import CompiledDiagram
    from ..rendering.rigid_sprite import fetch_or_generate_sprite
    from ..workflows.artifacts import save
    from ..state import digest
    ir = validate_flow(ir)
    nodes = ir["nodes"]
    count = len(nodes)
    left, right = 60, WIDTH-60
    top, bottom = TITLE_HEIGHT+16, TITLE_HEIGHT+STAGE_HEIGHT-16
    width = (right-left)/count
    starts = {e["node_id"]:e["start_frac"] for e in ir["node_events"]}
    palette = {e["entity"].casefold():e["color"] for e in scene.get("entity_style_guide",[]) if e.get("color")}
    occupied, objects, events, centers = [], [], [], {}
    masks = {}
    edges = ir["edges"]
    # Linear chains preserve the declared display order. Long or return edges use a polygon layout.
    indices = {n["id"]:i for i,n in enumerate(nodes)}
    polygon = count > 2 and any(abs(indices[e["from"]]-indices[e["to"]]) > 1 for e in edges)
    for i,node in enumerate(nodes):
        name, key = node["entity_name"], node["id"]
        if polygon:
            angle = -math.pi/2 + 2*math.pi*i/count
            x,y = 640+430*math.cos(angle), (top+bottom)/2+145*math.sin(angle)
        else:
            x,y = left+(i+.5)*width, 300
        color = palette.get(name.casefold(), ["#83C59B","#E1C6A5","#DF9B76","#76ABD5"][i%4])
        w,h = min(width*.46,180), 160 if not polygon else 105
        asset = None
        if node["visual_kind"] == "organism":
            geometry = next((row.get("geometry","") for row in scene.get("entity_style_guide",[])
                             if row["entity"].casefold()==name.casefold()), "")
            bound = getattr(run,"bound_sprites",{}).get(key,{})
            if bound and bound.get("entity_name","").casefold()==name.casefold() and bound.get("color")==color:
                from pathlib import Path
                source = Path(bound["path"])
                if digest(source)!=bound["sha256"]:
                    raise ValueError("Bound sprite content changed")
            else:
                source = fetch_or_generate_sprite(name, color, run.root, run, scene["scene_id"], geometry, replace_sha=(replacements or {}).get(key))
            asset = "sprite_" + digest(source) + ".svg"
            from ..rendering.rigid_sprite import vector_outline
            vector_outline(source, folder/asset)
            with Image.open(source) as image:
                masks[key] = image.getchannel("A")
                factor = min(w/image.width,h/image.height)
                w,h = image.width*factor,image.height*factor
        centers[key] = (x,y,w,h)
        objects.append(dict(id=key,role="subject",center=[x,y],width=w,height=h,color=color,asset=asset))
        occupied.append((key,(x-w/2,y-h/2,x+w/2,y+h/2),(0,1)))
    for node in nodes:
        key = node["id"]
        x,y,w,h = centers[key]
        for role, text, start, dy in [("name",node["entity_name"],0,46),("role",node["role_label"],starts.get(key,0),122)]:
            if not text:
                continue
            label_id = role+":"+key
            baseline = y+h/2+dy
            slots = [(max(left,x-width*.47), cy-39,min(right,x+width*.47),cy+39)
                     for cy in (baseline, y-h/2-dy) if top+39 <= cy <= bottom-39]
            if not slots:
                raise LayoutConflict([label_id],(start,1),78)
            label = SmartLabel.fit(text,label_id,slots,(start,1),occupied)
            objects.append(dict(id=label_id,role="label",lines=label.lines,size=label.size,
                                center=label.center,box=label.box,start=start))
            if role == "role":
                events.append(dict(kind="label",id=label_id,start=start,box=label.box))
    for i,edge in enumerate(edges):
        a,b = (centers[edge[k]] for k in ("from","to"))
        dx,dy = b[0]-a[0],b[1]-a[1]
        length = math.hypot(dx,dy)
        def endpoint(key, center, sign):
            x,y,w,h = center
            mask = masks.get(key)
            ux,uy = sign*dx/length,sign*dy/length
            if mask is None:
                radius = min(w,h)/2
                return [x+radius*ux,y+radius*uy]
            # Walk inward on the connection axis to the outermost painted pixel.
            for radius in range(math.ceil(math.hypot(w,h)/2),-1,-1):
                px = math.floor((.5+radius*ux/w)*mask.width)
                py = math.floor((.5+radius*uy/h)*mask.height)
                if 0 <= px < mask.width and 0 <= py < mask.height and mask.getpixel((px,py)) >= 110:
                    return [x+radius*ux,y+radius*uy]
            raise LayoutConflict([key],(edge["start_frac"],1),1)
        begin = endpoint(edge["from"],a,1)
        end = endpoint(edge["to"],b,-1)
        if (end[0]-begin[0])*dx+(end[1]-begin[1])*dy < 35*length:
            raise LayoutConflict([edge["from"],edge["to"]],(edge["start_frac"],1),35)
        events.append(dict(kind=edge["edge_type"],id=f"edge_{i}",begin=begin,end=end,
                           initial_state=edge.get("initial_state","hidden"),start=edge["start_frac"],stop=edge["end_frac"]))
    registry = dict(objects=objects,events=events,duration=scene["duration"])
    save(folder/"object_registry.json",registry)
    save(folder/"diagram_ir.json",ir)
    save(folder/"diagram_pipeline.json",dict(pipeline="flow_chain",attempt=run.relative(folder)))
    code = CompiledDiagram("from manim import *\nclass Lesson(Scene):\n    def construct(self):\n        self.wait(1)",[])
    code.flow_registry = registry
    return code
