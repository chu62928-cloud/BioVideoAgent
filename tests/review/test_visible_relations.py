from copy import deepcopy

import numpy as np
import pytest
from PIL import Image, ImageDraw

from biovideoagent.rendering.shared_paths import compile_paths
from biovideoagent.review.visible_relations import contract_error, observe


def test_terminal_requires_connection_and_entry_into_each_region():
    target = np.zeros((96, 120), bool)
    target[30:80, 8:49] = target[30:80, 72:114] = True
    shape = Image.new("1", (120,96))
    brush = ImageDraw.Draw(shape)
    brush.line([(60,5),(60,28),(30,51)], fill=1, width=4)
    relation = {"kind":"terminal_inside","targets":2}
    assert observe(np.array(shape),target,relation)["status"] == "FAIL"
    brush.line([(60,28),(91,52)], fill=1,width=4)
    assert observe(np.array(shape),target,relation)["status"] == "PASS"
    brush.rectangle((39,35,45,46),fill=0)
    assert observe(np.array(shape),target,relation)["status"] != "PASS"


@pytest.mark.parametrize("side", ["bottom","left","right","top"])
def test_interface_cannot_cut_across_region(side):
    region = np.zeros((100,100),bool)
    region[24:76,24:76] = True
    band = np.zeros_like(region)
    band[74:77,22:78] = True
    broken = np.roll(band,-15,axis=0)
    angle = ["bottom","right","top","left"].index(side)
    rel = {"kind":"boundary_follows","side":side,"targets":1}
    assert observe(np.rot90(band,angle),region,rel)["status"] == "PASS"
    assert observe(np.rot90(broken,angle),region,rel)["status"] == "FAIL"


def test_shared_path_joint_remains_bound_at_end_pose():
    scene = {"duration":4,"entity_style_guide":[{"entity":"region","color":"#D98978"}]}
    spec = {"paths":{"top":{"opening":[[0,0],[1,1],[2,0]]},
                    "edge":{"opening":[[0,0],[1,-1],[2,0]],"closing":[[0,0],[1,-1.5],[2,0]]}},
            "objects":[{"entity":"region","segments":["top","-edge"],"filled":True,"stroke_width":2}],
            "start":.5,"end":3.5}
    assert "Transform" in compile_paths(spec,scene)
    broken = deepcopy(spec)
    broken["paths"]["edge"]["closing"][0] = [.8,0]
    with pytest.raises(ValueError):
        compile_paths(broken,scene)


def test_unclear_or_unknown_binding_rejected():
    guide=[{"entity":"one","color":"#eab788"},{"entity":"two","color":"#eab788"}]
    row={"id":"join","kind":"terminal_inside","source":"one","target":"two","targets":1,"start":0,"end":3}
    assert contract_error([row],guide,3)
    guide[1]["color"]="#027381"
    assert contract_error([row],guide,3) is None
    assert contract_error([row,row],guide,3)


def test_pixel_gap_counts_empty_cells_between_adjacent_pixels():
    region = np.zeros((100,100),bool)
    region[20:70,20:80] = True
    band = np.zeros_like(region)
    band[70:73,20:80] = True
    relation = {"kind":"boundary_follows","targets":1,"side":"bottom"}
    assert observe(band,region,relation)["components"][0]["median_signed_gap_px"] == 0
    assert observe(np.roll(band,5,axis=0),region,relation)["status"] == "FAIL"


def test_time_window_must_be_covered_even_when_visible_samples_pass(monkeypatch):
    from contextlib import nullcontext
    from types import SimpleNamespace
    from biovideoagent.review import visible_relations as module
    frame = SimpleNamespace(time=0.,width=640,height=360)
    frame.reformat = lambda **kw: SimpleNamespace(to_ndarray=lambda: np.zeros((1,1,3)))
    stream = SimpleNamespace(streams=SimpleNamespace(video=[SimpleNamespace(average_rate=30)]),
                             decode=lambda **kw: [frame])
    monkeypatch.setattr(module.av,"open",lambda path:nullcontext(stream))
    monkeypatch.setattr(module,"color_masks",lambda *args: {"a":None,"b":None})
    monkeypatch.setattr(module,"observe",lambda *args: {"status":"PASS"})
    row = {"id":"edge","kind":"boundary_follows","source":"a","target":"b","start":0,"end":3}
    scene = {"observable_contract":{"visible_relations":[row]},"entity_style_guide":[]}
    assert module.measure_video("movie",scene)["edge"]["passed"] is False


def test_relation_entity_ids_survive_scoping_without_verbatim_caption():
    from biovideoagent.planning.style import scene_context
    from biovideoagent.planning.guidance import DIAGRAM
    guide = [{"entity":"edge group","color":"#776641","geometry":"two contours"},
             {"entity":"inner pipe","color":"#287987","geometry":"forked line"}]
    scene = {"title":"Flow","modality_route":DIAGRAM,"entity_style_guide":guide,
             "observable_contract":{"claim_ids":[],"visible_relations":[{"source":"inner pipe","target":"edge group"}]}}
    assert scene_context(scene, {"claims":[]})["entity_style_guide"] == guide


def test_review_can_edit_one_path_without_regenerating_passed_geometry(tmp_path, monkeypatch):
    from biovideoagent.workflows.lesson import LessonRun
    from biovideoagent.workflows.artifacts import save,load
    from biovideoagent.planning.guidance import DIAGRAM
    scene={"scene_id":"s","duration":3,"diagram_labels":[],"modality_route":DIAGRAM,
           "observable_contract":{"claim_ids":[],"visible_relations":[{"id":"edge"}]},
           "entity_style_guide":[{"entity":"r","geometry":"surface","color":"#cc9944"}]}
    p={"paths":{"edge":{"opening":[[0,0],[1,0]],"closing":[[0,-1],[1,-1]]}},
       "objects":[{"entity":"r","segments":["edge"],"filled":False,"stroke_width":2}],"start":0,"end":3}
    save(tmp_path/"baseline/shared_paths.json",p)
    run=LessonRun(tmp_path,{"duration":3,"budget":6})
    change={"opening":[[0,0],[.5,.1],[1,0]],"closing":[[0,-1],[.5,-.9],[1,-1]]}
    monkeypatch.setattr(run,"ask",lambda purpose,*_: {"edits":{"edge":change}} if purpose=="shared_path_revision" else {})
    code=run.generate_diagram_ir(scene,{"claims":[]},tmp_path/"repair",{"attempt":"baseline","actionable_fix":"curve the edge"})
    assert "Transform" in code
    assert load(tmp_path/"repair/shared_paths.json")==p|{"paths":{"edge":change}}
