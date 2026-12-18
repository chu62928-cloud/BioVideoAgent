from types import SimpleNamespace

import pytest
from PIL import ImageDraw

from biovideoagent.rendering.plugins import hinge_valve_aperture as hinge, spatial_gradient as gradient
from biovideoagent.harness.archetypes import ArchetypeRegistry
from biovideoagent.workflows.production import LessonServices
from biovideoagent.rendering.overlay_composer import OverlayComposer, measure_layout
from biovideoagent.workflows.artifacts import save
from tests.workflow.test_harness_loop import Fixture


def aperture(mode):
    sequence = {"curtain_cover":[0,1,0],"radial_aperture":[1,.3],
                "paired_pore":[0,1],"hinged_valve":[0,1,0]}[mode]
    transitions = [dict(id="open_or_close",start_frac=.05,end_frac=.35,to_value=sequence[1])]
    if len(sequence)==3:
        transitions.append(dict(id="return",start_frac=.65,end_frac=.95,to_value=sequence[2]))
    return dict(archetype=hinge.NAME,mechanism_mode=mode,initial_value=sequence[0],transitions=transitions,
                reference_structure=dict(id="ref",label="Reference",color="#408FD0"),
                moving_structure=dict(id="part",label="Moving part",color="#F29372"),
                flow_cue=dict(direction="forward",start_frac=.36,end_frac=.64) if mode=="hinged_valve" else None,
                label_events=[dict(target_id="ref",text="Reference",start_frac=0),dict(target_id="part",text="Moving part",start_frac=.4)])


def field(mode):
    sides=["center"] if mode=="open_medium" else ["left","right"]
    regions=[dict(id=k,side=k,label=k.title(),tint_color="#28394A") for k in sides]
    a,b=({"center":16},{"center":16}) if len(sides)==1 else ({"left":8,"right":8},{"left":8,"right":8})
    if mode=="selective_membrane":
        a={"left":14,"right":2}
    species=[dict(id="mobile",label="Mobile",shape="circle",color="#F3A452",permeant=True,
                  initial_counts=a,final_counts=b)]
    if mode=="selective_membrane":
        species.append(dict(id="fixed",label="Retained",shape="square",color="#49CBF4",permeant=False,
                            initial_counts={"left":6},final_counts={"left":6}))
    process,direction={"open_medium":("diffuse","outward"),"selective_membrane":("osmosis_net_flow","left_to_right"),
                       "equilibrium_exchange":("dynamic_equilibrium","balanced_zero")}[mode]
    return dict(archetype=gradient.NAME,field_mode=mode,regions=regions,barrier=dict(id="barrier",label="Boundary",
                style="semi_permeable" if len(sides)==2 else "none"),species=species,phases=[
                dict(id="move",start_frac=0,end_frac=1,process=process,active_species_ids=["mobile"],
                     net_flux_direction=direction)],label_events=[dict(target_id=s["id"],text=s["label"],start_frac=.1) for s in species+(regions if len(regions)==2 else [])])


def compile_case(mode,folder):
    ir=aperture(mode) if mode in hinge.MODES else field(mode)
    plugin=ArchetypeRegistry().plugins[ir["archetype"]]
    scene=dict(scene_id="offline",duration=2,title="Observation",captions=[])
    code=plugin.compile(ir,scene,folder,SimpleNamespace(relative=str))
    return plugin,scene,code


@pytest.mark.parametrize("mode",[*hinge.MODES,*gradient.MODES])
def test_release_frame_measurements(tmp_path,mode):
    plugin,scene,code=compile_case(mode,tmp_path)
    services=LessonServices(SimpleNamespace(root=tmp_path,overlay=OverlayComposer()),{})
    movie,report=services.render(code,{"contract":scene},tmp_path,plugin)
    assert movie.is_file() and report["passed"], report


@pytest.mark.parametrize("mode,fault",[
    ("curtain_cover","no_reopening"),("curtain_cover","freeze"),("curtain_cover","reverse"),("radial_aperture","zoom"),("paired_pore","freeze"),
    ("hinged_valve","reverse_leak"),("hinged_valve","closed_reverse_leak"),("equilibrium_exchange","freeze"),("selective_membrane","reverse"),
    ("selective_membrane","solute_leak"),("open_medium","hollow")])
def test_reject_corrupt_video(tmp_path,mode,fault):
    plugin,scene,code=compile_case(mode,tmp_path)
    if mode=="curtain_cover" and fault=="reverse":
        # A symmetric close/reopen sequence is time-reversal invariant.
        ir=aperture(mode)
        ir["transitions"]=ir["transitions"][:1]
        code=plugin.compile(ir,scene,tmp_path,SimpleNamespace(relative=str))
    if fault=="closed_reverse_leak":
        ir=aperture(mode)
        ir["transitions"]=[dict(id="open",start_frac=.7,end_frac=1,to_value=1)]
        ir["flow_cue"]=dict(direction="reverse_blocked",start_frac=.1,end_frac=.6)
        code=plugin.compile(ir,scene,tmp_path,SimpleNamespace(relative=str))
        assert plugin.audit_l0(code.render(tmp_path),code.registry)["passed"]
    original=code.image
    def corrupted(t):
        sample={"freeze":0,"reverse":1-t,"no_reopening":min(t,.5)}.get(fault,t)
        image=original(sample)
        draw=ImageDraw.Draw(image)
        if fault=="zoom":
            image=image.resize((round(1280*(1+.4*t)),round(720*(1+.4*t)))).crop((0,0,1280,720))
        if fault=="reverse_leak" and .36<=t<=.64:
            draw.rectangle((630,245,650,465),fill="#080D15")
            y=265+180*(t-.36)/.28
            draw.ellipse((632,y-8,648,y+8),fill="#FF39E2")
        if fault=="closed_reverse_leak" and .1<=t<=.6:
            draw.rectangle((631,248,649,359),fill="#080D15")
            y=256+200*(t-.1)/.5
            draw.ellipse((632,y-8,648,y+8),fill="#FF39E2")
        if fault=="solute_leak" and t>.35:
            draw.rectangle((865,445,877,457),fill="#49CBF4")
        if fault=="hollow" and t>.6:
            draw.ellipse((580,300,700,412),fill="#28394A")
        return image
    code.image=corrupted
    verdict=plugin.audit_l0(code.render(tmp_path),code.registry)
    assert any(not e["passed"] and not e["id"].endswith("_label") for e in verdict["events"]),verdict


def test_three_plugins_in_persistent_loop(tmp_path):
    fx=Fixture(tmp_path)
    specs=[dict(archetype="flow_chain",nodes=[dict(id=k,entity_name=k,role_label="",visual_kind="symbol")
          for k in ("source","target")],edges=[{"from":"source","to":"target","edge_type":"signal",
          "start_frac":.1,"end_frac":.9}],node_events=[]),aperture("curtain_cover"),field("open_medium")]
    fx.relative=str
    save(tmp_path/"storyboard.json",dict(scenes=[dict(scene_id=sid,duration=2) for sid in ("a","b","c")]))
    fx.restart()
    def render(code,state,folder,plugin):
        path=folder/"test_video"
        path.write_text(plugin.name)
        return path,{"passed":True}
    fx.render=render
    for sid,ir in zip(("a","b","c"),specs):
        fx.actions.extend([("update_scene_spec",dict(scene_id=sid,archetype=ir["archetype"],spec=ir)),
                           ("render_and_check_l0",dict(scene_id=sid))])
    fx.verdicts=["PASS"]*3
    assert fx.runner.run()["release_approved"] and not fx.actions


def test_uniform_subtitle_font():
    captions=[dict(text=text,start=i,end=i+1) for i,text in enumerate(("One.",
          "Individual particles keep moving in both directions even when the concentrations on both sides are equal."))]
    report=measure_layout(dict(captions=captions,title="Equilibrium",duration=2))
    boxes=[e for e in report["elements"] if e["zone"]=="subtitle"]
    assert not report["unplaced"] and not report["out_of_bounds_count"]
    assert [e["font_size"] for e in boxes]==[31,31] and "\n" in boxes[1]["text"]


@pytest.mark.parametrize("case",["foreign_id","overlap","invalid_value","new_particle","impermeant_transfer","unbalanced"])
def test_invalid_semantic_contract(case):
    if case in ("foreign_id","overlap","invalid_value"):
        ir=aperture("curtain_cover")
        if case=="foreign_id":
            ir["transitions"][0]["active_auxiliary_ids"]=["absent"]
        elif case=="overlap":
            ir["transitions"][1]["start_frac"]=.2
        else:
            ir["initial_value"]=1.1
        validator=hinge.validate
    else:
        ir=field("equilibrium_exchange" if case=="unbalanced" else "selective_membrane")
        if case=="new_particle":
            ir["species"][0]["final_counts"]["left"]+=1
        elif case=="impermeant_transfer":
            ir["species"][1]["final_counts"]={"left":5,"right":1}
        else:
            for key in ("initial_counts","final_counts"):
                ir["species"][0][key]={"left":9,"right":7}
        validator=gradient.validate
    with pytest.raises(ValueError):
        validator(ir)
