from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from biology_expert.harness.archetypes import ArchetypePlugin, ArchetypeRegistry
from biology_expert.evolution.behavior_checks import TIMES
from biology_expert.evolution.conformance import conformance_passed
from biology_expert.evolution.evolved_runtime import sandbox_call
from biology_expert.evolution.primitive_module import assemble_primitive_module, normalize_manifest
from biology_expert.evolution.sdk_exemplar import SEPARATION_EXEMPLAR_LOGIC, SEPARATION_EXEMPLAR_MANIFEST
from biology_expert.evolution.separation_checks import (
    full_span_separation_check, independent_attachment_check, sequence_times,
)
from biology_expert.harness.draft_validation import validate_draft
from biology_expert.planning.visual_limits import CapabilityGap
from biology_expert.agents.planner import plan

EXAMPLE = SEPARATION_EXEMPLAR_MANIFEST["example_spec"]
PALETTE = EXAMPLE["colors"]
COLORS = tuple(PALETTE[k] for k in ("reference","output","attachment","connector"))
PROBES = SEPARATION_EXEMPLAR_MANIFEST["behavior_probes"]


def frame(*, separate=True, growth=0, docking=False, ghost=False, bridge=False, long=False):
    shape = (320, 400)
    masks = {color:np.zeros(shape,dtype=bool) for color in COLORS}
    ref, product, mark, connector = (masks[color] for color in COLORS)
    top, bottom = (72,252) if separate else (146,174)
    for y in (top,bottom):
        ref[y-5:y+5,45:355] = True
    if not separate or bridge:
        for x in range(50,350,45):
            connector[top+5:bottom-5,x:x+4] = True
    if growth:
        span = round(310*growth)
        product[top+9:top+17,45:45+span] = True
        product[bottom-17:bottom-9,355-span:355] = True
    if docking or ghost:
        span = 268 if long else 24
        mark[top+9:top+17,45:45+span] = True
        mark[bottom-17:bottom-9,355-span:355] = True
    return np.zeros((*shape,3), dtype=np.uint8), np.ones(shape,dtype=bool), masks


def probes():
    full = PROBES["full_sequence_spec"]
    return {
        "separate_only_spec":{.05:frame(separate=False),.95:frame()},
        "dual_full_duplex_spec":{.95:frame(growth=1)},
        "attachment_off_spec":{t:frame(growth=t if t < .90 else 1) for t in TIMES},
        "attachment_only_spec":{t:frame(docking=t>.66) for t in (*TIMES,.34)},
        "full_sequence_spec":{t:frame(separate=t>=.28, docking=t>=.52,
                                     growth=0 if t<.62 else min(1,(t-.62)/.25))
                              for t in sequence_times(full)},
    }


@pytest.mark.parametrize("defect", ["local_shape","connecting_residue"])
def test_f1_rejects_joined_pairs_or_central_residue(defect):
    reference = probes()
    assert all(row["passed"] for row in full_span_separation_check(reference,*COLORS))
    reference["dual_full_duplex_spec"][.95] = (frame(separate=False,growth=1) if defect=="local_shape"
                                               else frame(growth=1,bridge=True))
    assert full_span_separation_check(reference,*COLORS)[-1]["passed"] is False


@pytest.mark.parametrize("defect", ["leak_when_off","long_mark"])
def test_f2_rejects_leakage_and_long_imitations(defect):
    reference = probes()
    assert all(row["passed"] for row in independent_attachment_check(reference,PROBES,*COLORS))
    if defect=="leak_when_off":
        reference["attachment_off_spec"][.25]=frame(growth=.3,ghost=True)
    else:
        reference["attachment_only_spec"][.95]=frame(docking=True,long=True)
    assert any(row["passed"] is False for row in independent_attachment_check(reference,PROBES,*COLORS))


def test_separation_profile_cannot_substitute_legacy_checks():
    from biology_expert.evolution.conformance import CHECKS
    from biology_expert.evolution.behavior_checks import BEHAVIOR_CHECKS

    legacy = {"passed":True,"checks":{key:{"passed":True} for key in CHECKS+BEHAVIOR_CHECKS}}
    manifest=normalize_manifest(SEPARATION_EXEMPLAR_MANIFEST)
    assert not conformance_passed(legacy,require_behavior=True,capabilities=manifest.capabilities)
    invalid = deepcopy(SEPARATION_EXEMPLAR_MANIFEST)
    invalid["behavior_probes"]["attachment_off_spec"] = PROBES["attachment_off_spec"] | {"attachment":[0,1]}
    with pytest.raises(ValueError,match="attachment_off_spec"):
        normalize_manifest(invalid)


@pytest.mark.skipif(not Path("/root/autodl-tmp/code2biovideo/env").is_dir(), reason="Requires renderer sandbox host")
def test_separation_author_fixture_passes_encoded_checks(tmp_path):
    manifest = normalize_manifest(SEPARATION_EXEMPLAR_MANIFEST)
    generated = assemble_primitive_module(manifest, SEPARATION_EXEMPLAR_LOGIC)
    report = sandbox_call(generated.encode(), "verify", primitive_name=manifest.name, destination=tmp_path/"verified")
    assert len(report["checks"])==11
    assert conformance_passed(report,require_behavior=True,capabilities=manifest.capabilities), {
        key:row for key,row in report["checks"].items() if not row["passed"]
    }


def test_connector_palette_repair_keeps_four_role_colors():
    original = PALETTE | {"connector":"#9797A2"}
    class Plugin:
        @staticmethod
        def validate(ir):
            rgb = [tuple(bytes.fromhex(ir["colors"][k][1:])) for k in ("connector","reference","output","attachment")]
            if any(max(abs(a-b) for a,b in zip(rgb[0], other)) < 60 for other in rgb[1:]):
                raise ValueError("colors.connector and colors.reference need RGB channel diff >=60")
            return ir
    adjusted = {}
    locked = {key:value for key,value in PALETTE.items() if key!="connector"}
    result = validate_draft(Plugin(),{"colors":original},locked_palette=locked,auto_adjusted_colors=adjusted)
    assert set(adjusted)=={"connector"}
    assert result["colors"] == locked | {"connector":adjusted["connector"]["to"]}


def test_new_profile_accepts_frozen_requirements_and_keeps_contact_gap(monkeypatch,tmp_path):
    from biology_expert.harness import archetypes
    from tests.workflow.test_fault_replay_and_capability_gate import TASK

    actual=ArchetypeRegistry(primitive_dir=tmp_path)
    manifest=normalize_manifest(SEPARATION_EXEMPLAR_MANIFEST)
    actual.register(ArchetypePlugin(manifest.name,manifest.summary,manifest.prompt,dict,None,None,
                                   capabilities=frozenset(manifest.capabilities),visual_limits=manifest.visual_limits))
    monkeypatch.setattr(archetypes,"ArchetypeRegistry",lambda:actual)
    rows=[
        ("full_separation","two DNA strands separating by heating","Show both full strands separating.",["full_span_separation"]),
        ("docking","primers base pairing to each template","Show a short mark attaching to each separated track.",["independent_attachment"]),
        ("growth","synthesizing new strands","Show visible growth along each corresponding track.",["template_guided_growth"]),
        ("outcome","two separate double-stranded copies","Show two visibly independent pairs.",[]),
    ]
    events=[dict(event_id=i,subject_or_action=s,visual_requirement=v,required_capabilities=c) for i,s,v,c in rows]
    task=TASK|{"engine":"v6","duration":15,"request":"Show a paired process."}
    def ask(purpose,*_):
        assert purpose=="lesson_archetype"
        return {"archetype":manifest.name,"required_capabilities":["particle_adhesion","contact_transfer"]}
    reply=plan(task,{},ask,visual_intent={"non_negotiable_visual_events":events},preflight_only=True)
    assert reply["eligible_plugins"]==[manifest.name] and reply["non_negotiable_visual_events"]==events
    # A downstream selector cannot expand the frozen requirements, even with known tags.
    transport = dict(event_id="deposit",subject_or_action="contact transfer",
                     visual_requirement="Deposit particles across distinct moving subjects.",required_capabilities=["contact_transfer"])
    with pytest.raises(CapabilityGap) as error:
        plan(task,{},ask,visual_intent={"non_negotiable_visual_events":[transport]},preflight_only=True)
    assert error.value.details["required_capabilities"]==["contact_transfer"]
