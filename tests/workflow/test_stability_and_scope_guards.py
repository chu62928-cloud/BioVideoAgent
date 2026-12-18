import pytest

from biovideoagent.agents import researcher as research_agent, planner as scene_plan
from biovideoagent.rendering.plugins import spatial_gradient
from tests.plugins.test_phase2b_plugins import field
from tests.retrieval.test_research_agent import CORE, SOURCE, TEXT
from tests.planning.test_scope_calibration import FACTS, TASK, proposal


@pytest.mark.parametrize("before,after,direction,fragment,absent", [
    (6, 24, "right_to_left", "overshoots equilibrium", "requires net_flux_direction"),
    (24, 6, "right_to_left", "requires net_flux_direction='left_to_right'", None),
    (6, 16, "right_to_left", "overshoots equilibrium", "requires net_flux_direction"),
])
def test_count_conflicts_report_independent_causes(before, after, direction, fragment, absent):
    spec = field("selective_membrane")
    spec["species"][0].update(initial_counts=dict(left=before,right=30-before),
                              final_counts=dict(left=after,right=30-after))
    spec["phases"][0]["net_flux_direction"] = direction
    with pytest.raises(ValueError, match=fragment) as error:
        spatial_gradient.validate(spec)
    message = str(error.value)
    assert "7..23" in message and "midpoint=15" in message
    if absent:
        assert absent not in message


def test_semipermeable_barrier_is_required_for_retained_species():
    spec = field("selective_membrane")
    spec["barrier"]["style"] = "permeable"
    with pytest.raises(ValueError, match='permeant=false requires barrier.style="semi_permeable"'):
        spatial_gradient.validate(spec)


def test_null_primary_uses_pure_plugin_planner_and_auditor():
    from biovideoagent.harness.archetypes import ArchetypeRegistry

    compiled = ArchetypeRegistry().compiled_plugins()
    calls = []
    draft = proposal()
    for shot, archetype in zip(draft["scenes"], ("hinge_valve_aperture","flow_chain","spatial_gradient")):
        shot["archetype"] = archetype
        shot.pop("unsupported_reason")
    def ask(purpose, prompt, context):
        calls.append(purpose)
        if purpose == "lesson_archetype":
            return {"archetype":None,"explicit_external_macro_observation":False}
        assert context["selected_route"] == "compiled_plugins"
        assert set(context["capability_manifest"]) == compiled
        assert scene_plan.MICROSCOPIC_STRUCTURE not in prompt and "conduit_flow" not in prompt
        if purpose == "scene_plan":
            assert prompt == scene_plan.PLUGIN_PLAN_PROMPT
            return draft
        assert purpose == "scene_plan_review" and prompt == scene_plan.PLUGIN_AUDIT_PROMPT
        assert all(s["continuity_from_scene_id"] is None for s in context["current_proposal"]["scenes"])
        return {"decision":"PASS","blocker_issues":[]}
    result = scene_plan.plan(TASK | {"engine":"v6"}, FACTS, ask)
    assert result["review"]["decision"] == "PASS"
    assert calls == ["lesson_archetype","scene_plan","scene_plan_review"]


def test_audit_explains_normalized_diagrams_and_compiler_fields():
    prompt = scene_plan.PLUGIN_AUDIT_PROMPT
    for rule in ("Never return REVISE because continuity_from_scene_id is null on a compiled diagram",
                 "Follow grammar_constraints for topology and motion",
                 "Never require show_arrow or arrow_scale as structured storyboard state fields"):
        assert rule in prompt
    from biovideoagent.harness.archetypes import ArchetypeRegistry
    limits = ArchetypeRegistry().capability_manifest()["spatial_gradient"]["visual_limits"]
    assert 'The archetype is always "spatial_gradient".' in limits["grammar_constraints"][0]
    assert "field_mode values" in limits["grammar_constraints"][0]


@pytest.mark.parametrize("scope_repair", [False, True])
def test_textbook_coverage_stops_search_and_excludes_scope_drift(tmp_path, monkeypatch, scope_repair):
    monkeypatch.setattr(research_agent.ResearchTools,"search_textbook",lambda self,query:[SOURCE])
    purposes = []
    extra = CORE | {"id":"extra","statement":"Optional pathological and molecular detail."}

    def ask(purpose, prompt, context):
        purposes.append(purpose)
        if purpose == "research_action":
            assert purposes.count(purpose) == 1
            assert "stop searching immediately" in prompt and "Only select search_literature" in prompt
            assert context["tools"] == ["search_textbook"]
            return {"tool":"search_textbook","query":"energy transfer"}
        if purpose == "source_relevance":
            return {"sources":[{"id":"1","accepted":True}]}
        assert "unrequested diseases" in prompt and "signaling cascades" in prompt
        if purpose == "fact_sheet":
            claims = [CORE,extra] if scope_repair and "scope_findings" not in context else [CORE]
            return {"claims":claims,"learning_objectives":["Explain transfer."]}
        assert purpose == "fact_review"
        checks = [{"id":"c1","status":"supported","quote":TEXT}]
        if len(context["facts"]["claims"]) > 1:
            checks.append({"id":"extra","status":"out_of_scope"})
        return {"coverage":True,"missing_mechanisms":[],"checks":checks}

    result = research_agent.freeze_facts(tmp_path,{"request":"Explain energy transfer.","engine":"v6"},
                                         ask,lambda *_:None,retriever=object())
    assert result["verified"] and [c["id"] for c in result["claims"]] == ["c1"]
    assert purposes.count("fact_review") == (2 if scope_repair else 1)
