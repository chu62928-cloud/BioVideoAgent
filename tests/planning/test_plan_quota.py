from copy import deepcopy

import pytest

from biovideoagent.planning import validation as plan_validation
from biovideoagent.agents import planner as planning
from biovideoagent.retrieval.textbook_figures import rank_figures, terms


FACTS = {"claims": [{"id": "C1"}]}


def proposal():
    def shot(title, route, action, **extra):
        return dict(title=title, archetype=("unsupported" if (route) == "PROGRAMMATIC_DIAGRAM" else None), unsupported_reason="Fixture requires custom geometry", modality_route=route, duration=5, design=f"Show {action} in a stable view.",
                    observable_contract={"claim_ids": ["C1"], "initial_state": title,
                                         "visible_action": action, "end_state": "Docked outline",
                                         "forbidden_errors": ["Invisible contact"]},
                    states=[{"state_id": "pose", "start": 0, "end": 5, "condition_label": "Docking",
                             "visual_state": title}], captions=[{"text": "A contact develops."}], **extra)
    def macro(title, action, **extra):
        return shot(title, planning.GENERATIVE, action, visual_scale=planning.MACRO, **extra)
    return {
        "entity_style_guide": [
            {"entity": "whole_forelimb", "geometry": "Continuous external contour", "color": "#D4A862"},
        ],
        "scenes": [
            shot("Signal gradients", planning.DIAGRAM, "Directional arrows change"),
            shot("Flexible membrane", planning.DIAGRAM, "The rounded membrane bends", visual_scale=planning.MICRO),
            macro("Whole forelimb bends", "The whole forelimb bends steadily"),
            macro("Forelimb settles", "The forelimb holds a stable pose", continuity_from_scene_id="scene_03"),
        ],
    }



def test_plan_review_receives_exact_generative_quota_and_guides_merge_when_full():
    initial = proposal()
    for shot in initial["scenes"]:
        shot["archetype"] = "natural_motion" if shot["modality_route"] == "GENERATIVE_VISUAL" else "spatial_gradient"
        shot.pop("unsupported_reason", None)
    initial["scenes"][-2]["observable_contract"]["transition"] = {
        "kind": "view_change", "allowed_change": "Switch from diagram to external view", "cue": "View the whole limb"}
    revised = deepcopy(initial)
    revised["scenes"][2]["observable_contract"]["visible_action"] = (
        "The forelimb bends and rests on the surface in the same continuous action")
    task = {"request": "Explain limb movement in 20 seconds.", "duration": 20, "backend": "auto", "require_mixed": True}
    n = {"reviews": 0}
    events = []
    def ask(stage, prompt, context):
        if stage == "scene_plan":
            assert "same-subject, same-phase" in prompt
            if not n["reviews"]:
                return initial
            feedback = context["feedback"]
            assert feedback["remaining_generative_slots"] == 0
            assert "FULL (2/2)" in feedback["instruction"] and "MUST merge" in feedback["instruction"]
            assert "max_generative_scenes" in feedback["instruction"]
            return revised
        assert stage == "scene_plan_review"
        assert tuple(context[field] for field in ("current_generative_scenes", "max_generative_scenes",
                                                    "remaining_generative_slots")) == (2, 2, 0)
        assert "do not block an abstract diagram merely to" in prompt
        n["reviews"] += 1
        if n["reviews"] == 1:
            return {"decision": "REVISE", "blocker_issues": ["Clarify the missing macro action without exceeding the cap."],
                    "minor_notes": []}
        return {"decision": "PASS", "blocker_issues": [], "minor_notes": []}
    board = planning.plan(task, FACTS, ask, lambda *row: events.append(row))
    assert sum(s["modality_route"] == planning.GENERATIVE for s in board["scenes"]) == 2
    assert [row[2]["remaining_generative_slots"] for row in events if row[0] == "scene_plan_review"] == [0, 0]


def test_continuity_from_scene_id_matches_underscored_entities_and_blocks_cross_scale():
    authored = proposal()
    authored["scenes"][3]["visual_scale"] = "Macro-Organism"
    board = planning.validate_plan(authored, FACTS, 20)
    assert [item["continuity_from_scene_id"] for item in board["scenes"]] == [None, None, None, "scene_03"]
    assert "whole_forelimb" in [item["entity"] for item in board["scenes"][3]["shared_appearance_lock"]]
    invalid = deepcopy(authored)
    invalid["scenes"].append(deepcopy(authored["scenes"][3]) | {"continuity_from_scene_id": "scene_04"})
    with pytest.raises(planning.PlanStructureError) as failure:
        planning.validate_plan(invalid, FACTS, 25)
    assert {err["field"] for err in failure.value.errors} == {"max_generative_scenes"}
    for src in ("scene_01", "scene_02", "scene_04", "scene_05"):
        invalid = deepcopy(authored)
        invalid["scenes"][3]["continuity_from_scene_id"] = src
        with pytest.raises(planning.PlanStructureError, match="scene_04.continuity_from_scene_id"):
            planning.validate_plan(invalid, FACTS, 20)


def test_dark_bg_luminance_preserves_midtone_colors_and_lifts_near_black_without_hue_flip():
    colors = ["#8B5A2B", "#9C27B0", "#000000", "#250032"]
    guide = [{"entity": name, "geometry": "Distinct contour", "color": color} for name, color in
             zip(("Motor stalk", "Binding cap", "Filament rim", "Terminal lobe"), colors)]
    fixed, log = plan_validation._normalize_palette(guide, [{"title": "Motor stalk, binding cap, filament rim and terminal lobe"}])
    assert [entry["color"] for entry in fixed[:2]] == colors[:2]
    assert len(log) == 2 and all(record["reason"] == "dark_background_luminance" for record in log)
    bright_black = fixed[2]["color"]
    y, h, s = plan_validation._color_metrics(fixed[3]["color"])
    assert plan_validation._color_metrics(bright_black)[0] >= .12 and len(set(plan_validation._hex_rgb(bright_black))) == 1
    assert y >= .12 and s > .2 and abs(h - plan_validation._color_metrics(colors[3])[1]) < .015
    neighboring = [
        {"entity": "Terminal lobe", "geometry": "Enclosing contour", "color": "#8B5A2B", "layer_order": 1},
        {"entity": "Motor stalk", "geometry": "Inner strip", "color": "#925E30", "layer_order": 2},
    ]
    layered, changes = plan_validation._normalize_palette(neighboring, [{"title": "Terminal lobe surrounds motor stalk"}])
    assert changes[0]["reason"] == "adjacent_layer_contrast"
    assert plan_validation._layer_contrast(*(row["color"] for row in layered))
    for new, old in zip(layered, neighboring):
        assert abs(plan_validation._color_metrics(new["color"])[1] - plan_validation._color_metrics(old["color"])[1]) < .015


def test_textbook_figure_filter_drops_short_stopwords_like_it():
    filler = "It is its own diagram and are by us to be of the region"
    assert not terms(filler).intersection({"it", "its", "is", "are", "be", "to", "of", "by", "and", "the"})
    figures = [{"figure_id": "unseen", "caption": "Enzyme in a scaffold by its crystals with inhibitors",
                "alt_text": "It is a catalytic enzyme and its scaffold"}]
    facts = {"claims": [{"statement": "Catalytic enzyme binds an active substrate."}],
             "forbidden_outcomes": ["It is an inhibitor in a scaffold by its crystals."]}
    filtered = []
    assert rank_figures(figures, "Explain the catalytic enzyme and its substrate", facts, filtered=filtered) == []
    assert filtered[0]["core_hits"] == ["catalytic", "enzyme"]
    assert filtered[0]["background_hits"] == ["crystal", "inhibitor", "scaffold"]
