from biology_expert.review.scene_relations import validate_scene_relations


def shot(name, rows):
    return {"scene_id": name, "observable_contract": {"entity_states": rows}}


def test_comparison_preserves_two_samples_and_inherits_returning_pose():
    first = shot("a", {"sample_a_part": {"specimen_id": "a", "opening": "bent", "end": "bent"}})
    second = shot("b", {"sample_b_part": {"specimen_id": "b", "opening": "straight", "end": "straight"}})
    third = shot("c", {"sample_a_part": {"end": "bent"}})
    assert not validate_scene_relations([first, second, third], set())
    hidden = second["observable_contract"]["entity_states"]["sample_a_part"]
    assert hidden["specimen_id"] == "a" and not hidden["visible"]
    returned = third["observable_contract"]["entity_states"]["sample_a_part"]
    assert returned["specimen_id"] == "a" and returned["opening"] == "bent"


def test_time_jump_cannot_reassign_physical_entity():
    first = shot("a", {"part": {"specimen_id": "a", "opening": "bent", "end": "bent"}})
    second = shot("b", {"part": {"specimen_id": "b", "opening": "straight", "end": "straight"}})
    second["observable_contract"]["time_jump"] = True
    errors = validate_scene_relations([first, second], set())
    assert errors[0]["field"] == "observable_contract.entity_states.part.specimen_id"


def test_scoped_event_repair_preserves_initial_specimen_declaration():
    from biology_expert.review.scene_relations import apply_relation_repair

    state = {"specimen_id": "a", "opening": "straight", "end": "straight"}
    scene = shot("scene_01", {"stem": state})
    target = {"scene_id": "scene_01", "entity_id": "stem", "current_state": state,
              "findings": [{"field": "observable_contract.entity_states.stem.events"}]}
    reply = {"repairs": [{"scene_id": "scene_01", "entity_id": "stem",
                          "state": {"opening": "straight", "end": "straight", "events": []}}]}
    result = apply_relation_repair({"scenes": [scene]}, [target], reply)
    assert result["scenes"][0]["observable_contract"]["entity_states"]["stem"]["specimen_id"] == "a"


def test_explicit_entity_rows_normalize_without_silently_merging_duplicates():
    row = {"entity_id": "stem", "opening": "straight", "end": "straight"}
    scene = shot("a", [row])
    assert not validate_scene_relations([scene], set())
    assert scene["observable_contract"]["entity_states"]["stem"]["opening"] == "straight"
    assert validate_scene_relations([shot("a", [row, row])], set())
