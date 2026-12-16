from copy import deepcopy

from compare_types import compare
from biology_expert.retrieval.scene_evidence import attach_evidence_questions
from biology_expert.retrieval.textbook_figures import scoped_references
from biology_expert.workflows.artifacts import save
from biology_expert.state import digest


def test_typed_ranking_fixed_pool():
    for row in compare():
        if row["gold"]:
            assert row["typed"][0] in row["gold"], row
        else:
            assert row["typed"] == [], row


def test_missing_event_reaches_search_even_with_selected_static(tmp_path, monkeypatch):
    state = {"state_id": "s", "condition_label": "transport", "visual_state": "water transport"}
    shot = {"scene_id": "one", "title": "water transport", "states": [state],
            "observable_contract": {"claim_ids": ["f"], "visible_action": "water moves",
                                    "forbidden_errors": ["reversed arrow"]}}
    facts = {"claims": [{"id": "f", "support": "Water moves from root to leaf.", "location": "p2"}]}
    needs = [{"role": "structure", "kind": "appearance", "claim_id": "f", "slots": {"subject": "root"}},
             {"role": "change", "kind": "direction", "claim_id": "f",
              "slots": {"subject": "water", "origin": "root", "destination": "leaf"}}]
    reply = {"scenes": [{"scene_id": "one", "states": [{"state_id": "s", "evidence_needs": needs}]}]}
    attach_evidence_questions({"scenes": [shot]}, facts, lambda *args: reply)
    assert shot["states"] == [state]
    assert all(item["source"]["location"] == "p2" for item in shot["evidence_checklist"]["items"])
    save(tmp_path / "evidence.json", [{"url": "https://example.org", "evidence_id": "source"}])
    save(tmp_path / "research_rounds.json", [{"filters": [{"evidence_id": "source", "accepted": True}]}])
    img = tmp_path / "root.jpg"
    img.write_bytes(b"fixture")
    report = {"downloaded_figures": [{"figure_id": "fig", "caption": "root", "alt_text": "",
                                     "path": img.name, "sha256": digest(img)}]}
    calls = []
    def search(*args, need):
        calls.append(need["kind"])
        return [], {"errors": []}
    monkeypatch.setattr("biology_expert.retrieval.textbook_figures.find_state_figures", search)
    for _ in range(2):
        refs = scoped_references(shot, report, tmp_path)
        assert list(refs) == [img]
        assert [a["status"] for a in refs.assignments] == ["selected", "missing"]
    assert calls == ["direction"]


def test_invalid_claim_in_questions_preserves_approved_states():
    shot = {"scene_id": "one", "title": "germination", "states": [{"state_id": "seed"}],
            "observable_contract": {"claim_ids": ["c"], "visible_action": "emerge", "forbidden_errors": []}}
    original = deepcopy(shot["states"])
    reply = {"scenes": [{"scene_id": "one", "states": [{"state_id": "seed", "evidence_needs": [
        {"role": "structure", "kind": "appearance", "claim_id": "unknown", "slots": {"subject": "seed"}}]}]}]}
    attach_evidence_questions({"scenes": [shot]}, {"claims": [{"id": "c"}]}, lambda *args: reply)
    assert shot["evidence_checklist"]["status"] == "unavailable" and shot["states"] == original


def test_pupa_alias_and_wrong_species_common_noun():
    from biology_expert.retrieval.figure_gap import grounded_taxa
    from biology_expert.retrieval.textbook_figures import rank_evidence_figures
    pages = [{"url": "page", "passages": [{"text": "monarch butterfly (Danaus plexippus) lays eggs."}]}]
    assert grounded_taxa(pages, "admiral butterfly egg") == {}
    assert grounded_taxa(pages, "monarch butterfly egg") == {"Danaus plexippus": "page"}
    phase = ("p", "蛹", "帝王蝶")
    question = {"kind": "appearance", "slots": {"subject": "monarch chrysalis"}}
    photo = {"figure_id": "f", "caption": "Danaus plexippus (Monarch), Pupa.", "alt_text": ""}
    assert rank_evidence_figures(phase, [phase], {}, [photo], set(), question) == [photo]
