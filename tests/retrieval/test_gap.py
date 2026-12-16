from types import SimpleNamespace

import pytest

from biology_expert.retrieval.figure_gap import grounded_taxa, observation_photos, find_state_figures


def test_subject_binding_and_ambiguity():
    pages = [{"url": "page", "passages": [{"text": "The swallowtail (Papilio machaon) visits thistle (Cirsium vulgare)."}]}]
    assert grounded_taxa(pages, "swallowtail egg") == {"Papilio machaon": "page"}
    assert not grounded_taxa(pages, "white egg")
    assert len(grounded_taxa(pages, "swallowtail on thistle")) == 2


@pytest.mark.parametrize("defect", ["wrong_taxon", "conflict", "negative_vote", "multi_photo", "no_license", "valid"])
def test_observation_gate(defect):
    annotation = {"controlled_attribute_id": 1, "controlled_value_id": 7, "vote_score": 0}
    photo = {"id": 5, "url": "https://static.inaturalist.org/photos/5/square.jpg", "license_code": "cc-by"}
    row = {"id": 1, "taxon": {"name": "Papilio machaon"}, "quality_grade": "research",
           "photos": [photo], "annotations": [annotation]}
    if defect == "wrong_taxon":
        row["taxon"]["name"] = "Danaus plexippus"
    if defect == "conflict":
        row["annotations"].append(dict(annotation, controlled_value_id=2))
    if defect == "negative_vote":
        annotation["vote_score"] = -1
    if defect == "multi_photo":
        row["photos"].append(photo)
    if defect == "no_license":
        photo["license_code"] = None

    def get(url, **kwargs):
        values = [{"id": 7, "label": "Egg"}]
        rows = [{"id": 1, "label": "Life Stage", "values": values}] if "controlled_terms" in url else [row]
        return SimpleNamespace(json=lambda: {"results": rows})
    assert bool(observation_photos(SimpleNamespace(get=get), "Papilio machaon", {"egg"}, [])) == (defect == "valid")


def test_failed_provider_routes_to_general_search(tmp_path, monkeypatch):
    def unavailable(*args, **kwargs):
        raise OSError("timeout")
    monkeypatch.setattr("biology_expert.retrieval.figure_gap.observation_photos", unavailable)
    monkeypatch.setattr("biology_expert.retrieval.figure_gap.discover", lambda *args, **kwargs: ([], [{"provider": "NPS", "results": 0}]))
    sources = [{"url": "page", "passages": [{"text": "swallowtail (Papilio machaon)"}]}]
    rows, trace = find_state_figures(tmp_path, {}, ("1", "egg", "swallowtail egg"), sources, None, {"egg"})
    assert rows == [] and trace["errors"] == ["timeout"] and trace["directory_search"][0]["results"] == 0
