from types import SimpleNamespace

from biology_expert.retrieval.institutional_search import directory_hits


def test_query_drives_directory_and_unrelated_hosts_are_filtered(monkeypatch):
    monkeypatch.setenv("NPS_API_KEY", "offline-fixture")
    calls = []
    def get(url, **kwargs):
        calls.append(url)
        return SimpleNamespace(json=lambda: {"data": [
            {"title": "The lunar eclipse", "url": "https://www.nps.gov/articles/a.htm"},
            {"title": "External link", "url": "https://example.org/other"}]})
    hits = directory_hits(get, "NPS", "lunar eclipse")
    assert "q=lunar+eclipse" in calls[0]
    assert [hit["title"] for hit in hits] == ["The lunar eclipse"]


def test_medline_result_is_only_a_discovery_pointer():
    xml = b'<result><document url="https://medlineplus.gov/x.html"><content name="title">Body Clock</content></document></result>'
    hits = directory_hits(lambda *a, **k: SimpleNamespace(content=xml), "MedlinePlus", "circadian clock")
    assert hits == [{"url": "https://medlineplus.gov/x.html", "title": "Body Clock", "hint": ""}]
