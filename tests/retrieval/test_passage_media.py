from bs4 import BeautifulSoup

from biology_expert.retrieval.passage_media import cited_media, media_links


def test_preserves_media_from_cited_paragraph_only(tmp_path):
    html = '<p>Opening <a href="other.mp4">clip</a></p><p>The leaf folds <a href="leaf.webm">after touch</a>.</p>'
    filename = tmp_path / "study.html"
    filename.write_text(html)
    page = "https://example.org/article"
    passage = {"location": "paragraph_1", "text": "The leaf folds after touch ."}
    source = {"url": page, "evidence_id": "f", "passages": [passage], "saved_text": str(filename.with_suffix(".txt"))}
    citation = {"evidence_id": "f", "source_url": page, "support": "leaf folds", "location": "paragraph_1"}
    expected = [{"url": "https://example.org/leaf.webm", "anchor": "after touch", "status": "unverified_video"}]
    assert cited_media({"source": citation}, [source]) == expected
    passage["media_links"] = media_links(BeautifulSoup(html, "html.parser").find_all("p")[1], page)
    filename.unlink()
    assert cited_media({"source": citation}, [source]) == expected
    assert not cited_media({"source": citation | {"location": "paragraph_0"}}, [source])
    assert not cited_media({"source": citation | {"support": "leaf opens"}}, [source])
