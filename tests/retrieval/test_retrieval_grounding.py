import json
import re
from pathlib import Path
from types import SimpleNamespace

import pytest
import requests

from biology_expert.science.contract_builder import ScientificEvidenceRetriever
from biology_expert.retrieval.sources import freeze_facts
from biology_expert.retrieval.textbook_discovery import OpenStaxCatalog, rank_chapters


BASE = "https://openstax.org/books/test-book/pages/"
TOPICS = ["Enzyme Catalysis", "Cellular Respiration", "Synaptic Transmission", "Stomatal Regulation"]


def test_openstax_toc_discovery_and_ranking_across_unseen_topics(tmp_path, monkeypatch):
    monkeypatch.setenv("BIOVIDEO_TOC_CACHE", str(tmp_path / "toc.json"))
    html = '<script id="book">window.record = ' + json.dumps({"content": {"book": {"tree": {
        "title": "Test Book", "contents": [{"title": topic, "slug": f"section-{i}"}
                                           for i, topic in enumerate(TOPICS)]
    }}}}) + ';</script>'
    calls = []
    def get(url):
        calls.append(url)
        return SimpleNamespace(text=html)
    books = {"test-book": "Test Book"}
    catalog = OpenStaxCatalog(tmp_path, get, books=books)
    rows, errors = catalog.discover()
    assert not errors and len(rows) == 4
    for index, topic in enumerate(TOPICS):
        ranked = rank_chapters(rows, [f"Explain {topic} in a lesson"])
        assert ranked[0]["canonical_url"] == BASE + f"section-{index}"
    assert OpenStaxCatalog(tmp_path, get, books=books).discover()[0] == rows
    assert len(calls) == 1
    catalog.discover(refresh=True)
    assert len(calls) == 2


def test_europe_pmc_xml_stdlib_parsing_without_lxml(tmp_path, monkeypatch):
    xml = b"""<article xmlns="urn:jats"><front><article-meta><title-group>
    <article-title>Source <italic>title</italic></article-title></title-group>
    <abstract><p>This abstract introduces the subject and describes observations relevant to the intended scientific question.</p></abstract>
    </article-meta></front><body><sec><title>Mechanism</title>
    <p>These observations show a continuous process with a <italic>distinct</italic> transition between two experimentally measured states.</p>
    </sec></body><back><p>References should not count as body evidence.</p></back></article>"""
    search = {"resultList": {"result": [{"id": "1", "pmcid": "PMC1234"}]}}
    calls, pauses = [], []
    def get(url, **kwargs):
        calls.append(url)
        assert kwargs["timeout"] == ((5, 7) if url.endswith("/fullTextXML") else (10, 25))
        if len(calls) == 1:
            raise requests.ReadTimeout("temporary timeout")
        response = requests.Response()
        response.status_code = 503 if len(calls) == 3 else 200
        response._content = json.dumps(search).encode() if "/search?" in url else xml
        return response
    monkeypatch.setattr("biology_expert.science.contract_builder.requests.get", get)
    monkeypatch.setattr("biology_expert.science.contract_builder.socket.getaddrinfo", lambda *_: [
        (None, None, None, None, ("8.8.8.8", 443))])
    monkeypatch.setattr("biology_expert.science.contract_builder.time.sleep", pauses.append)
    result = ScientificEvidenceRetriever(tmp_path).retrieve(
        {"topic_id": "lesson"}, {"search_queries": ["generic mechanism"]})
    source, = result["evidence"]
    assert source["xml_parser"] == "elementtree"
    assert source["title"] == "Source title"
    assert any("distinct transition" in row["text"] for row in source["passages"])
    assert any(row["location"].startswith("abstract") for row in source["passages"])
    assert not result["failures"] and len(calls) == 4 and len(pauses) == 2


def test_research_replan_zero_source_fast_path_and_url_dedup(tmp_path):
    attempted, prompts = [], []
    candidates = [{"id": str(i), "chapter_title": f"Topic {i}", "book_title": "Test",
                   "canonical_url": BASE + str(i)} for i in range(6)]
    class Retriever:
        def textbook_candidates(self, queries, *, excluded=()):
            return candidates, []
        def fetch(self, url, topic):
            attempted.append(url)
            if url.endswith(("0", "1", "2")):
                raise requests.HTTPError("404")
            return {"url": url, "evidence_id": url, "content_sha256": url, "title": "Source",
                    "passages": [{"location": "p1", "text":
                        "This teaching material describes a biological process and relates all required steps to distinct observations."}]}
    def ask(stage, prompt, context):
        prompts.append(stage)
        if stage == "research_plan":
            return {"search_queries": ["biological process"], "candidate_urls": [BASE + "made-up"]}
        if stage == "textbook_select":
            if len(attempted) == 0:
                return {"candidate_ids": ["0", "1", "2"]}
            assert {item["id"] for item in context["candidates"]} == {"3", "4", "5"}
            return {"candidate_ids": ["1", "4", BASE + "made-up"]}
        if stage == "research_replan":
            assert "404" in context["research_gap"]["source_mismatch_reason"]
            return {"action": "rewrite_query", "source_route": "TEXTBOOK", "search_queries": ["biological observations"]}
        if stage == "source_relevance":
            return {"sources": [{"id": key, "accepted": True, "reason": "Relevant"} for key in context["sources"]]}
        if stage == "fact_sheet":
            return {"claims": [{"id": str(i), "passage_id": "1", "statement": f"Claim {i}"} for i in range(3)]}
        assert stage == "fact_review" and context["facts"]["claims"]
        return {"decision": "PASS", "passed_ids": ["0", "1", "2"]}
    assert freeze_facts(tmp_path, {"request": "Describe a biological process"}, ask, lambda *_: None, Retriever())["verified"]
    assert attempted == [BASE + i for i in ("0", "1", "2", "4", "3")]
    assert prompts.count("fact_review") == 1 and prompts.index("research_replan") < prompts.index("fact_review")


def test_no_topic_hardcoding_in_prompts_and_research():
    root = Path(__file__).resolve().parents[2] / "src/biology_expert"
    banned = re.compile(r"\b(?:osmosis|plasmolysis|turgor|erythrocyte|plant cells?|red blood cells?|wilting|watering|abdominal wall|capillary)\b"
                        r"|https?://[^\s\"']+/pages/\d", re.I)
    for path in [root / "retrieval/sources.py", root / "retrieval/textbook_discovery.py", root / "agents/planner.py", *root.glob("prompts/*.md")]:
        assert not banned.search(path.read_text()), path


def test_wikipedia_search_extract_uses_returned_page_ids(tmp_path, monkeypatch):
    from urllib.parse import parse_qs, urlsplit

    retriever = ScientificEvidenceRetriever(tmp_path)
    def get(url):
        query = parse_qs(urlsplit(url).query)
        if query.get("list") == ["search"]:
            assert query["srsearch"] == ["Muscle Contraction"]
            payload = {"query": {"search": [{"title": "Muscle contraction", "pageid": 781}]}}
        else:
            assert query["prop"] == ["extracts"] and query["pageids"] == ["781"]
            payload = {"query": {"pages": {"781": {"title": "Muscle contraction",
                "extract": "An article paragraph explains how the structures interact during the phases of this process."}}}}
        return SimpleNamespace(json=lambda: payload)
    monkeypatch.setattr(retriever, "get", get)
    rows, errors = retriever.encyclopedia_candidates(["Muscle Contraction"])
    assert not errors
    source = retriever.fetch_encyclopedia(rows[0])
    assert source["url"] == "https://en.wikipedia.org/?curid=781"
    assert source["evidence_level"] == "ENCYCLOPEDIA"
    assert source["passages"][0]["text"].startswith("An article paragraph")


def test_malformed_jats_retains_body_with_html_recovery():
    from biology_expert.retrieval.jats import parse_full_text

    data = b"<article><body><sec><p>This paragraph explains the biological mechanism in enough words to preserve its independent review value.</body>"
    _, passages, parser = parse_full_text(data)
    assert parser == "html.parser"
    assert passages[0]["location"] == "body_paragraph_0"
