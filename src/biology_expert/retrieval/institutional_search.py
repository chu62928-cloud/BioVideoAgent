"""Discover institutional teaching pages and open articles from the lesson queries."""
from hashlib import sha256
import os
import re
from pathlib import Path
from urllib.parse import urlencode, urlsplit
from xml.etree import ElementTree

from bs4 import BeautifulSoup

from ..science.contract_builder import ScientificEvidenceRetriever
from .passage_search import bm25
from .retrieval_quality import source_quality
from .textbook_discovery import STOP_WORDS


def directory_hits(get, provider, query):
    if provider == "NPS":
        url = "https://developer.nps.gov/api/v1/articles?" + urlencode(
            {"q": query, "limit": 12})
        rows = get(url, timeout=12, headers={"X-Api-Key": os.environ["NPS_API_KEY"]}).json()["data"]
        return [{"url": row["url"], "title": row["title"], "hint": row.get("listingDescription", "")}
                for row in rows if urlsplit(row["url"]).hostname == "www.nps.gov"]
    url = "https://wsearch.nlm.nih.gov/ws/query?" + urlencode(
        {"db": "healthTopics", "term": query, "rettype": "brief", "retmax": 8})
    docs = ElementTree.fromstring(get(url, timeout=12).content).findall(".//document")
    return [{"url": d.get("url"), "title": BeautifulSoup(d.findtext("content[@name='title']", ""),
             "html.parser").get_text(" ", strip=True), "hint": ""}
            for d in docs if urlsplit(d.get("url", "")).hostname == "medlineplus.gov"]


def discover(root, goal, queries, *, excluded=(), literature=True):
    """Use independent budgets for each round; preserve search terms, failures and content locations."""
    queries = list(dict.fromkeys(q.strip() for q in queries if isinstance(q, str) and q.strip()))[:3]
    if not queries:
        queries = [goal]
    key = sha256(repr((goal, queries, sorted(excluded), literature)).encode()).hexdigest()[:16]
    run = ScientificEvidenceRetriever(root / "discovery" / key, limit=20, visual_limit=0)
    sources, trace = [], []
    for provider in ("NPS", "MedlinePlus"):
        if provider == "NPS" and os.environ.get("NPS_API_KEY", "").strip() in {"", "DEMO_KEY"}:
            trace.append({"provider": provider, "status": "NO_CONFIGURED_KEY"})
            continue
        candidates = {}
        for query in queries[:2]:
            try:
                if provider == "MedlinePlus":
                    terms = [w for w in re.findall(r"[\w-]+", query) if w.lower() not in STOP_WORDS]
                    if len(terms) < 2:
                        terms.extend(w for w in re.findall(r"[\w-]+", goal) if w.lower() not in STOP_WORDS)
                    query = " ".join(list(dict.fromkeys(terms))[:3])
                    if len(query.split()) < 2:
                        continue
                hits = directory_hits(run.get, provider, query)
            except Exception as exc:
                trace.append({"provider": provider, "query": query, "error": type(exc).__name__ if provider == "NPS" else str(exc)[:300]})
                if getattr(getattr(exc, "response", None), "status_code", None) == 429:
                    break
                continue
            trace.append({"provider": provider, "query": query, "results": len(hits)})
            candidates.update({h["url"]: h for h in hits if h["url"] not in excluded})
        rows = list(candidates.values())
        text = " ".join([goal, *queries])
        # Navigation snippets select pages to open; only the fetched body becomes evidence.
        scores = bm25(text, [r["title"] + " " + r["hint"] for r in rows])
        vocabulary = set(re.findall(r"[a-z]{3,}", " ".join(queries).lower()))
        vocabulary -= set("the this and how why for from into cycle life phases stages process during what occurs".split())
        selected = [i for i in sorted(range(len(rows)), key=scores.__getitem__, reverse=True)
                    if scores[i] > 0 and vocabulary.intersection(re.findall("[a-z]{3,}", rows[i]["title"].lower()))][:2]
        for i in selected:
            try:
                source = run.fetch(rows[i]["url"], "institution")
                if not source_quality(source)["usable_passages"]:
                    raise ValueError("No readable body")
                source.update(evidence_level="FULL_TEXT", discovery_provider=provider)
                sources.append(source)
                if provider == "MedlinePlus":
                    html = Path(source["saved_text"]).with_suffix(".html").read_bytes()
                    anchors = BeautifulSoup(html, "html.parser").select("main li a[href], .section-body a[href]")
                    links = {a["href"]: a.get_text(" ", strip=True) for a in anchors
                             if urlsplit(a["href"]).scheme == "https"
                             and (urlsplit(a["href"]).hostname or "").endswith((".gov", ".edu"))
                             and urlsplit(a["href"]).hostname != "medlineplus.gov" and a["href"] not in excluded}
                    related = list(links)
                    weights = bm25(text, list(links.values()))
                    for j in sorted(range(len(links)), key=weights.__getitem__, reverse=True)[:2]:
                        if weights[j] <= 0:
                            continue
                        try:
                            linked = run.fetch(related[j], "institution")
                            if source_quality(linked)["usable_passages"]:
                                sources.append(dict(linked, evidence_level="FULL_TEXT",
                                                    discovery_provider="MedlinePlus outbound", via=source["url"]))
                        except Exception as exc:
                            trace.append({"provider": provider, "url": related[j], "error": str(exc)[:300]})
            except Exception as exc:
                trace.append({"provider": provider, "url": rows[i]["url"], "error": str(exc)[:300]})
    if literature:
        for query in queries[:1]:
            try:
                response = run.retrieve({"topic_id": "literature", "user_request": goal, "research_question": query},
                                        {"search_queries": [query], "candidate_urls": []}, excluded=excluded)
                sources.extend(dict(s, discovery_provider="Europe PMC") for s in response["evidence"][:3])
                trace.append({"provider": "Europe PMC", "query": query, "results": len(response["evidence"]),
                              "failures": response["failures"]})
            except Exception as exc:
                trace.append({"provider": "Europe PMC", "query": query, "error": str(exc)[:300]})
    return list({s["evidence_id"]: s for s in sources}.values()), trace
