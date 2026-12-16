"""Recover review leads attached to the exact source paragraph cited by a shot."""
from pathlib import Path
from urllib.parse import urljoin, urlsplit

from bs4 import BeautifulSoup


def media_links(paragraph, page):
    links = {}
    for tag in paragraph.select("a[href], video[src], video source[src], iframe[src]"):
        url = urljoin(page, tag.get("href") or tag.get("src"))
        parsed = urlsplit(url)
        if parsed.scheme != "https" or not parsed.hostname:
            continue
        host = parsed.hostname.lower()
        video_page = ((host in {"www.youtube.com", "youtube.com", "www.youtube-nocookie.com"}
                       and (parsed.path == "/watch" or parsed.path.startswith("/embed/")))
                      or host == "youtu.be" or (host in {"vimeo.com", "player.vimeo.com"}
                                                and parsed.path.rstrip("/").split("/")[-1].isdigit()))
        if video_page or tag.name in {"video", "source"} or parsed.path.lower().endswith((".mp4", ".webm", ".mov")):
            links[url] = {"url": url, "anchor": tag.get_text(" ", strip=True), "status": "unverified_video"}
    return list(links.values())


def cited_media(need, sources):
    citation = need.get("source", {})
    support = citation.get("support", "").strip()
    if not support or not citation.get("location"):
        return []
    for source in sources:
        if (source["evidence_id"] != citation.get("evidence_id")
                or source["url"] != citation.get("source_url")):
            continue
        for passage in source.get("passages", []):
            if passage["location"] != citation["location"] or support not in passage["text"]:
                continue
            if "media_links" in passage:
                return passage["media_links"]
            if source.get("saved_text"):
                html = Path(source["saved_text"]).with_suffix(".html")
                if html.is_file():
                    page = BeautifulSoup(html.read_bytes(), "html.parser", from_encoding="utf-8")
                    for tag in page.find_all(["p", "figcaption"]):
                        if tag.get_text(" ", strip=True) == passage["text"]:
                            return media_links(tag, source["url"])
    return []
