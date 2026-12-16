"""Extract primary article content from Europe PMC JATS responses."""
import re
from xml.etree import ElementTree

from bs4 import BeautifulSoup


def parse_full_text(content):
    def clean(value):
        return " ".join(value.split())

    try:
        article = ElementTree.fromstring(content)
    except ElementTree.ParseError:
        # HTML recovery handles malformed markup while retaining XML local names.
        html = re.sub(rb"(</?)[\w.-]+:", rb"\1", content)
        soup = BeautifulSoup(html, "html.parser")
        title = soup.find("article-title") or soup.find("title")
        body = soup.find("body")
        abstract = soup.find("abstract")
        title = title.get_text(" ", strip=True) if title else ""
        groups = [(name, [p.get_text(" ", strip=True) for p in node.find_all("p")] if node else [])
                  for name, node in [("body", body), ("abstract", abstract)]]
        parser = "html.parser"
    else:
        for element in article.iter():
            element.tag = element.tag.rsplit("}", 1)[-1]
        title = article.find(".//article-title")
        if title is None:
            title = article.find(".//title")
        title = clean("".join(title.itertext())) if title is not None else ""
        groups = []
        for name in ("body", "abstract"):
            node = article.find(f".//{name}")
            paragraphs = node.findall(".//p") if node is not None else []
            if name == "abstract" and node is not None and not paragraphs:
                paragraphs = [node]
            groups.append((name, [clean("".join(p.itertext())) for p in paragraphs]))
        parser = "elementtree"

    passages = [{"location": f"{name}_paragraph_{index}", "text": text,
                 "evidence_level": "FULL_TEXT" if name == "body" else "ABSTRACT"}
                for name, paragraphs in groups for index, text in enumerate(paragraphs)
                if len(text.split()) >= 12]
    return title, passages, parser
