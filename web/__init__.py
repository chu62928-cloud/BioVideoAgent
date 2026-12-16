"""Local demo and optional production web interface."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAGE = Path(__file__).with_name("static") / "index.html"
SAMPLE = ROOT / "docs" / "assets" / "osmosis.gif"
