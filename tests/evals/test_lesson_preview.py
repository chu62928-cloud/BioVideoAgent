"""The offline preview validates the same task set used by the live benchmark."""

import json

import pytest

from evals.agent import lessons


def test_preview_one_topic_without_production_or_writes(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(lessons.subprocess, "run", lambda *a, **kw: pytest.fail("producer started"))
    topic = json.loads(lessons.DEFAULT_SUITE.read_text())["topics"][0]
    out = tmp_path / "empty"
    assert lessons.main(["--list", "--out", str(out), "--topics", topic["id"]]) == 0
    assert capsys.readouterr().out.strip() == topic["id"] + "\t" + topic["request"]
    assert not out.exists()


def test_preview_rejects_unknown_ids():
    with pytest.raises(SystemExit) as caught:
        lessons.main(["--list", "--topics", "unknown-id"])
    assert caught.value.code == 2


def test_running_requires_an_explicit_output_directory():
    with pytest.raises(SystemExit) as caught:
        lessons.main([])
    assert caught.value.code == 2
