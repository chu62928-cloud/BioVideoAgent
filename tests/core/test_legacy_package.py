from importlib.resources import files
import pytest


def test_nested_legacy_data():
    package = files("biovideoagent.legacy.code2video")
    assert (package / "json_files" / "long_video_ref_mapping.json").is_file()


def test_adapter_uses_packaged_grid(tmp_path):
    pytest.importorskip("manim")
    from biovideoagent.legacy.code2video_adapter import Code2VideoAdapter
    from biovideoagent.legacy.code2video.agent import TeachingVideoAgent

    adapter = Code2VideoAdapter(tmp_path, 'A lesson', {}, None)
    assert isinstance(adapter.agent, TeachingVideoAgent)
    assert adapter.agent.GRID_IMG_PATH.is_file()
