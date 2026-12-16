"""Decode a video and inspect its primary stream."""

import json
import subprocess


def probe(path):
    subprocess.run(
        ["ffmpeg", "-v", "error", "-xerror", "-i", str(path), "-f", "null", "-"],
        check=True,
        capture_output=True,
        timeout=65,
    )
    value = subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)], timeout=20
    )
    data = json.loads(value)
    stream = next(s for s in data["streams"] if s["codec_type"] == "video")
    return dict(
        duration=float(data["format"]["duration"]),
        width=stream["width"],
        height=stream["height"],
        fps=stream["avg_frame_rate"],
    )
