"""Replay a tool request after reopening SQLite. The asset handler is a local stand-in."""

import json
from contextlib import closing
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from biology_expert.harness.ledger import Ledger
from biology_expert.harness.tool_executor import ToolExecutor
from biology_expert.state import digest


class DemoRunner:
    def __init__(self, ledger):
        self.ledger = ledger

    def state_key(self, scene_id):
        return self.ledger.scene(scene_id)["storyboard_scene_sha256"]


class LocalAssets:
    def __init__(self):
        self.calls = 0

    def execute(self, scene_id, name, args):
        assert name == "manage_sprite"
        self.calls += 1
        return {"ok": True, "sprite_sha256": digest([scene_id, args["entity_id"]])}


def main():
    assets = LocalAssets()
    replies = []
    with TemporaryDirectory() as root:
        for _ in range(2):
            ledger = Ledger(root)
            with closing(ledger.db):
                ledger.sync({"scene_id": "shot_1"})
                executor = ToolExecutor(DemoRunner(ledger), assets)
                replies.append(
                    executor.invoke("shot_1", "manage_sprite", {"entity_id": "leaf", "mode": "fetch"})
                )
    assert replies[0] == replies[1] and replies[0]["ok"] and assets.calls == 1
    print(json.dumps({"requests": len(replies), "handler_calls": assets.calls, "replayed": True}))


if __name__ == "__main__":
    main()
