"""Use a real ledger with local callbacks to exercise the tool protocol."""

from types import SimpleNamespace

import pytest
from jsonschema import ValidationError

from biovideoagent.harness.ledger import Ledger
from biovideoagent.harness.tool_executor import ToolExecutor
from biovideoagent.harness.tool_registry import TOOL_SCHEMAS
from biovideoagent.harness.tools import SceneTools


@pytest.fixture
def runner(tmp_path):
    ledger = Ledger(tmp_path)
    try:
        ledger.sync({"scene_id": "s1"})
        yield SimpleNamespace(
            ledger=ledger, state_key=lambda sid: ledger.scene(sid)["storyboard_scene_sha256"]
        )
    finally:
        ledger.db.close()


def test_every_declared_tool_has_a_handler():
    for name in TOOL_SCHEMAS:
        assert callable(getattr(SceneTools, name))


@pytest.mark.parametrize(
    "name, payload",
    [
        ("__init__", {}),
        ("inspect_scene_state", {"scene_id": "s2"}),
        ("manage_sprite", {"mode": "fetch"}),
        ("render_and_check_l0", {"scene_id": "s1", "extra": True}),
    ],
)
def test_invalid_request_never_reaches_handler_or_journal(runner, name, payload):
    executor = ToolExecutor(runner, SimpleNamespace(execute=lambda *_: pytest.fail("unexpected side effect")))
    assert executor.invoke("s1", name, payload)["ok"] is False
    assert runner.ledger.db.execute("SELECT COUNT(*) FROM tool_invocations").fetchone()[0] == 0


def test_invalid_output_leaves_uncertain_call_pending(runner):
    calls = []

    def incomplete(*args):
        calls.append(args)
        return {"ok": True}  # No asset hash despite the reported success.

    executor = ToolExecutor(runner, SimpleNamespace(execute=incomplete))
    args = {"entity_id": "icon", "mode": "fetch"}
    with pytest.raises(ValidationError):
        executor.invoke("s1", "manage_sprite", args)
    assert executor.invoke("s1", "manage_sprite", args)["error"] == "IN_FLIGHT_RECONCILIATION_REQUIRED"
    assert len(calls) == 1


def test_same_request_with_a_changed_contract_is_a_new_call(runner):
    calls = []

    def fetch(*args):
        calls.append(args)
        return {"ok": True, "sprite_sha256": str(len(calls))}

    executor = ToolExecutor(runner, SimpleNamespace(execute=fetch))
    args = {"entity_id": "icon", "mode": "fetch"}
    first = executor.invoke("s1", "manage_sprite", args)
    assert executor.invoke("s1", "manage_sprite", args) == first
    runner.ledger.sync({"scene_id": "s1", "duration": 8})
    assert executor.invoke("s1", "manage_sprite", args) != first
    assert len(calls) == 2


def test_argument_errors_are_reported_together_before_execution(runner):
    executor = ToolExecutor(runner, SimpleNamespace(execute=lambda *_: pytest.fail("unexpected tool call")))
    bad = {"scene_id": "s1", "mode": []}
    reply = executor.invoke("s1", "manage_sprite", bad)
    assert reply["format_repair"]["previous_output"]["arguments"] == bad
    paths = {e["path"] for e in reply["format_repair"]["errors"]}
    assert {"arguments.mode", "arguments.entity_id"} <= paths
    assert runner.ledger.db.execute("SELECT COUNT(*) FROM tool_invocations").fetchone()[0] == 0
