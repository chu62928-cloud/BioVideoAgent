import pytest

from biology_expert.models.gateway import BudgetExhausted, CallLedger


def test_future_first_passes_keep_budget_after_failed_provider_call(tmp_path):
    ledger = CallLedger(tmp_path, 2)
    ledger.first_pass_reserve = {"deepseek": 1}
    ledger.protected_scenes = ["scene_02"]

    def failed(_):
        raise ValueError("invalid reply")

    with pytest.raises(ValueError, match="invalid reply"):
        ledger.call("deepseek", "initial", "scene_01", {}, failed)
    with pytest.raises(BudgetExhausted, match="scene_02"):
        ledger.call("deepseek", "repair", "scene_01", {}, failed)
    resumed = CallLedger(tmp_path, 2)
    assert resumed.remaining("deepseek") == 1
    assert resumed.call("deepseek", "initial", "scene_02", {}, lambda _: ("ok", {}, {})) == "ok"
