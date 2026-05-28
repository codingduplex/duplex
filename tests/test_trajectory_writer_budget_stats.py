from __future__ import annotations

import json
import sys
import tempfile
import types
import unittest
from pathlib import Path

if "minisweagent" not in sys.modules:
    minisweagent_mod = types.ModuleType("minisweagent")
    minisweagent_mod.__path__ = []  # type: ignore[attr-defined]
    sys.modules["minisweagent"] = minisweagent_mod

    run_mod = types.ModuleType("minisweagent.run")
    run_mod.__path__ = []  # type: ignore[attr-defined]
    run_utils_mod = types.ModuleType("minisweagent.run.utils")
    run_utils_mod.__path__ = []  # type: ignore[attr-defined]
    save_mod = types.ModuleType("minisweagent.run.utils.save")
    save_mod.save_traj = lambda *args, **kwargs: None  # type: ignore[attr-defined]
    sys.modules["minisweagent.run"] = run_mod
    sys.modules["minisweagent.run.utils"] = run_utils_mod
    sys.modules["minisweagent.run.utils.save"] = save_mod

from subagents.global_budget import BudgetedModelProxy, configure_global_budget
from trajectory_writer import TrajectoryWriter


class _FakeModel:
    def __init__(self, *, cost_per_call: float):
        self.cost_per_call = float(cost_per_call)
        self.n_calls = 0
        self.cost = 0.0

    def query(self, _messages, **_kwargs):
        self.n_calls += 1
        self.cost += self.cost_per_call
        return {"content": "ok"}


class _DummyAgent:
    def __init__(self) -> None:
        self.model = types.SimpleNamespace(cost=0.0, n_calls=0)
        self.messages: list[dict] = []
        self.config = {}
        self.env = types.SimpleNamespace(config={})


class TrajectoryWriterBudgetStatsTests(unittest.TestCase):
    def test_flush_writes_realtime_budget_model_stats(self) -> None:
        configure_global_budget(step_limit=250, cost_limit=3.0)

        step_proxy = BudgetedModelProxy(
            _FakeModel(cost_per_call=0.20),
            component="root_phase:Stage1Repro",
            count_towards_step=True,
        )
        internal_proxy = BudgetedModelProxy(
            _FakeModel(cost_per_call=0.05),
            component="backoff",
            count_towards_step=False,
        )

        step_proxy.query([{"role": "user", "content": "turn-1"}])
        internal_proxy.query([{"role": "user", "content": "backoff-1"}])

        captured: list[dict] = []
        original_save = sys.modules["trajectory_writer"].save_traj  # type: ignore[attr-defined]

        def _fake_save_traj(_agent, path, **kwargs):
            payload = {
                "info": {
                    "model_stats": kwargs.get("extra_info", {}).get("model_stats", {}),
                }
            }
            Path(path).write_text(json.dumps(payload), encoding="utf-8")
            captured.append(payload["info"]["model_stats"])

        sys.modules["trajectory_writer"].save_traj = _fake_save_traj  # type: ignore[attr-defined]
        try:
            with tempfile.TemporaryDirectory(prefix="argue-traj-writer-") as tmp:
                target = Path(tmp) / "case.traj.json"
                writer = TrajectoryWriter(target)
                agent = _DummyAgent()

                writer.flush(agent)
                first_stats = captured[-1]
                self.assertEqual(first_stats["api_calls"], 1)
                self.assertAlmostEqual(first_stats["instance_cost"], 0.25, places=6)

                internal_proxy.query([{"role": "user", "content": "backoff-2"}])
                writer.flush(agent)
                second_stats = captured[-1]
                self.assertEqual(second_stats["api_calls"], 1)
                self.assertAlmostEqual(second_stats["instance_cost"], 0.30, places=6)
                self.assertGreaterEqual(second_stats["llm_api_calls"], 3)
        finally:
            sys.modules["trajectory_writer"].save_traj = original_save  # type: ignore[attr-defined]


if __name__ == "__main__":
    unittest.main()
