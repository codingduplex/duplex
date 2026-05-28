from __future__ import annotations

import unittest

from subagents.global_budget import (
    BudgetedModelProxy,
    GlobalBudgetExceeded,
    configure_global_budget,
    snapshot_global_budget,
)


class _FakeModel:
    def __init__(self, *, cost_per_call: float = 0.0):
        self.cost_per_call = float(cost_per_call)
        self.n_calls = 0
        self.cost = 0.0

    def query(self, _messages, **_kwargs):
        self.n_calls += 1
        self.cost += self.cost_per_call
        return {"content": "ok"}


class GlobalBudgetTests(unittest.TestCase):
    def test_step_limit_shared_across_multiple_proxies(self) -> None:
        configure_global_budget(step_limit=2, cost_limit=0.0)
        proxy_root = BudgetedModelProxy(_FakeModel(), component="root")
        proxy_modify = BudgetedModelProxy(_FakeModel(), component="modify")

        proxy_root.query([{"role": "user", "content": "a"}])
        proxy_modify.query([{"role": "user", "content": "b"}])

        snap = snapshot_global_budget()
        self.assertEqual(snap.used_calls, 2)
        self.assertEqual(snap.step_limit, 2)

        with self.assertRaises(GlobalBudgetExceeded):
            proxy_root.query([{"role": "user", "content": "c"}])

    def test_non_step_components_do_not_consume_step_budget(self) -> None:
        configure_global_budget(step_limit=1, cost_limit=0.0)
        proxy_root = BudgetedModelProxy(_FakeModel(), component="root", count_towards_step=True)
        proxy_backoff = BudgetedModelProxy(
            _FakeModel(),
            component="backoff",
            count_towards_step=False,
        )

        proxy_root.query([{"role": "user", "content": "agent turn"}])
        snap_after_root = snapshot_global_budget()
        self.assertEqual(snap_after_root.used_steps, 1)

        proxy_backoff.query([{"role": "user", "content": "internal check"}])
        snap_after_backoff = snapshot_global_budget()
        self.assertEqual(snap_after_backoff.used_steps, 1)
        self.assertGreaterEqual(snap_after_backoff.used_llm_calls, 2)

        with self.assertRaises(GlobalBudgetExceeded):
            proxy_root.query([{"role": "user", "content": "next agent turn"}])

    def test_cost_limit_stops_on_next_call_after_exceed(self) -> None:
        configure_global_budget(step_limit=0, cost_limit=0.3)
        proxy = BudgetedModelProxy(_FakeModel(cost_per_call=0.2), component="backoff")

        proxy.query([{"role": "user", "content": "a"}])  # used_cost -> 0.2
        proxy.query([{"role": "user", "content": "b"}])  # used_cost -> 0.4 (allowed; stop on next)

        snap = snapshot_global_budget()
        self.assertGreaterEqual(snap.used_cost, 0.4)
        self.assertEqual(snap.cost_limit, 0.3)

        with self.assertRaises(GlobalBudgetExceeded):
            proxy.query([{"role": "user", "content": "c"}])


if __name__ == "__main__":
    unittest.main()
