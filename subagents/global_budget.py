from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Any


class GlobalBudgetExceeded(Exception):
    """Raised when global query/cost budget is exhausted."""


@dataclass(frozen=True)
class GlobalBudgetSnapshot:
    used_steps: int
    used_cost: float
    step_limit: int
    cost_limit: float
    used_llm_calls: int

    @property
    def used_calls(self) -> int:
        # Backward-compatible alias kept for existing call sites/tests.
        return self.used_steps


_STATE_LOCK = threading.Lock()
_STEP_LIMIT = 0
_COST_LIMIT = 0.0
_FALLBACK_CALLS = 0
_FALLBACK_COST = 0.0
_AGENT_STEPS = 0


def _get_global_model_stats() -> Any | None:
    try:
        from minisweagent.models import GLOBAL_MODEL_STATS as stats  # type: ignore
    except Exception:
        return None
    return stats


def _reset_global_stats() -> None:
    global _FALLBACK_CALLS, _FALLBACK_COST, _AGENT_STEPS
    stats = _get_global_model_stats()
    if stats is None:
        with _STATE_LOCK:
            _FALLBACK_CALLS = 0
            _FALLBACK_COST = 0.0
            _AGENT_STEPS = 0
        return

    lock = getattr(stats, "_lock", None)
    if lock is None:
        lock = _STATE_LOCK
    with lock:
        if hasattr(stats, "_n_calls"):
            setattr(stats, "_n_calls", 0)
        if hasattr(stats, "_cost"):
            setattr(stats, "_cost", 0.0)
    with _STATE_LOCK:
        _FALLBACK_CALLS = 0
        _FALLBACK_COST = 0.0
        _AGENT_STEPS = 0


def _read_global_stats() -> tuple[int, float]:
    stats = _get_global_model_stats()
    if stats is None:
        with _STATE_LOCK:
            return _FALLBACK_CALLS, _FALLBACK_COST

    try:
        calls = int(getattr(stats, "n_calls"))
        cost = float(getattr(stats, "cost"))
        return calls, cost
    except Exception:
        with _STATE_LOCK:
            return _FALLBACK_CALLS, _FALLBACK_COST


def _add_fallback_usage(*, calls: int, cost: float) -> None:
    global _FALLBACK_CALLS, _FALLBACK_COST
    if calls <= 0 and cost <= 0.0:
        return
    with _STATE_LOCK:
        _FALLBACK_CALLS += max(0, int(calls))
        _FALLBACK_COST += max(0.0, float(cost))


def _read_agent_steps() -> int:
    with _STATE_LOCK:
        return int(_AGENT_STEPS)


def _add_agent_step(*, delta: int = 1) -> None:
    global _AGENT_STEPS
    if delta <= 0:
        return
    with _STATE_LOCK:
        _AGENT_STEPS += int(delta)


def configure_global_budget(*, step_limit: int, cost_limit: float) -> None:
    """
    Configure per-case global budget and reset counters.
    """
    global _STEP_LIMIT, _COST_LIMIT
    with _STATE_LOCK:
        _STEP_LIMIT = int(step_limit)
        _COST_LIMIT = float(cost_limit)
    _reset_global_stats()


def snapshot_global_budget() -> GlobalBudgetSnapshot:
    llm_calls, cost = _read_global_stats()
    steps = _read_agent_steps()
    with _STATE_LOCK:
        step_limit = _STEP_LIMIT
        cost_limit = _COST_LIMIT
    return GlobalBudgetSnapshot(
        used_steps=steps,
        used_cost=cost,
        step_limit=step_limit,
        cost_limit=cost_limit,
        used_llm_calls=llm_calls,
    )


def check_budget_before_query(*, component: str, count_towards_step: bool) -> None:
    snap = snapshot_global_budget()
    if count_towards_step and 0 < snap.step_limit <= snap.used_steps:
        raise GlobalBudgetExceeded(
            "Global budget exceeded before query.\n"
            f"component={component}\n"
            f"used_steps={snap.used_steps}, step_limit={snap.step_limit}\n"
            f"used_cost={snap.used_cost:.6f}, cost_limit={snap.cost_limit:.6f}"
        )
    if 0 < snap.cost_limit <= snap.used_cost:
        raise GlobalBudgetExceeded(
            "Global budget exceeded before query.\n"
            f"component={component}\n"
            f"used_steps={snap.used_steps}, step_limit={snap.step_limit}\n"
            f"used_cost={snap.used_cost:.6f}, cost_limit={snap.cost_limit:.6f}"
        )


class BudgetedModelProxy:
    """
    Thin model proxy that enforces global budget before every query.
    """

    def __init__(
        self,
        inner_model: Any,
        *,
        component: str,
        count_towards_step: bool = True,
    ):
        self._inner_model = inner_model
        self._component = str(component)
        self._count_towards_step = bool(count_towards_step)

    def query(self, messages: list[dict[str, Any]], **kwargs: Any) -> dict[str, Any]:
        check_budget_before_query(
            component=self._component,
            count_towards_step=self._count_towards_step,
        )

        calls_before, cost_before = _read_global_stats()
        inner_calls_before = getattr(self._inner_model, "n_calls", None)
        inner_cost_before = getattr(self._inner_model, "cost", None)

        response = self._inner_model.query(messages, **kwargs)
        if self._count_towards_step:
            _add_agent_step(delta=1)

        calls_after, cost_after = _read_global_stats()
        if calls_after == calls_before and cost_after == cost_before:
            # Fallback path for tests/stubs that do not wire minisweagent GLOBAL_MODEL_STATS.
            calls_delta = 1
            if isinstance(inner_calls_before, (int, float)):
                inner_calls_after = getattr(self._inner_model, "n_calls", inner_calls_before)
                if isinstance(inner_calls_after, (int, float)):
                    calls_delta = max(1, int(inner_calls_after - inner_calls_before))

            cost_delta = 0.0
            if isinstance(inner_cost_before, (int, float)):
                inner_cost_after = getattr(self._inner_model, "cost", inner_cost_before)
                if isinstance(inner_cost_after, (int, float)):
                    cost_delta = max(0.0, float(inner_cost_after - inner_cost_before))
            _add_fallback_usage(calls=calls_delta, cost=cost_delta)

        return response

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner_model, name)
