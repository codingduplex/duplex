from __future__ import annotations

import unittest

from subagents.backoff_loader import BackoffScopeConfig
from subagents.backoff_runtime import (
    BackoffCheckpoint,
    BackoffController,
    BackoffDecision,
)
from subagents.git_snapshot import GitSnapshot
from subagents.modify_runner import ModifyRunner


class _FakeModel:
    def query(self, _messages):
        return {"content": "<report>\nDone\n</report>"}


class _FakeEnv:
    def execute(self, command: str):
        return {"returncode": 0, "output": f"executed: {command}"}


class _RecordingController:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    def should_run_periodic(self, _current_step: int) -> bool:
        return True

    def latest_step(self) -> int:
        return 20

    def decide(self, **kwargs):
        self.calls.append(dict(kwargs))
        return BackoffDecision(
            decision="keep",
            rollback_to_step=None,
            reason="ok",
            raw_output="raw",
        )


class _RollbackController:
    def should_run_periodic(self, _current_step: int) -> bool:
        return True

    def latest_step(self) -> int:
        return 20

    def decide(self, **kwargs):
        _ = kwargs
        return BackoffDecision(
            decision="rollback",
            rollback_to_step=11,
            reason="loop detected",
            raw_output="raw",
            advice_should_not="do not repeat the same failing command sequence",
            advice_should_do="use the latest error output and try another approach",
        )


class _FixedEvaluator:
    def __init__(self, decision: BackoffDecision):
        self.decision = decision

    def evaluate(self, *, log_messages, candidate_steps):
        _ = log_messages
        _ = candidate_steps
        return self.decision


class _ExplodingEvaluator:
    def evaluate(self, *, log_messages, candidate_steps):
        _ = log_messages
        _ = candidate_steps
        raise AssertionError("evaluator should not be called when backoff check is disabled")


class ModifyBackoffTurnFloorTests(unittest.TestCase):
    def test_periodic_backoff_never_crosses_current_turn_floor(self) -> None:
        runner = ModifyRunner(env=_FakeEnv(), model=_FakeModel())
        recorder = _RecordingController()
        runner.backoff_controller = recorder  # type: ignore[assignment]
        runner.step_count = 14  # boundary step = 15
        runner.turn_floor_step = 11
        runner.backoff_messages = [{"role": "assistant", "content": "m", "step": 15}]

        rolled_back = runner._maybe_periodic_backoff()

        self.assertFalse(rolled_back)
        self.assertEqual(len(recorder.calls), 1)
        self.assertEqual(recorder.calls[0]["min_step"], 11)
        self.assertEqual(recorder.calls[0]["step_field"], "step")

    def test_periodic_backoff_disabled_skips_evaluator(self) -> None:
        runner = ModifyRunner(
            env=_FakeEnv(),
            model=_FakeModel(),
            enable_periodic_backoff_check=False,
        )
        runner.step_count = 14  # boundary step = 15
        runner.turn_floor_step = 11
        runner.backoff_messages = [{"role": "assistant", "content": "m", "step": 15}]

        controller = BackoffController(
            name="modify",
            evaluator=_ExplodingEvaluator(),
            check_interval_steps=5,
            window_steps=15,
            rollback_on_terminating_exception_min_steps=1,
        )
        for step in range(11, 16):
            controller.record_checkpoint(
                BackoffCheckpoint(
                    step=step,
                    snapshot=GitSnapshot(tree=f"{step:040x}"),
                    message_count=1,
                    metadata={"turn_floor_step": 11},
                )
            )
        runner.backoff_controller = controller

        rolled_back = runner._maybe_periodic_backoff()

        self.assertFalse(rolled_back)

    def test_terminating_exception_first_step_can_rollback_to_floor(self) -> None:
        runner = ModifyRunner(env=_FakeEnv(), model=_FakeModel())
        runner.turn_floor_step = 11
        runner.backoff_scope_config = BackoffScopeConfig(
            enabled=True,
            check_interval_steps=5,
            window_steps=15,
            rollback_on_terminating_exception_min_steps=1,
            rollback_failure_policy="terminate_immediately",
        )
        runner.backoff_messages = [{"role": "assistant", "content": "bad", "step": 12}]

        evaluator = _FixedEvaluator(
            BackoffDecision(
                decision="keep",
                rollback_to_step=None,
                reason="still ok",
                raw_output="raw",
            )
        )
        controller = BackoffController(
            name="modify",
            evaluator=evaluator,
            check_interval_steps=5,
            window_steps=15,
            rollback_on_terminating_exception_min_steps=1,
        )
        controller.record_checkpoint(
            BackoffCheckpoint(
                step=11,
                snapshot=GitSnapshot(tree=f"{11:040x}"),
                message_count=1,
                metadata={"turn_floor_step": 11},
            )
        )
        controller.record_checkpoint(
            BackoffCheckpoint(
                step=12,
                snapshot=GitSnapshot(tree=f"{12:040x}"),
                message_count=1,
                metadata={"turn_floor_step": 11},
            )
        )
        runner.backoff_controller = controller

        targets: list[int] = []
        runner._apply_rollback = lambda *, target_step: targets.append(target_step)  # type: ignore[method-assign]

        runner._handle_terminating_exception_backoff(
            current_step=12,
            exception_message="TerminatingException: boom",
        )

        self.assertEqual(targets, [11])
        self.assertTrue(runner.messages)
        self.assertEqual(runner.messages[-1]["role"], "user")
        self.assertIn("Do NOT:", runner.messages[-1]["content"])
        self.assertIn("Recommended:", runner.messages[-1]["content"])
        self.assertIn("Mandatory next-step constraint:", runner.messages[-1]["content"])
        self.assertTrue(runner.backoff_messages)
        self.assertEqual(runner.backoff_messages[-1]["role"], "user")
        self.assertIn("Do NOT:", runner.backoff_messages[-1]["content"])

    def test_terminating_exception_disabled_check_skips_evaluator(self) -> None:
        runner = ModifyRunner(
            env=_FakeEnv(),
            model=_FakeModel(),
            enable_terminating_exception_backoff_check=False,
        )
        runner.turn_floor_step = 11
        runner.backoff_scope_config = BackoffScopeConfig(
            enabled=True,
            check_interval_steps=5,
            window_steps=15,
            rollback_on_terminating_exception_min_steps=1,
            rollback_failure_policy="terminate_immediately",
        )
        runner.backoff_messages = [{"role": "assistant", "content": "bad", "step": 12}]

        controller = BackoffController(
            name="modify",
            evaluator=_ExplodingEvaluator(),
            check_interval_steps=5,
            window_steps=15,
            rollback_on_terminating_exception_min_steps=1,
        )
        for step in (11, 12):
            controller.record_checkpoint(
                BackoffCheckpoint(
                    step=step,
                    snapshot=GitSnapshot(tree=f"{step:040x}"),
                    message_count=1,
                    metadata={"turn_floor_step": 11},
                )
            )
        runner.backoff_controller = controller

        targets: list[int] = []
        runner._apply_rollback = lambda *, target_step: targets.append(target_step)  # type: ignore[method-assign]

        runner._handle_terminating_exception_backoff(
            current_step=12,
            exception_message="TerminatingException: boom",
        )

        self.assertEqual(targets, [11])
        self.assertTrue(runner.messages)
        self.assertEqual(runner.messages[-1]["role"], "user")
        self.assertIn("Do NOT:", runner.messages[-1]["content"])
        self.assertIn("Recommended:", runner.messages[-1]["content"])

    def test_periodic_rollback_appends_advice_to_messages_and_backoff_log(self) -> None:
        runner = ModifyRunner(env=_FakeEnv(), model=_FakeModel())
        runner.backoff_controller = _RollbackController()  # type: ignore[assignment]
        runner.step_count = 14
        runner.turn_floor_step = 11
        runner.messages = [{"role": "system", "content": "x"}]
        runner.backoff_messages = [{"role": "assistant", "content": "m", "step": 15}]
        logs: list[dict] = []
        runner._log_sink = lambda **kwargs: logs.append(kwargs)

        applied: list[int] = []
        runner._apply_rollback = lambda *, target_step: applied.append(target_step)  # type: ignore[method-assign]

        rolled_back = runner._maybe_periodic_backoff()

        self.assertTrue(rolled_back)
        self.assertEqual(applied, [11])
        self.assertEqual(runner.messages[-1]["role"], "user")
        self.assertIn("Do NOT:", runner.messages[-1]["content"])
        self.assertIn("Recommended:", runner.messages[-1]["content"])
        self.assertEqual(runner.backoff_messages[-1]["role"], "user")
        self.assertIn("Recommended:", runner.backoff_messages[-1]["content"])
        self.assertTrue(any(x.get("message_kind") == "backoff_llm_output" for x in logs))
        backoff_logs = [x for x in logs if x.get("message_kind") == "backoff_llm_output"]
        self.assertIn("<backoff_llm_output", backoff_logs[-1]["content"])


if __name__ == "__main__":
    unittest.main()
