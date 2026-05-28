from __future__ import annotations

import sys
import types
import unittest
from types import SimpleNamespace

if "docker" not in sys.modules:
    docker_stub = types.ModuleType("docker")
    docker_stub.from_env = lambda: None  # type: ignore[attr-defined]
    sys.modules["docker"] = docker_stub

if "minisweagent" not in sys.modules:
    minisweagent_mod = types.ModuleType("minisweagent")
    minisweagent_mod.__path__ = []  # type: ignore[attr-defined]

    class _Environment:
        pass

    minisweagent_mod.Environment = _Environment  # type: ignore[attr-defined]
    sys.modules["minisweagent"] = minisweagent_mod

    agents_mod = types.ModuleType("minisweagent.agents")
    default_mod = types.ModuleType("minisweagent.agents.default")

    class _DefaultAgent:
        pass

    class _FormatError(Exception):
        pass

    class _ExecutionTimeoutError(Exception):
        pass

    class _NonTerminatingException(Exception):
        pass

    class _TerminatingException(Exception):
        pass

    class _Submitted(_TerminatingException):
        pass

    default_mod.DefaultAgent = _DefaultAgent  # type: ignore[attr-defined]
    default_mod.FormatError = _FormatError  # type: ignore[attr-defined]
    default_mod.ExecutionTimeoutError = _ExecutionTimeoutError  # type: ignore[attr-defined]
    default_mod.NonTerminatingException = _NonTerminatingException  # type: ignore[attr-defined]
    default_mod.TerminatingException = _TerminatingException  # type: ignore[attr-defined]
    default_mod.Submitted = _Submitted  # type: ignore[attr-defined]
    sys.modules["minisweagent.agents"] = agents_mod
    sys.modules["minisweagent.agents.default"] = default_mod

    models_mod = types.ModuleType("minisweagent.models")
    models_mod.get_model = lambda config=None: None  # type: ignore[attr-defined]
    sys.modules["minisweagent.models"] = models_mod

    litellm_mod = types.ModuleType("minisweagent.models.litellm_model")

    class _LitellmModel:
        pass

    litellm_mod.LitellmModel = _LitellmModel  # type: ignore[attr-defined]
    sys.modules["minisweagent.models.litellm_model"] = litellm_mod

    run_mod = types.ModuleType("minisweagent.run")
    run_mod.__path__ = []  # type: ignore[attr-defined]
    run_utils_mod = types.ModuleType("minisweagent.run.utils")
    run_utils_mod.__path__ = []  # type: ignore[attr-defined]
    save_mod = types.ModuleType("minisweagent.run.utils.save")
    save_mod.save_traj = lambda *args, **kwargs: None  # type: ignore[attr-defined]
    sys.modules["minisweagent.run"] = run_mod
    sys.modules["minisweagent.run.utils"] = run_utils_mod
    sys.modules["minisweagent.run.utils.save"] = save_mod

from agent import MyAgent, ParkedStageSession, RootControlState


class _SeqModel:
    def __init__(self, outputs: list[str]) -> None:
        self.outputs = list(outputs)
        self.calls = 0
        self.history: list[list[dict]] = []

    def query(self, messages):
        self.calls += 1
        self.history.append([dict(m) for m in messages])
        idx = min(self.calls - 1, len(self.outputs) - 1)
        return {"content": self.outputs[idx]}


class _DummyPhase:
    def __init__(self, name: str, model) -> None:
        self._name = name
        self.model = model
        self.config = SimpleNamespace(format_error_template="YAML_HINT")

    def name(self) -> str:
        return self._name


def _build_agent_stub(
    *, curr_phase_idx: int, mode: str = "standard"
) -> tuple[MyAgent, _SeqModel, _SeqModel, _SeqModel]:
    stage1_model = _SeqModel(["<reply_query>\nstage1-default\n</reply_query>"])
    stage2_model = _SeqModel(["<reply_query>\nstage2-default\n</reply_query>"])
    stage3_model = _SeqModel(["<reply_query>\nstage3-default\n</reply_query>"])

    agent = MyAgent.__new__(MyAgent)
    agent.mode = mode
    agent.phases = [
        _DummyPhase("Stage1Repro", stage1_model),
        _DummyPhase("Stage2Fix", stage2_model),
        _DummyPhase("Stage3Cleanup", stage3_model),
    ]
    agent.curr_phase_idx = curr_phase_idx
    agent.control_state = RootControlState.IDLE
    agent.modify_session = None
    agent.format_judge = None
    agent.steps = 1
    agent.steps_curr_phase = 1
    agent.parked_stage_sessions = {}
    return agent, stage1_model, stage2_model, stage3_model


class InterStageQueryRuntimeTests(unittest.TestCase):
    def test_stage2_ask_routes_to_stage1(self) -> None:
        agent, stage1_model, stage2_model, _ = _build_agent_stub(curr_phase_idx=1)
        stage1_model.outputs = ["<reply_query>\nBecause I validated edge cases first.\n</reply_query>"]
        agent.parked_stage_sessions = {
            0: ParkedStageSession(
                stage_index=0,
                stage_name="Stage1Repro",
                base_messages=[{"role": "system", "content": "s1"}],
                model=stage1_model,
            )
        }

        out = agent.execute_action(
            {"action_type": "ask_previous_stage", "query": "Why did you pick that reproduction path?"}
        )
        self.assertEqual(out["returncode"], 0)
        self.assertIn("<target_stage>Stage1Repro</target_stage>", out["output"])
        self.assertIn("Because I validated edge cases first.", out["output"])
        self.assertEqual(stage1_model.calls, 1)
        self.assertEqual(stage2_model.calls, 0)

    def test_stage_query_accepts_inline_reply_query_block(self) -> None:
        agent, stage1_model, stage2_model, _ = _build_agent_stub(curr_phase_idx=1)
        stage1_model.outputs = ["<reply_query>Because I validated edge cases first.</reply_query>"]
        agent.parked_stage_sessions = {
            0: ParkedStageSession(
                stage_index=0,
                stage_name="Stage1Repro",
                base_messages=[{"role": "system", "content": "s1"}],
                model=stage1_model,
            )
        }

        out = agent.execute_action(
            {"action_type": "ask_previous_stage", "query": "Why did you pick that reproduction path?"}
        )
        self.assertEqual(out["returncode"], 0)
        self.assertIn("Because I validated edge cases first.", out["output"])
        self.assertEqual(stage1_model.calls, 1)
        self.assertEqual(stage2_model.calls, 0)

    def test_stage_query_accepts_reply_query_without_closing_tag(self) -> None:
        agent, stage1_model, stage2_model, _ = _build_agent_stub(curr_phase_idx=1)
        stage1_model.outputs = ["<reply_query>Because I validated edge cases first."]
        agent.parked_stage_sessions = {
            0: ParkedStageSession(
                stage_index=0,
                stage_name="Stage1Repro",
                base_messages=[{"role": "system", "content": "s1"}],
                model=stage1_model,
            )
        }

        out = agent.execute_action(
            {"action_type": "ask_previous_stage", "query": "Why did you pick that reproduction path?"}
        )
        self.assertEqual(out["returncode"], 0)
        self.assertIn("Because I validated edge cases first.", out["output"])
        self.assertEqual(stage1_model.calls, 1)
        self.assertEqual(stage2_model.calls, 0)

    def test_stage_query_falls_back_to_reasoning_content_when_content_empty(self) -> None:
        agent, stage1_model, stage2_model, _ = _build_agent_stub(curr_phase_idx=1)
        def _reasoning_query(messages):
            stage1_model.calls += 1
            stage1_model.history.append([dict(m) for m in messages])
            return {
                "content": "",
                "extra": {
                    "response": {
                        "choices": [
                            {
                                "message": {
                                    "content": "",
                                    "reasoning_content": (
                                        "I should answer directly.\n"
                                        "</thinking>\n"
                                        "<reply_query>\nBecause I validated edge cases first.\n</reply_query>"
                                    ),
                                }
                            }
                        ]
                    }
                },
            }

        stage1_model.query = _reasoning_query  # type: ignore[method-assign]
        agent.parked_stage_sessions = {
            0: ParkedStageSession(
                stage_index=0,
                stage_name="Stage1Repro",
                base_messages=[{"role": "system", "content": "s1"}],
                model=stage1_model,
            )
        }

        out = agent.execute_action(
            {"action_type": "ask_previous_stage", "query": "Why did you pick that reproduction path?"}
        )
        self.assertEqual(out["returncode"], 0)
        self.assertIn("Because I validated edge cases first.", out["output"])
        self.assertEqual(stage1_model.calls, 1)
        self.assertEqual(stage2_model.calls, 0)

    def test_reply_query_treats_non_allowed_tag_as_plain_text(self) -> None:
        agent, stage1_model, _, _ = _build_agent_stub(curr_phase_idx=1)
        stage1_model.outputs = [
            "<reply_query>\nReason: keep investigating <exec_bash_cmd>ls</exec_bash_cmd>\n"
            "</reply_query>"
        ]
        agent.parked_stage_sessions = {
            0: ParkedStageSession(
                stage_index=0,
                stage_name="Stage1Repro",
                base_messages=[{"role": "system", "content": "s1"}],
                model=stage1_model,
            )
        }

        out = agent.execute_action(
            {"action_type": "ask_previous_stage", "query": "Explain your reasoning."}
        )
        self.assertEqual(out["returncode"], 0)
        self.assertIn("<exec_bash_cmd>ls</exec_bash_cmd>", out["output"])

    def test_stage3_ask_routes_only_to_stage2(self) -> None:
        agent, stage1_model, stage2_model, _ = _build_agent_stub(curr_phase_idx=2)
        stage2_model.outputs = ["<reply_query>\nStage2 rationale.\n</reply_query>"]
        agent.parked_stage_sessions = {
            0: ParkedStageSession(
                stage_index=0,
                stage_name="Stage1Repro",
                base_messages=[{"role": "system", "content": "s1"}],
                model=stage1_model,
            ),
            1: ParkedStageSession(
                stage_index=1,
                stage_name="Stage2Fix",
                base_messages=[{"role": "system", "content": "s2"}],
                model=stage2_model,
            ),
        }

        out = agent.execute_action(
            {"action_type": "ask_previous_stage", "query": "Explain your Stage2 decision."}
        )
        self.assertEqual(out["returncode"], 0)
        self.assertIn("<target_stage>Stage2Fix</target_stage>", out["output"])
        self.assertEqual(stage2_model.calls, 1)
        self.assertEqual(stage1_model.calls, 0)

    def test_query_retries_on_invalid_tag_then_succeeds(self) -> None:
        agent, stage1_model, _, _ = _build_agent_stub(curr_phase_idx=1)
        stage1_model.outputs = [
            "<exec_bash_cmd>\nls\n</exec_bash_cmd>",
            "<reply_query>\nvalid answer\n</reply_query>",
        ]
        agent.parked_stage_sessions = {
            0: ParkedStageSession(
                stage_index=0,
                stage_name="Stage1Repro",
                base_messages=[{"role": "system", "content": "s1"}],
                model=stage1_model,
            )
        }

        out = agent.execute_action(
            {"action_type": "ask_previous_stage", "query": "Please clarify."}
        )
        self.assertEqual(out["returncode"], 0)
        self.assertIn("valid answer", out["output"])
        self.assertEqual(stage1_model.calls, 2)

    def test_reply_query_rejects_trailing_text_after_close(self) -> None:
        agent, _, _, _ = _build_agent_stub(curr_phase_idx=1)
        with self.assertRaises(ValueError):
            agent._parse_reply_query_tag("<reply_query>answer</reply_query> trailing")

    def test_reply_query_accepts_trailing_stray_closing_tag(self) -> None:
        agent, _, _, _ = _build_agent_stub(curr_phase_idx=1)
        body = agent._parse_reply_query_tag(
            "<reply_query>answer</reply_query>\n\n</reply_query>\n\n"
        )
        self.assertEqual(body, "answer")

    def test_reply_query_rejects_unknown_trailing_closing_tag(self) -> None:
        agent, _, _, _ = _build_agent_stub(curr_phase_idx=1)
        with self.assertRaises(ValueError):
            agent._parse_reply_query_tag("<reply_query>answer</reply_query></bad_close>")

    def test_query_format_failure_uses_format_judge_with_reply_query_context(self) -> None:
        agent, stage1_model, _, _ = _build_agent_stub(curr_phase_idx=1)
        stage1_model.outputs = [
            "<exec_bash_cmd>\nls\n</exec_bash_cmd>",
            "<reply_query>\nvalid answer\n</reply_query>",
        ]
        agent.parked_stage_sessions = {
            0: ParkedStageSession(
                stage_index=0,
                stage_name="Stage1Repro",
                base_messages=[{"role": "system", "content": "s1"}],
                model=stage1_model,
            )
        }

        class _FakeJudge:
            def __init__(self) -> None:
                self.last_kwargs = {}

            def suggest(self, **kwargs):
                self.last_kwargs = kwargs
                return "QUERY_JUDGE_ADVICE"

        judge = _FakeJudge()
        agent.format_judge = judge  # type: ignore[assignment]

        out = agent.execute_action(
            {"action_type": "ask_previous_stage", "query": "Please clarify."}
        )
        self.assertEqual(out["returncode"], 0)
        self.assertEqual(stage1_model.calls, 2)
        self.assertEqual(judge.last_kwargs.get("agent_kind"), "root")
        self.assertIn(
            "previous-stage query mode parse error (reply_query only)",
            judge.last_kwargs.get("deterministic_reason", ""),
        )
        self.assertIn(
            "post-submit previous-stage query mode",
            judge.last_kwargs.get("base_hint", ""),
        )
        self.assertIn("<reply_query>", judge.last_kwargs.get("base_hint", ""))

        retry_messages = stage1_model.history[1]
        feedback = ""
        for msg in retry_messages:
            if msg.get("role") == "user" and "Your previous response was rejected due to format." in str(
                msg.get("content", "")
            ):
                feedback = str(msg["content"])
                break
        self.assertTrue(feedback)
        self.assertIn(
            "The following is an LLM judge analysis of why your previous response was rejected for formatting:",
            feedback,
        )
        self.assertIn("QUERY_JUDGE_ADVICE", feedback)

    def test_query_returns_recoverable_error_after_retry_exhaustion(self) -> None:
        agent, stage1_model, _, _ = _build_agent_stub(curr_phase_idx=1)
        stage1_model.outputs = ["<exec_bash_cmd>\nls\n</exec_bash_cmd>"]
        agent.parked_stage_sessions = {
            0: ParkedStageSession(
                stage_index=0,
                stage_name="Stage1Repro",
                base_messages=[{"role": "system", "content": "s1"}],
                model=stage1_model,
            )
        }

        out = agent.execute_action(
            {"action_type": "argue_previous_stage", "query": "I think your logic is wrong."}
        )
        self.assertEqual(out["returncode"], 1)
        self.assertIn("failed after 3 retries", out["output"])
        self.assertEqual(stage1_model.calls, 3)

    def test_query_rejected_when_no_previous_stage_session(self) -> None:
        agent, _, _, _ = _build_agent_stub(curr_phase_idx=1)
        agent.parked_stage_sessions = {}

        out = agent.execute_action(
            {"action_type": "ask_previous_stage", "query": "Need clarification"}
        )
        self.assertEqual(out["returncode"], 1)
        self.assertIn("unavailable", out["output"])

    def test_query_blocked_by_state_gate_when_not_idle(self) -> None:
        agent, stage1_model, _, _ = _build_agent_stub(curr_phase_idx=1)
        agent.control_state = RootControlState.WAITING_REVIEW
        agent.parked_stage_sessions = {
            0: ParkedStageSession(
                stage_index=0,
                stage_name="Stage1Repro",
                base_messages=[{"role": "system", "content": "s1"}],
                model=stage1_model,
            )
        }

        out = agent.execute_action(
            {"action_type": "ask_previous_stage", "query": "Need clarification"}
        )
        self.assertEqual(out["returncode"], 1)
        self.assertEqual(out["_observation_kind"], "state_gate")
        self.assertIn("blocked", out["output"].lower())

    def test_no_modify_stage2_ask_routes_to_stage1(self) -> None:
        agent, stage1_model, stage2_model, _ = _build_agent_stub(curr_phase_idx=1, mode="no_modify_agent")
        stage1_model.outputs = ["<reply_query>\nNo-modify Stage1 rationale.\n</reply_query>"]
        agent.parked_stage_sessions = {
            0: ParkedStageSession(
                stage_index=0,
                stage_name="Stage1Repro",
                base_messages=[{"role": "system", "content": "s1"}],
                model=stage1_model,
            )
        }

        out = agent.execute_action(
            {"action_type": "ask_previous_stage", "query": "Why this reproduction?"}
        )
        self.assertEqual(out["returncode"], 0)
        self.assertIn("<target_stage>Stage1Repro</target_stage>", out["output"])
        self.assertIn("No-modify Stage1 rationale.", out["output"])
        self.assertEqual(stage1_model.calls, 1)
        self.assertEqual(stage2_model.calls, 0)

    def test_no_modify_stage3_ask_routes_only_to_stage2(self) -> None:
        agent, stage1_model, stage2_model, _ = _build_agent_stub(curr_phase_idx=2, mode="no_modify_agent")
        stage2_model.outputs = ["<reply_query>\nNo-modify Stage2 rationale.\n</reply_query>"]
        agent.parked_stage_sessions = {
            0: ParkedStageSession(
                stage_index=0,
                stage_name="Stage1Repro",
                base_messages=[{"role": "system", "content": "s1"}],
                model=stage1_model,
            ),
            1: ParkedStageSession(
                stage_index=1,
                stage_name="Stage2Fix",
                base_messages=[{"role": "system", "content": "s2"}],
                model=stage2_model,
            ),
        }

        out = agent.execute_action(
            {"action_type": "ask_previous_stage", "query": "Explain stage2 choice."}
        )
        self.assertEqual(out["returncode"], 0)
        self.assertIn("<target_stage>Stage2Fix</target_stage>", out["output"])
        self.assertEqual(stage2_model.calls, 1)
        self.assertEqual(stage1_model.calls, 0)

    def test_no_modify_query_rejected_when_no_previous_stage_session(self) -> None:
        agent, _, _, _ = _build_agent_stub(curr_phase_idx=1, mode="no_modify_agent")
        agent.parked_stage_sessions = {}

        out = agent.execute_action(
            {"action_type": "ask_previous_stage", "query": "Need clarification"}
        )
        self.assertEqual(out["returncode"], 1)
        self.assertIn("unavailable", out["output"])


if __name__ == "__main__":
    unittest.main()
