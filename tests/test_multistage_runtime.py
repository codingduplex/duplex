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

    class _Environment:  # pragma: no cover - test stub
        pass

    minisweagent_mod.Environment = _Environment  # type: ignore[attr-defined]
    sys.modules["minisweagent"] = minisweagent_mod

    agents_mod = types.ModuleType("minisweagent.agents")
    default_mod = types.ModuleType("minisweagent.agents.default")

    class _DefaultAgent:  # pragma: no cover - test stub
        pass

    class _LimitsExceeded(Exception):
        pass

    class _FormatError(Exception):
        pass

    class _ExecutionTimeoutError(Exception):
        pass

    class _NonTerminatingException(Exception):
        pass

    class _TerminatingException(Exception):
        pass

    class _Submitted(Exception):
        pass

    default_mod.DefaultAgent = _DefaultAgent  # type: ignore[attr-defined]
    default_mod.LimitsExceeded = _LimitsExceeded  # type: ignore[attr-defined]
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

    class _LitellmModel:  # pragma: no cover - test stub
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

from agent import FormatError, MyAgent, NonTerminatingException, RootControlState, StageSubmitted


class _DummyPhase:
    def __init__(self, name: str):
        self._name = name
        self.config = SimpleNamespace(format_error_template="YAML_FORMAT_HINT_LINE")

    def name(self) -> str:
        return self._name


def _build_agent_stub(*, stage_names: list[str], curr_phase_idx: int) -> MyAgent:
    agent = MyAgent.__new__(MyAgent)
    agent.phases = [_DummyPhase(n) for n in stage_names]
    agent.curr_phase_idx = curr_phase_idx
    agent.control_state = RootControlState.IDLE
    agent.modify_session = None
    agent.format_judge = None
    agent.mode = "standard"
    agent.allow_empty_submission = True
    agent.steps = 1
    agent.steps_curr_phase = 1
    return agent


class MultiStageRuntimeTests(unittest.TestCase):
    def test_submit_stage_raises_stage_submitted_in_non_final_stage(self) -> None:
        agent = _build_agent_stub(stage_names=["Analyze", "Fix"], curr_phase_idx=0)

        with self.assertRaises(StageSubmitted) as ctx:
            agent.execute_action({"action_type": "submit_stage", "payload": "handoff text"})

        self.assertEqual(ctx.exception.payload, "handoff text")

    def test_submit_rejected_in_non_final_stage(self) -> None:
        agent = _build_agent_stub(stage_names=["Analyze", "Fix"], curr_phase_idx=0)

        out = agent.execute_action({"action_type": "submit", "submit": "done"})
        self.assertEqual(out["returncode"], 1)
        self.assertIn("<submit_stage>", out["output"])

    def test_submit_stage_rejected_in_final_stage(self) -> None:
        agent = _build_agent_stub(stage_names=["Analyze", "Fix"], curr_phase_idx=1)

        out = agent.execute_action({"action_type": "submit_stage", "payload": "handoff text"})
        self.assertEqual(out["returncode"], 1)
        self.assertIn("<submit>", out["output"])

    def test_parse_action_accepts_submit_stage_for_non_root_phase_name(self) -> None:
        agent = _build_agent_stub(stage_names=["Analyze", "Finalize"], curr_phase_idx=0)
        response = {
            "content": "THOUGHT: wrap up\n<submit_stage>\nsummary from stage 1\n</submit_stage>",
        }

        action = agent.parse_action(response)
        self.assertEqual(action["action_type"], "submit_stage")
        self.assertEqual(action["payload"], "summary from stage 1")

    def test_parse_action_accepts_tag_only_response_without_thought(self) -> None:
        agent = _build_agent_stub(stage_names=["Analyze", "Finalize"], curr_phase_idx=0)
        response = {
            "content": "<submit_stage>\nsummary from stage 1\n</submit_stage>",
        }

        action = agent.parse_action(response)
        self.assertEqual(action["action_type"], "submit_stage")
        self.assertEqual(action["payload"], "summary from stage 1")

    def test_parse_action_falls_back_to_nested_reasoning_content_when_content_empty(self) -> None:
        agent = _build_agent_stub(stage_names=["Analyze", "Finalize"], curr_phase_idx=0)
        response = {
            "content": "",
            "extra": {
                "response": {
                    "choices": [
                        {
                            "message": {
                                "content": "",
                                "reasoning_content": (
                                    "Let me format this correctly.\n"
                                    "</thinking>\n\n"
                                    "<exec_bash_cmd>\npwd\n</exec_bash_cmd>"
                                ),
                            }
                        }
                    ]
                }
            },
        }

        action = agent.parse_action(response)
        self.assertEqual(action["action_type"], "bash")
        self.assertEqual(action["action"], "pwd")

    def test_parse_action_prefers_content_over_reasoning_content_when_content_nonempty(self) -> None:
        agent = _build_agent_stub(stage_names=["Analyze", "Finalize"], curr_phase_idx=0)
        response = {
            "content": "<submit_stage>\nfrom content\n</submit_stage>",
            "extra": {
                "response": {
                    "choices": [
                        {
                            "message": {
                                "content": "",
                                "reasoning_content": "<exec_bash_cmd>\nshould_not_win\n</exec_bash_cmd>",
                            }
                        }
                    ]
                }
            },
        }

        action = agent.parse_action(response)
        self.assertEqual(action["action_type"], "submit_stage")
        self.assertEqual(action["payload"], "from content")

    def test_parse_action_keeps_format_error_when_content_and_reasoning_content_empty(self) -> None:
        agent = _build_agent_stub(stage_names=["Analyze", "Finalize"], curr_phase_idx=0)
        response = {"content": "   "}

        with self.assertRaises(FormatError):
            agent.parse_action(response)

    def test_parse_action_accepts_inline_tag_body(self) -> None:
        agent = _build_agent_stub(stage_names=["Analyze", "Finalize"], curr_phase_idx=0)
        response = {
            "content": "THOUGHT: wrap up\n<submit_stage>summary from stage 1</submit_stage>",
        }

        action = agent.parse_action(response)
        self.assertEqual(action["action_type"], "submit_stage")
        self.assertEqual(action["payload"], "summary from stage 1")

    def test_parse_action_accepts_submit_stage_without_closing_tag(self) -> None:
        agent = _build_agent_stub(stage_names=["Analyze", "Finalize"], curr_phase_idx=0)
        response = {
            "content": "THOUGHT: wrap up\n<submit_stage>summary from stage 1",
        }

        action = agent.parse_action(response)
        self.assertEqual(action["action_type"], "submit_stage")
        self.assertEqual(action["payload"], "summary from stage 1")

    def test_parse_action_rejects_submit_in_non_final_stage(self) -> None:
        agent = _build_agent_stub(stage_names=["Analyze", "Fix"], curr_phase_idx=0)
        response = {"content": "THOUGHT: done\n<submit>\nfinal\n</submit>"}
        with self.assertRaises(FormatError):
            agent.parse_action(response)

    def test_parse_action_rejects_submit_stage_in_final_stage(self) -> None:
        agent = _build_agent_stub(stage_names=["Analyze", "Fix"], curr_phase_idx=1)
        response = {"content": "THOUGHT: done\n<submit_stage>\nhandoff\n</submit_stage>"}
        with self.assertRaises(FormatError):
            agent.parse_action(response)

    def test_parse_action_accepts_ask_previous_stage_in_non_first_stage(self) -> None:
        agent = _build_agent_stub(stage_names=["Stage1", "Stage2", "Stage3"], curr_phase_idx=1)
        response = {
            "content": "THOUGHT: ask stage1\n<ask_previous_stage>\nWhy did you choose this reproduction strategy?\n</ask_previous_stage>"
        }
        action = agent.parse_action(response)
        self.assertEqual(action["action_type"], "ask_previous_stage")
        self.assertIn("reproduction strategy", action["query"])

    def test_parse_action_accepts_argue_previous_stage_in_non_first_stage(self) -> None:
        agent = _build_agent_stub(stage_names=["Stage1", "Stage2", "Stage3"], curr_phase_idx=2)
        response = {
            "content": "THOUGHT: argue with stage2\n<argue_previous_stage>\nI think your fix target is wrong.\n</argue_previous_stage>"
        }
        action = agent.parse_action(response)
        self.assertEqual(action["action_type"], "argue_previous_stage")
        self.assertIn("fix target is wrong", action["query"])

    def test_parse_action_rejects_ask_previous_stage_in_first_stage(self) -> None:
        agent = _build_agent_stub(stage_names=["Stage1", "Stage2"], curr_phase_idx=0)
        response = {
            "content": "THOUGHT: ask\n<ask_previous_stage>\nNeed clarification\n</ask_previous_stage>"
        }
        with self.assertRaises(FormatError):
            agent.parse_action(response)

    def test_parse_action_prefers_outer_spawn_child_on_mismatched_close(self) -> None:
        agent = _build_agent_stub(stage_names=["Stage1", "Stage2"], curr_phase_idx=0)
        response = {
            "content": (
                "THOUGHT: delegate\n"
                "<spawn_child_agent>\n"
                "agent_type: modify\n"
                "task: |\n"
                "  Please edit this.\n"
                "  <exec_bash_cmd>echo hi\n"
                "</spawn_child_agent>"
            )
        }

        action = agent.parse_action(response)
        self.assertEqual(action["action_type"], "modify")
        self.assertEqual(action["agent_type"], "modify")
        self.assertIn("<exec_bash_cmd>echo hi", action["task"])

    def test_parse_action_prefers_outer_spawn_child_at_eof(self) -> None:
        agent = _build_agent_stub(stage_names=["Stage1", "Stage2"], curr_phase_idx=0)
        response = {
            "content": (
                "THOUGHT: delegate\n"
                "<spawn_child_agent>\n"
                "agent_type: modify\n"
                "task: |\n"
                "  Please edit this.\n"
                "  <exec_bash_cmd>echo hi\n"
            )
        }

        action = agent.parse_action(response)
        self.assertEqual(action["action_type"], "modify")
        self.assertEqual(action["agent_type"], "modify")
        self.assertIn("<exec_bash_cmd>echo hi", action["task"])

    def test_parse_action_rejects_multiple_sibling_actions(self) -> None:
        agent = _build_agent_stub(stage_names=["Analyze", "Finalize"], curr_phase_idx=0)
        response = {
            "content": "<exec_bash_cmd>echo hi</exec_bash_cmd><submit>final</submit>",
        }

        with self.assertRaises(FormatError):
            agent.parse_action(response)

    def test_parse_action_accepts_trailing_stray_closing_tag(self) -> None:
        agent = _build_agent_stub(stage_names=["Stage1", "Stage2"], curr_phase_idx=1)
        response = {
            "content": (
                "<spawn_child_agent>\n"
                "agent_type: modify\n"
                "task: |\n"
                "  Please edit this.\n"
                "</spawn_child_agent></argue_previous_stage>"
            )
        }

        action = agent.parse_action(response)
        self.assertEqual(action["action_type"], "modify")
        self.assertEqual(action["agent_type"], "modify")

    def test_parse_action_accepts_trailing_stray_closing_tags_with_whitespace(self) -> None:
        agent = _build_agent_stub(stage_names=["Stage1", "Stage2"], curr_phase_idx=1)
        response = {
            "content": (
                "<spawn_child_agent>\n"
                "agent_type: modify\n"
                "task: |\n"
                "  Please edit this.\n"
                "</spawn_child_agent>\n\n\n</argue_previous_stage>\n</ask_previous_stage>\n\n"
            )
        }

        action = agent.parse_action(response)
        self.assertEqual(action["action_type"], "modify")
        self.assertEqual(action["agent_type"], "modify")

    def test_parse_action_rejects_unknown_trailing_closing_tag(self) -> None:
        agent = _build_agent_stub(stage_names=["Stage1", "Stage2"], curr_phase_idx=1)
        response = {
            "content": (
                "<spawn_child_agent>\n"
                "agent_type: modify\n"
                "task: |\n"
                "  Please edit this.\n"
                "</spawn_child_agent></bad_close>"
            )
        }

        with self.assertRaises(FormatError):
            agent.parse_action(response)

    def test_has_finished_rejects_final_sentinel_in_non_final_stage(self) -> None:
        agent = _build_agent_stub(stage_names=["Analyze", "Fix"], curr_phase_idx=0)
        called = {"finalize": False}

        def _fake_finalize() -> None:
            called["finalize"] = True

        agent._finalize_and_submit = _fake_finalize  # type: ignore[method-assign]

        with self.assertRaises(NonTerminatingException):
            agent.has_finished({"output": "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\n"})
        self.assertFalse(called["finalize"])

    def test_has_finished_accepts_final_sentinel_in_final_stage(self) -> None:
        agent = _build_agent_stub(stage_names=["Analyze", "Fix"], curr_phase_idx=1)
        called = {"finalize": False}

        def _fake_finalize() -> None:
            called["finalize"] = True

        agent._finalize_and_submit = _fake_finalize  # type: ignore[method-assign]

        agent.has_finished({"output": "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\n"})
        self.assertTrue(called["finalize"])

    def test_format_hint_uses_stage_specific_submit_tag(self) -> None:
        non_final_agent = _build_agent_stub(stage_names=["Analyze", "Fix"], curr_phase_idx=0)
        non_final_hint = non_final_agent._format_hint_for_stage()
        self.assertIn("<submit_stage>", non_final_hint)
        self.assertNotIn("<submit>", non_final_hint)

        final_agent = _build_agent_stub(stage_names=["Analyze", "Fix"], curr_phase_idx=1)
        final_hint = final_agent._format_hint_for_stage()
        self.assertIn("<submit>", final_hint)
        self.assertNotIn("<submit_stage>", final_hint)

    def test_parse_action_format_error_appends_judge_advice(self) -> None:
        agent = _build_agent_stub(stage_names=["Analyze", "Fix"], curr_phase_idx=0)

        class _FakeJudge:
            def __init__(self) -> None:
                self.last_kwargs = {}

            def suggest(self, **kwargs):
                self.last_kwargs = kwargs
                return "JUDGE_ADVICE_LINE"

        judge = _FakeJudge()
        agent.format_judge = judge  # type: ignore[assignment]

        response = {"content": "not-a-tag-block"}
        with self.assertRaises(FormatError) as ctx:
            agent.parse_action(response)

        text = str(ctx.exception)
        self.assertIn("Reply with EXACTLY ONE of the following tag pairs", text)
        self.assertIn("YAML_FORMAT_HINT_LINE", text)
        self.assertIn(
            "The following is an LLM judge analysis of why your previous response was rejected for formatting:",
            text,
        )
        self.assertIn("JUDGE_ADVICE_LINE", text)
        self.assertEqual(judge.last_kwargs.get("agent_kind"), "root")
        self.assertIn("No action tag found", judge.last_kwargs.get("deterministic_reason", ""))

    def test_parse_action_format_error_falls_back_when_judge_fails(self) -> None:
        agent = _build_agent_stub(stage_names=["Analyze", "Fix"], curr_phase_idx=0)

        class _FailJudge:
            def suggest(self, **_kwargs):
                raise RuntimeError("judge unavailable")

        agent.format_judge = _FailJudge()  # type: ignore[assignment]

        response = {"content": "not-a-tag-block"}
        with self.assertRaises(FormatError) as ctx:
            agent.parse_action(response)

        text = str(ctx.exception)
        self.assertIn("Reply with EXACTLY ONE of the following tag pairs", text)
        self.assertIn("YAML_FORMAT_HINT_LINE", text)
        self.assertNotIn(
            "The following is an LLM judge analysis of why your previous response was rejected for formatting:",
            text,
        )
        self.assertNotIn("JUDGE_ADVICE_LINE", text)


if __name__ == "__main__":
    unittest.main()
