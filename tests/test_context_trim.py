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

if "minisweagent.agents" not in sys.modules:
    sys.modules["minisweagent.agents"] = types.ModuleType("minisweagent.agents")

if "minisweagent.agents.default" not in sys.modules:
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
    sys.modules["minisweagent.agents.default"] = default_mod

if "minisweagent.models" not in sys.modules:
    models_mod = types.ModuleType("minisweagent.models")
    models_mod.get_model = lambda config=None: None  # type: ignore[attr-defined]
    sys.modules["minisweagent.models"] = models_mod

if "minisweagent.models.litellm_model" not in sys.modules:
    litellm_mod = types.ModuleType("minisweagent.models.litellm_model")

    class _LitellmModel:
        pass

    litellm_mod.LitellmModel = _LitellmModel  # type: ignore[attr-defined]
    sys.modules["minisweagent.models.litellm_model"] = litellm_mod

if "minisweagent.run" not in sys.modules:
    run_mod = types.ModuleType("minisweagent.run")
    run_mod.__path__ = []  # type: ignore[attr-defined]
    sys.modules["minisweagent.run"] = run_mod

if "minisweagent.run.utils" not in sys.modules:
    run_utils_mod = types.ModuleType("minisweagent.run.utils")
    run_utils_mod.__path__ = []  # type: ignore[attr-defined]
    sys.modules["minisweagent.run.utils"] = run_utils_mod

if "minisweagent.run.utils.save" not in sys.modules:
    save_mod = types.ModuleType("minisweagent.run.utils.save")
    save_mod.save_traj = lambda *args, **kwargs: None  # type: ignore[attr-defined]
    sys.modules["minisweagent.run.utils.save"] = save_mod


from agent import MyAgent, ParkedStageSession
from subagents.backoff_runtime import BackoffEvaluator
from subagents.context_trim import (
    ContextTrimState,
    EARLIER_CONTEXT_TRIMMED_MARKER,
    LATER_CONTENT_TRIMMED_MARKER,
    prepare_messages_for_query,
    update_trim_state_from_response,
)
from subagents.modify_runner import ModifyRunner


class _RecordingModel:
    def __init__(self, responses: list[object]) -> None:
        self.responses = list(responses)
        self.history: list[list[dict[str, str]]] = []

    def query(self, messages):
        self.history.append(
            [
                {"role": str(m.get("role", "")), "content": str(m.get("content", ""))}
                for m in messages
            ]
        )
        if not self.responses:
            raise RuntimeError("No more fake responses.")
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        if isinstance(item, dict):
            return item
        return {"content": str(item)}


class _Phase:
    def __init__(self, name: str, model) -> None:
        self._name = name
        self.model = model

    def name(self) -> str:
        return self._name


class _FakeEnv:
    def execute(self, command: str):
        return {"returncode": 0, "output": f"executed: {command}"}


class ContextTrimHelperTests(unittest.TestCase):
    def test_prepare_messages_without_usage_does_not_trim(self) -> None:
        messages = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "first input"},
            {"role": "assistant", "content": "later context"},
        ]
        trimmed = prepare_messages_for_query(messages, state=ContextTrimState(max_input_tokens=100))
        self.assertEqual(trimmed, messages)
        self.assertIsNot(trimmed, messages)

    def test_prepare_messages_trims_later_context_and_inserts_marker(self) -> None:
        messages = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "keep this initial input"},
            {"role": "assistant", "content": "A" * 220},
            {"role": "user", "content": "B" * 220},
        ]
        trimmed = prepare_messages_for_query(
            messages,
            state=ContextTrimState(
                max_input_tokens=100,
                last_prompt_tokens=100,
                last_prompt_chars=100,
            ),
        )
        self.assertEqual(trimmed[0]["content"], "sys")
        self.assertEqual(trimmed[1]["content"], "keep this initial input")
        self.assertTrue(any(EARLIER_CONTEXT_TRIMMED_MARKER in m["content"] for m in trimmed))
        self.assertEqual(messages[2]["content"], "A" * 220)
        self.assertEqual(messages[3]["content"], "B" * 220)

    def test_prepare_messages_trims_first_input_tail_when_it_alone_exceeds_budget(self) -> None:
        first_input = "HEADER:" + ("X" * 400)
        messages = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": first_input},
        ]
        trimmed = prepare_messages_for_query(
            messages,
            state=ContextTrimState(
                max_input_tokens=100,
                last_prompt_tokens=100,
                last_prompt_chars=100,
            ),
        )
        self.assertEqual(len(trimmed), 2)
        self.assertTrue(trimmed[1]["content"].startswith("HEADER:"))
        self.assertIn(LATER_CONTENT_TRIMMED_MARKER[:20], trimmed[1]["content"])
        self.assertEqual(messages[1]["content"], first_input)

    def test_update_trim_state_ignores_missing_prompt_tokens(self) -> None:
        state = ContextTrimState(max_input_tokens=100)
        update_trim_state_from_response(
            state,
            response={"content": "ok", "extra": {"response": {"usage": {}}}},
            sent_messages=[{"role": "user", "content": "hello"}],
        )
        self.assertIsNone(state.last_prompt_tokens)
        self.assertIsNone(state.last_prompt_chars)


class ContextTrimIntegrationTests(unittest.TestCase):
    def test_root_query_trims_only_sent_copy(self) -> None:
        model = _RecordingModel(
            [
                {
                    "content": "<reply_query>\nok\n</reply_query>",
                    "extra": {"response": {"usage": {"prompt_tokens": 120}}},
                }
            ]
        )
        agent = MyAgent.__new__(MyAgent)
        agent.phases = [SimpleNamespace(model=model)]
        agent.curr_phase_idx = 0
        agent.prompt_messages = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "keep first user input"},
            {"role": "assistant", "content": "A" * 180},
            {"role": "user", "content": "B" * 180},
        ]
        agent._root_trim_state = ContextTrimState(
            max_input_tokens=100,
            last_prompt_tokens=100,
            last_prompt_chars=100,
        )
        added: list[tuple[str, dict]] = []
        agent.add_message = lambda role, **kwargs: added.append((role, kwargs))  # type: ignore[assignment]

        response = MyAgent.query(agent)

        self.assertEqual(response["content"], "<reply_query>\nok\n</reply_query>")
        self.assertEqual(agent.prompt_messages[2]["content"], "A" * 180)
        sent = model.history[0]
        self.assertTrue(any(EARLIER_CONTEXT_TRIMMED_MARKER in m["content"] for m in sent))
        self.assertEqual(added[0][0], "assistant")

    def test_previous_stage_query_trims_only_sent_copy(self) -> None:
        stage1_model = _RecordingModel(["<reply_query>\nstage1 answer\n</reply_query>"])
        agent = MyAgent.__new__(MyAgent)
        agent.curr_phase_idx = 1
        agent.phases = [_Phase("Stage1Repro", stage1_model), _Phase("Stage2Fix", object())]
        agent.parked_stage_sessions = {
            0: ParkedStageSession(
                stage_index=0,
                stage_name="Stage1Repro",
                base_messages=[
                    {"role": "system", "content": "sys"},
                    {"role": "user", "content": "keep first user input"},
                    {"role": "assistant", "content": "A" * 160},
                    {"role": "user", "content": "B" * 160},
                ],
                model=stage1_model,
                trim_state=ContextTrimState(
                    max_input_tokens=100,
                    last_prompt_tokens=100,
                    last_prompt_chars=100,
                ),
            )
        }
        agent.format_judge = None

        out = MyAgent._query_previous_stage(
            agent,
            query_type="ask",
            query_text="Why did you do that?",
        )

        self.assertEqual(out["returncode"], 0)
        self.assertIn("stage1 answer", out["output"])
        self.assertEqual(agent.parked_stage_sessions[0].base_messages[2]["content"], "A" * 160)
        sent = stage1_model.history[0]
        self.assertTrue(any(EARLIER_CONTEXT_TRIMMED_MARKER in m["content"] for m in sent))

    def test_modify_runner_trims_only_sent_copy(self) -> None:
        ask_text = "Need clarification. " + ("Q" * 180)
        model = _RecordingModel(
            [
                {
                    "content": f"<ask_parent>\n{ask_text}\n</ask_parent>",
                    "extra": {"response": {"usage": {"prompt_tokens": 1000}}},
                },
                {
                    "content": "<report>\n# Task Report\n\n## Summary\nDone.\n</report>",
                    "extra": {"response": {"usage": {"prompt_tokens": 1000}}},
                },
            ]
        )
        runner = ModifyRunner(env=_FakeEnv(), model=model, max_input_tokens=100)
        runner.start_session(packaged_task="short task", depth=1)

        event1 = runner.continue_until_event()
        self.assertEqual(event1.event_type, "ask_parent")
        event2 = runner.continue_until_event(
            parent_message="Parent answer. " + ("R" * 160),
            parent_message_type="reply",
        )

        self.assertEqual(event2.event_type, "report")
        self.assertTrue(
            any(
                ask_text in m["content"]
                for m in runner.messages
                if m["role"] == "assistant"
            )
        )
        sent = model.history[1]
        self.assertNotEqual(sent, runner.messages)
        self.assertIn("short task", runner.messages[1]["content"])
        self.assertTrue(len(sent[1]["content"]) <= len(runner.messages[1]["content"]))

    def test_backoff_evaluator_trims_first_user_prompt_tail(self) -> None:
        model = _RecordingModel(
            [
                {
                    "content": "<backoff_judgement>\ndecision: keep\nreason: ok\n</backoff_judgement>",
                    "extra": {"response": {"usage": {"prompt_tokens": 100}}},
                },
                {
                    "content": "<backoff_judgement>\ndecision: keep\nreason: ok\n</backoff_judgement>",
                    "extra": {"response": {"usage": {"prompt_tokens": 100}}},
                },
            ]
        )
        evaluator = BackoffEvaluator(
            model=model,
            system_template="You are a strict backoff evaluator.",
            user_template="{{ interaction_log }}",
            max_retries=1,
            max_input_tokens=100,
        )

        small_log = [{"role": "assistant", "content": "x", "step": 1}]
        large_log = [{"role": "assistant", "content": "X" * 1200, "step": 1}]
        evaluator.evaluate(log_messages=small_log, candidate_steps=[0, 1])
        evaluator.evaluate(log_messages=large_log, candidate_steps=[0, 1])

        self.assertEqual(large_log[0]["content"], "X" * 1200)
        sent = model.history[1]
        self.assertEqual(len(sent), 2)
        self.assertTrue(
            sent[1]["content"].startswith(LATER_CONTENT_TRIMMED_MARKER[:20])
            or LATER_CONTENT_TRIMMED_MARKER in sent[1]["content"]
        )


if __name__ == "__main__":
    unittest.main()
