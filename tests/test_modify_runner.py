from __future__ import annotations

import unittest

from subagents.modify_runner import ModifyRunner
from subagents.format_judge import FormatJudge


class FakeModel:
    def __init__(self, responses: list[str]):
        self._responses = list(responses)

    def query(self, _messages):
        if not self._responses:
            raise RuntimeError("No more fake responses.")
        response = self._responses.pop(0)
        if isinstance(response, dict):
            return response
        return {"content": response}


class FakeEnv:
    def execute(self, command: str):
        return {"returncode": 0, "output": f"executed: {command}"}


class CountingEnv:
    def __init__(self):
        self.commands: list[str] = []

    def execute(self, command: str):
        self.commands.append(command)
        return {"returncode": 0, "output": f"executed: {command}"}


class FakeJudge:
    def __init__(self, advice: str = "JUDGE_ADVICE_LINE"):
        self.advice = advice
        self.calls = []

    def suggest(self, **kwargs):
        self.calls.append(kwargs)
        return self.advice


class FailingJudge:
    def suggest(self, **_kwargs):
        raise RuntimeError("judge failure")


class CountingJudgeModel:
    def __init__(self, content: str):
        self.content = content
        self.calls = 0

    def query(self, _messages):
        self.calls += 1
        return {"content": self.content}


class _QueryFailure(Exception):
    def __init__(self, content: str):
        super().__init__("provider failed")
        self.response_object = {"choices": [{"message": {"content": content}}]}


class _FailThenReportModel:
    def __init__(self, content: str):
        self._content = content
        self._calls = 0

    def query(self, _messages):
        self._calls += 1
        if self._calls == 1:
            raise _QueryFailure(self._content)
        return {"content": "THOUGHT: done\n<report>\n# Task Report\n\n## Summary\nRecovered.\n</report>"}


class ModifyRunnerEventTests(unittest.TestCase):
    def test_report_without_thought_is_accepted(self) -> None:
        model = FakeModel(
            [
                "<report>\n# Task Report\n\n## Summary\nDone.\n</report>",
            ]
        )
        runner = ModifyRunner(env=FakeEnv(), model=model)
        runner.start_session(packaged_task="tag-only report", depth=1)

        event = runner.continue_until_event()
        self.assertEqual(event.event_type, "report")
        self.assertIn("# Task Report", event.content)

    def test_reasoning_content_fallback_is_used_when_content_empty(self) -> None:
        model = FakeModel(
            [
                {
                    "content": "",
                    "extra": {
                        "response": {
                            "choices": [
                                {
                                    "message": {
                                        "content": "",
                                        "reasoning_content": (
                                            "Need clarification first.\n"
                                            "</thinking>\n\n"
                                            "<ask_parent>\nShould I edit only parser.py?\n</ask_parent>"
                                        ),
                                    }
                                }
                            ]
                        }
                    },
                }
            ]
        )
        runner = ModifyRunner(env=FakeEnv(), model=model)
        runner.start_session(packaged_task="fallback reasoning action", depth=1)

        event = runner.continue_until_event()
        self.assertEqual(event.event_type, "ask_parent")
        self.assertIn("parser.py", event.content)

    def test_inline_exec_tag_is_accepted(self) -> None:
        env = CountingEnv()
        model = FakeModel(
            [
                "THOUGHT: run edit\n<exec_bash_cmd>printf 'edited'</exec_bash_cmd>",
                "<report># Task Report\n\n## Summary\nDone.\n</report>",
            ]
        )
        runner = ModifyRunner(env=env, model=model)
        runner.start_session(packaged_task="inline exec tag", depth=1)

        event = runner.continue_until_event()
        self.assertEqual(event.event_type, "report")
        self.assertEqual(env.commands, ["printf 'edited'"])

    def test_exec_tag_without_closing_tag_is_accepted(self) -> None:
        env = CountingEnv()
        model = FakeModel(
            [
                "THOUGHT: run edit\n<exec_bash_cmd>printf 'edited'",
                "<report>\n# Task Report\n\n## Summary\nDone.\n</report>",
            ]
        )
        runner = ModifyRunner(env=env, model=model)
        runner.start_session(packaged_task="missing closing exec tag", depth=1)

        event = runner.continue_until_event()
        self.assertEqual(event.event_type, "report")
        self.assertEqual(env.commands, ["printf 'edited'"])

    def test_ask_parent_then_report_after_reply(self) -> None:
        model = FakeModel(
            [
                "THOUGHT: need scope\n<ask_parent>\nShould I edit only parser.py?\n</ask_parent>",
                "THOUGHT: run edit\n<exec_bash_cmd>\nprintf 'edited'\n</exec_bash_cmd>",
                "THOUGHT: done\n<report>\n# Task Report\n\n## Summary\nDone.\n</report>",
            ]
        )
        runner = ModifyRunner(env=FakeEnv(), model=model)
        runner.start_session(packaged_task="fix parser bug", depth=1)

        event1 = runner.continue_until_event()
        self.assertEqual(event1.event_type, "ask_parent")
        self.assertIn("parser.py", event1.content)

        event2 = runner.continue_until_event(
            parent_message="Only parser.py",
            parent_message_type="reply",
        )
        self.assertEqual(event2.event_type, "report")
        self.assertIn("# Task Report", event2.content)

    def test_argue_parent_event(self) -> None:
        model = FakeModel(
            [
                "THOUGHT: objection\n<argue_parent>\nThis plan changes public API; please narrow scope.\n</argue_parent>",
            ]
        )
        runner = ModifyRunner(env=FakeEnv(), model=model)
        runner.start_session(packaged_task="big refactor", depth=1)

        event = runner.continue_until_event()
        self.assertEqual(event.event_type, "argue_parent")
        self.assertIn("public API", event.content)

    def test_ask_parent_without_closing_tag_is_accepted(self) -> None:
        model = FakeModel(
            [
                "THOUGHT: need scope\n<ask_parent>Should I edit only parser.py?",
            ]
        )
        runner = ModifyRunner(env=FakeEnv(), model=model)
        runner.start_session(packaged_task="missing closing ask tag", depth=1)

        event = runner.continue_until_event()
        self.assertEqual(event.event_type, "ask_parent")
        self.assertIn("parser.py", event.content)

    def test_ask_parent_accepts_trailing_stray_closing_tag(self) -> None:
        model = FakeModel(
            [
                "THOUGHT: need scope\n<ask_parent>Should I edit only parser.py?</ask_parent>\n</argue_parent>\n",
            ]
        )
        runner = ModifyRunner(env=FakeEnv(), model=model)
        runner.start_session(packaged_task="trailing stray close", depth=1)

        event = runner.continue_until_event()
        self.assertEqual(event.event_type, "ask_parent")
        self.assertIn("parser.py", event.content)

    def test_report_with_nested_exec_tag_prefers_outer_report(self) -> None:
        env = CountingEnv()
        model = FakeModel(
            [
                "<report>\n# Task Report\n\n## Summary\n"
                "Nested tag should stay as text: <exec_bash_cmd>printf 'edited'</exec_bash_cmd>\n"
                "</report>",
            ]
        )
        runner = ModifyRunner(env=env, model=model)
        runner.start_session(packaged_task="outer report wins", depth=1)

        event = runner.continue_until_event()
        self.assertEqual(event.event_type, "report")
        self.assertIn("<exec_bash_cmd>printf 'edited'</exec_bash_cmd>", event.content)
        self.assertEqual(env.commands, [])

    def test_report_with_unclosed_nested_exec_tag_prefers_outer_report(self) -> None:
        env = CountingEnv()
        model = FakeModel(
            [
                "<report>\n# Task Report\n\n## Summary\n"
                "Nested tag should stay as text: <exec_bash_cmd>printf 'edited'\n",
            ]
        )
        runner = ModifyRunner(env=env, model=model)
        runner.start_session(packaged_task="outer report wins on eof", depth=1)

        event = runner.continue_until_event()
        self.assertEqual(event.event_type, "report")
        self.assertIn("<exec_bash_cmd>printf 'edited'", event.content)
        self.assertEqual(env.commands, [])

    def test_invalid_format_appends_judge_advice(self) -> None:
        model = FakeModel(
            [
                "this is not a valid action block",
                "THOUGHT: done\n<report>\n# Task Report\n\n## Summary\nDone.\n</report>",
            ]
        )
        judge = FakeJudge()
        runner = ModifyRunner(env=FakeEnv(), model=model, format_judge=judge)
        runner.start_session(packaged_task="test format feedback", depth=1)

        event = runner.continue_until_event()
        self.assertEqual(event.event_type, "report")

        feedback = ""
        for message in runner.messages:
            if message["role"] == "user" and "Reply with EXACTLY ONE of the following tag pairs" in message["content"]:
                feedback = message["content"]
                break
        self.assertTrue(feedback)
        self.assertIn(
            "The following is an LLM judge analysis of why your previous response was rejected for formatting:",
            feedback,
        )
        self.assertIn("JUDGE_ADVICE_LINE", feedback)
        self.assertEqual(len(judge.calls), 1)
        self.assertEqual(judge.calls[0].get("agent_kind"), "modify")
        self.assertIn("No action tag found", judge.calls[0].get("deterministic_reason", ""))

    def test_invalid_format_fallback_when_judge_fails(self) -> None:
        model = FakeModel(
            [
                "still invalid",
                "THOUGHT: done\n<report>\n# Task Report\n\n## Summary\nDone.\n</report>",
            ]
        )
        runner = ModifyRunner(env=FakeEnv(), model=model, format_judge=FailingJudge())
        runner.start_session(packaged_task="test fallback", depth=1)

        event = runner.continue_until_event()
        self.assertEqual(event.event_type, "report")

        feedback = ""
        for message in runner.messages:
            if message["role"] == "user" and "Reply with EXACTLY ONE of the following tag pairs" in message["content"]:
                feedback = message["content"]
                break
        self.assertTrue(feedback)
        self.assertNotIn(
            "The following is an LLM judge analysis of why your previous response was rejected for formatting:",
            feedback,
        )
        self.assertNotIn("JUDGE_ADVICE_LINE", feedback)
        self.assertIn("Allowed block types are", feedback)

    def test_legacy_bash_tag_is_rejected(self) -> None:
        legacy_open = "<" + "bash>"
        legacy_close = "</" + "bash>"
        model = FakeModel(
            [
                f"THOUGHT: run edit\n{legacy_open}\nprintf 'edited'\n{legacy_close}",
                "THOUGHT: done\n<report>\n# Task Report\n\n## Summary\nDone.\n</report>",
            ]
        )
        runner = ModifyRunner(env=FakeEnv(), model=model, format_judge=FailingJudge())
        runner.start_session(packaged_task="reject legacy bash tag", depth=1)

        event = runner.continue_until_event()
        self.assertEqual(event.event_type, "report")

        feedback = ""
        for message in runner.messages:
            if message["role"] == "user" and "Reply with EXACTLY ONE of the following tag pairs" in message["content"]:
                feedback = message["content"]
                break
        self.assertTrue(feedback)
        self.assertIn("<exec_bash_cmd>", feedback)
        self.assertNotIn(legacy_open, feedback)

    def test_format_judge_deduplicates_identical_inputs(self) -> None:
        model = CountingJudgeModel("- Use EXACTLY ONE of the following tag pairs.")
        judge = FormatJudge(
            model=model,
            max_bad_output_chars=3000,
            max_parser_context_chars=4000,
            max_advice_chars=800,
        )

        advice1 = judge.suggest(
            agent_kind="modify",
            bad_output="invalid",
            deterministic_reason="modify parse error: No action tag found",
            base_hint="base hint",
        )
        advice2 = judge.suggest(
            agent_kind="modify",
            bad_output="invalid",
            deterministic_reason="modify parse error: No action tag found",
            base_hint="base hint",
        )

        self.assertEqual(advice1, advice2)
        self.assertEqual(model.calls, 1)

    def test_format_judge_uses_reasoning_content_when_content_empty(self) -> None:
        model = CountingJudgeModel("")
        model.query = lambda _messages: {  # type: ignore[method-assign]
            "content": "",
            "extra": {
                "response": {
                    "choices": [
                        {
                            "message": {
                                "content": "",
                                "reasoning_content": "- Use EXACTLY ONE of the following tag pairs.",
                            }
                        }
                    ]
                }
            },
        }
        judge = FormatJudge(
            model=model,
            max_bad_output_chars=3000,
            max_parser_context_chars=4000,
            max_advice_chars=800,
        )

        advice = judge.suggest(
            agent_kind="modify",
            bad_output="invalid",
            deterministic_reason="modify parse error: No action tag found",
            base_hint="base hint",
        )

        self.assertIn("EXACTLY ONE", advice)

    def test_query_failure_extracts_partial_assistant_and_continues_with_backoff(self) -> None:
        long_content = "B" * 9000
        model = _FailThenReportModel(long_content)
        logs: list[dict] = []
        runner = ModifyRunner(
            env=FakeEnv(),
            model=model,
            assistant_excerpt_chars_on_query_error=128,
        )
        runner.start_session(
            packaged_task="query failure recovery",
            depth=1,
            log_sink=lambda **kwargs: logs.append(kwargs),
        )

        handler_calls: list[dict[str, str | int]] = []

        def _handle_te_backoff(*, current_step: int, exception_message: str) -> None:
            handler_calls.append({"current_step": current_step, "exception_message": exception_message})

        runner._handle_terminating_exception_backoff = _handle_te_backoff  # type: ignore[method-assign]

        event = runner.continue_until_event()
        self.assertEqual(event.event_type, "report")
        self.assertEqual(handler_calls[0]["current_step"], 2)

        partial_msgs = [m for m in runner.messages if m["role"] == "assistant" and "truncated for backoff" in m["content"]]
        self.assertTrue(partial_msgs)

        partial_backoff = [m for m in runner.backoff_messages if m["role"] == "assistant" and m["step"] == 2]
        self.assertTrue(partial_backoff)
        self.assertIn("truncated for backoff", partial_backoff[0]["content"])

        partial_logs = [x for x in logs if x.get("message_kind") == "assistant_partial_error"]
        self.assertTrue(partial_logs)
        self.assertIn("truncated for backoff", partial_logs[0]["content"])

    def test_child_blocks_dangerous_partial_edit_command(self) -> None:
        model = FakeModel(
            [
                "THOUGHT: quick in-place edit\n<exec_bash_cmd>\nsed -i 's/old/new/g' /testbed/foo.py\n</exec_bash_cmd>",
                "THOUGHT: done\n<report>\n# Task Report\n\n## Summary\nDone.\n</report>",
            ]
        )
        env = CountingEnv()
        runner = ModifyRunner(env=env, model=model)
        runner.start_session(packaged_task="edit file", depth=1)

        event = runner.continue_until_event()
        self.assertEqual(event.event_type, "report")
        self.assertEqual(len(env.commands), 0)

        blocked_obs = [
            m["content"]
            for m in runner.messages
            if m["role"] == "user" and "STRICTLY FORBIDDEN" in m["content"]
        ]
        self.assertTrue(blocked_obs)
        self.assertIn("sed -i / perl -i", blocked_obs[0])
        self.assertIn("Blocked command reason", blocked_obs[0])

    def test_child_allows_heredoc_edit_command(self) -> None:
        model = FakeModel(
            [
                "THOUGHT: write helper script\n<exec_bash_cmd>\ncat > /testbed/generated_edit_script.py << 'EOF'\nprint('ok')\nEOF\n</exec_bash_cmd>",
                "THOUGHT: done\n<report>\n# Task Report\n\n## Summary\nDone.\n</report>",
            ]
        )
        env = CountingEnv()
        runner = ModifyRunner(env=env, model=model)
        runner.start_session(packaged_task="create script with heredoc", depth=1)

        event = runner.continue_until_event()
        self.assertEqual(event.event_type, "report")
        self.assertEqual(len(env.commands), 1)
        self.assertIn("cat > /testbed/generated_edit_script.py << 'EOF'", env.commands[0])

    def test_child_assistant_log_preserves_raw_response_extra(self) -> None:
        model = FakeModel(
            [
                {
                    "content": "<report>\n# Task Report\n\n## Summary\nDone.\n</report>",
                    "extra": {
                        "response": {
                            "usage": {"cost": 0.123, "prompt_tokens": 10},
                            "provider": "OpenRouter",
                        }
                    },
                }
            ]
        )
        logs: list[dict] = []
        runner = ModifyRunner(env=FakeEnv(), model=model)
        runner.start_session(
            packaged_task="record raw response",
            depth=1,
            log_sink=lambda **kwargs: logs.append(kwargs),
        )

        event = runner.continue_until_event()
        self.assertEqual(event.event_type, "report")

        assistant_logs = [
            entry for entry in logs
            if entry.get("role") == "assistant" and entry.get("message_kind") == "message"
        ]
        self.assertTrue(assistant_logs)
        self.assertEqual(
            assistant_logs[-1]["extra"]["response"]["usage"]["cost"],
            0.123,
        )

        derived_report_logs = [
            entry for entry in logs
            if entry.get("role") == "assistant" and entry.get("message_kind") == "report"
        ]
        self.assertTrue(derived_report_logs)
        self.assertNotIn("extra", derived_report_logs[-1])


if __name__ == "__main__":
    unittest.main()
