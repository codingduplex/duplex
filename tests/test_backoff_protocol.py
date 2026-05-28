from __future__ import annotations

import unittest

from subagents.backoff_runtime import BackoffEvaluator


class _FakeModel:
    def __init__(self, outputs: list[object]):
        self.outputs = list(outputs)
        self.calls = 0
        self.queries: list[list[dict[str, str]]] = []

    def query(self, messages):
        self.calls += 1
        self.queries.append([{"role": str(m.get("role", "")), "content": str(m.get("content", ""))} for m in messages])
        if not self.outputs:
            raise RuntimeError("no output")
        item = self.outputs.pop(0)
        if isinstance(item, Exception):
            raise item
        return {"content": item}


class _DictResponseModel:
    def __init__(self, outputs: list[dict]):
        self.outputs = list(outputs)
        self.calls = 0
        self.queries: list[list[dict[str, str]]] = []

    def query(self, messages):
        self.calls += 1
        self.queries.append([{"role": str(m.get("role", "")), "content": str(m.get("content", ""))} for m in messages])
        if not self.outputs:
            raise RuntimeError("no output")
        return self.outputs.pop(0)


class _FakeJudge:
    def __init__(self, advice: str = "- Ensure strict tag-only output."):
        self.advice = advice
        self.calls: list[dict[str, str]] = []

    def suggest(
        self,
        *,
        agent_kind: str,
        bad_output: str,
        deterministic_reason: str,
        base_hint: str,
    ) -> str:
        self.calls.append(
            {
                "agent_kind": agent_kind,
                "bad_output": bad_output,
                "deterministic_reason": deterministic_reason,
                "base_hint": base_hint,
            }
        )
        return self.advice


class BackoffProtocolTests(unittest.TestCase):
    def test_parse_keep(self) -> None:
        model = _FakeModel(
            [
                "<backoff_judgement>\n"
                "decision: keep\n"
                "reason: |\n"
                "  still making progress\n"
                "</backoff_judgement>"
            ]
        )
        evaluator = BackoffEvaluator(
            model=model,
            system_template="You are a strict backoff evaluator.",
            user_template="{{ interaction_log }}",
            max_retries=2,
        )
        decision = evaluator.evaluate(log_messages=[{"role": "assistant", "content": "x", "step": 1}], candidate_steps=[0, 1])
        self.assertEqual(decision.decision, "keep")
        self.assertIsNone(decision.rollback_to_step)
        self.assertIn("progress", decision.reason)

    def test_parse_keep_from_reasoning_content_when_content_empty(self) -> None:
        model = _DictResponseModel(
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
                                            "I should keep going.\n"
                                            "</thinking>\n"
                                            "<backoff_judgement>\n"
                                            "decision: keep\n"
                                            "reason: |\n"
                                            "  still making progress\n"
                                            "</backoff_judgement>"
                                        ),
                                    }
                                }
                            ]
                        }
                    },
                }
            ]
        )
        evaluator = BackoffEvaluator(
            model=model,
            system_template="You are a strict backoff evaluator.",
            user_template="{{ interaction_log }}",
            max_retries=2,
        )
        decision = evaluator.evaluate(
            log_messages=[{"role": "assistant", "content": "x", "step": 1}],
            candidate_steps=[0, 1],
        )
        self.assertEqual(decision.decision, "keep")

    def test_parse_rollback_from_reasoning_content_when_content_empty(self) -> None:
        model = _DictResponseModel(
            [
                {
                    "content": "",
                    "extra": {
                        "response": {
                            "choices": [
                                {
                                    "message": {
                                        "content": "",
                                        "provider_specific_fields": {
                                            "reasoning_content": (
                                                "Rollback is safer.\n"
                                                "</thinking>\n"
                                                "<backoff_judgement>\n"
                                                "decision: rollback\n"
                                                "rollback_to_step: 1\n"
                                                "reason: |\n"
                                                "  loop detected\n"
                                                "agent_advice:\n"
                                                "  should_not: |\n"
                                                "    do not repeat the same loop\n"
                                                "  should_do: |\n"
                                                "    switch to a narrower verification path\n"
                                                "</backoff_judgement>"
                                            )
                                        },
                                    }
                                }
                            ]
                        }
                    },
                }
            ]
        )
        evaluator = BackoffEvaluator(
            model=model,
            system_template="You are a strict backoff evaluator.",
            user_template="{{ interaction_log }}",
            max_retries=2,
        )
        decision = evaluator.evaluate(
            log_messages=[{"role": "assistant", "content": "x", "step": 2}],
            candidate_steps=[0, 1, 2],
        )
        self.assertEqual(decision.decision, "rollback")
        self.assertEqual(decision.rollback_to_step, 1)

    def test_parse_with_plain_thought_prefix(self) -> None:
        model = _FakeModel(
            [
                "THOUGHT: there is still forward progress, no rollback needed.\n"
                "<backoff_judgement>\n"
                "decision: keep\n"
                "reason: |\n"
                "  still moving toward the target.\n"
                "</backoff_judgement>"
            ]
        )
        evaluator = BackoffEvaluator(
            model=model,
            system_template="You are a strict backoff evaluator.",
            user_template="{{ interaction_log }}",
            max_retries=1,
        )
        decision = evaluator.evaluate(
            log_messages=[{"role": "assistant", "content": "x", "step": 1}],
            candidate_steps=[0, 1],
        )
        self.assertEqual(decision.decision, "keep")

    def test_parse_accepts_inline_backoff_block(self) -> None:
        model = _FakeModel(
            [
                "THOUGHT: still making progress.\n"
                "<backoff_judgement>decision: keep\n"
                "reason: |\n"
                "  still moving toward the target.</backoff_judgement>"
            ]
        )
        evaluator = BackoffEvaluator(
            model=model,
            system_template="You are a strict backoff evaluator.",
            user_template="{{ interaction_log }}",
            max_retries=1,
        )
        decision = evaluator.evaluate(
            log_messages=[{"role": "assistant", "content": "x", "step": 1}],
            candidate_steps=[0, 1],
        )
        self.assertEqual(decision.decision, "keep")

    def test_parse_accepts_unclosed_backoff_block(self) -> None:
        model = _FakeModel(
            [
                "THOUGHT: still making progress.\n"
                "<backoff_judgement>decision: keep\n"
                "reason: |\n"
                "  still moving toward the target."
            ]
        )
        evaluator = BackoffEvaluator(
            model=model,
            system_template="You are a strict backoff evaluator.",
            user_template="{{ interaction_log }}",
            max_retries=1,
        )
        decision = evaluator.evaluate(
            log_messages=[{"role": "assistant", "content": "x", "step": 1}],
            candidate_steps=[0, 1],
        )
        self.assertEqual(decision.decision, "keep")

    def test_parse_uses_last_opening_when_nested_backoff_block_appears(self) -> None:
        model = _FakeModel(
            [
                "<backoff_judgement>\n"
                "decision: keep\n"
                "reason: |\n"
                "  old draft\n"
                "<backoff_judgement>\n"
                "decision: rollback\n"
                "rollback_to_step: 1\n"
                "reason: |\n"
                "  final decision after reflection\n"
                "agent_advice:\n"
                "  should_not: |\n"
                "    do not repeat the same loop\n"
                "  should_do: |\n"
                "    switch to a different verification path\n"
                "</backoff_judgement>"
            ]
        )
        evaluator = BackoffEvaluator(
            model=model,
            system_template="You are a strict backoff evaluator.",
            user_template="{{ interaction_log }}",
            max_retries=1,
        )
        decision = evaluator.evaluate(
            log_messages=[{"role": "assistant", "content": "x", "step": 2}],
            candidate_steps=[0, 1, 2],
        )
        self.assertEqual(decision.decision, "rollback")
        self.assertEqual(decision.rollback_to_step, 1)

    def test_parse_uses_last_backoff_judgement_block(self) -> None:
        model = _FakeModel(
            [
                "<backoff_judgement>\n"
                "decision: keep\n"
                "reason: |\n"
                "  old draft\n"
                "</backoff_judgement>\n"
                "<thought>\n"
                "Need rollback based on repeated loop.\n"
                "</thought>\n"
                "<backoff_judgement>\n"
                "decision: rollback\n"
                "rollback_to_step: 1\n"
                "reason: |\n"
                "  final decision after reflection\n"
                "agent_advice:\n"
                "  should_not: |\n"
                "    do not repeat the same loop\n"
                "  should_do: |\n"
                "    switch to a different verification path\n"
                "</backoff_judgement>"
            ]
        )
        evaluator = BackoffEvaluator(
            model=model,
            system_template="You are a strict backoff evaluator.",
            user_template="{{ interaction_log }}",
            max_retries=1,
        )
        decision = evaluator.evaluate(
            log_messages=[{"role": "assistant", "content": "x", "step": 2}],
            candidate_steps=[0, 1, 2],
        )
        self.assertEqual(decision.decision, "rollback")
        self.assertEqual(decision.rollback_to_step, 1)

    def test_extract_block_rejects_trailing_text_after_close(self) -> None:
        evaluator = BackoffEvaluator(
            model=_FakeModel([]),
            system_template="You are a strict backoff evaluator.",
            user_template="{{ interaction_log }}",
            max_retries=1,
        )
        with self.assertRaises(Exception):
            evaluator._extract_block(
                "<backoff_judgement>decision: keep\nreason: ok</backoff_judgement> trailing"
            )

    def test_extract_block_accepts_trailing_stray_closing_tag(self) -> None:
        evaluator = BackoffEvaluator(
            model=_FakeModel([]),
            system_template="You are a strict backoff evaluator.",
            user_template="{{ interaction_log }}",
            max_retries=1,
        )
        body = evaluator._extract_block(
            "<backoff_judgement>decision: keep\nreason: ok</backoff_judgement>\n</backoff_judgement>\n\n"
        )
        self.assertIn("decision: keep", body)

    def test_extract_block_rejects_unknown_trailing_closing_tag(self) -> None:
        evaluator = BackoffEvaluator(
            model=_FakeModel([]),
            system_template="You are a strict backoff evaluator.",
            user_template="{{ interaction_log }}",
            max_retries=1,
        )
        with self.assertRaises(Exception):
            evaluator._extract_block(
                "<backoff_judgement>decision: keep\nreason: ok</backoff_judgement></bad_close>"
            )

    def test_parse_rollback(self) -> None:
        model = _FakeModel(
            [
                "<backoff_judgement>\n"
                "decision: rollback\n"
                "rollback_to_step: 3\n"
                "reason: |\n"
                "  loop detected\n"
                "agent_advice:\n"
                "  should_not: |\n"
                "    do not repeat the same failing script\n"
                "  should_do: |\n"
                "    use the latest traceback and pick another path\n"
                "</backoff_judgement>"
            ]
        )
        evaluator = BackoffEvaluator(
            model=model,
            system_template="You are a strict backoff evaluator.",
            user_template="{{ interaction_log }}",
            max_retries=2,
        )
        decision = evaluator.evaluate(
            log_messages=[{"role": "assistant", "content": "x", "step": 4}],
            candidate_steps=[1, 2, 3],
        )
        self.assertEqual(decision.decision, "rollback")
        self.assertEqual(decision.rollback_to_step, 3)
        self.assertIn("do not repeat", decision.advice_should_not)
        self.assertIn("latest traceback", decision.advice_should_do)

    def test_retry_on_invalid_output_uses_conversational_feedback(self) -> None:
        judge = _FakeJudge(advice="- Your output had extra content; keep only the required block.")
        model = _FakeModel(
            [
                "invalid output",
                "<backoff_judgement>\n"
                "decision: keep\n"
                "reason: |\n"
                "  recovered after retry\n"
                "</backoff_judgement>",
            ]
        )
        evaluator = BackoffEvaluator(
            model=model,
            format_judge=judge,
            system_template="You are a strict backoff evaluator.",
            user_template="{{ interaction_log }}",
            max_retries=3,
        )
        decision = evaluator.evaluate(log_messages=[{"role": "assistant", "content": "x", "step": 1}], candidate_steps=[0, 1])
        self.assertEqual(decision.decision, "keep")
        self.assertEqual(model.calls, 2)
        self.assertEqual(len(judge.calls), 1)
        self.assertEqual(judge.calls[0]["agent_kind"], "root")
        second_query = model.queries[1]
        self.assertEqual(second_query[2]["role"], "assistant")
        self.assertEqual(second_query[2]["content"], "invalid output")
        self.assertEqual(second_query[3]["role"], "user")
        self.assertIn("Reply with exactly one <backoff_judgement> block.", second_query[3]["content"])
        self.assertIn("Parser reason:", second_query[3]["content"])
        self.assertIn("LLM judge analysis", second_query[3]["content"])
        self.assertIn("extra content", second_query[3]["content"])

    def test_invalid_output_exhausts_retry_budget_as_fallback_keep(self) -> None:
        model = _FakeModel(
            [
                "bad-output-1",
                "bad-output-2",
                "bad-output-3",
            ]
        )
        evaluator = BackoffEvaluator(
            model=model,
            system_template="You are a strict backoff evaluator.",
            user_template="{{ interaction_log }}",
            max_retries=3,
        )
        decision = evaluator.evaluate(
            log_messages=[{"role": "assistant", "content": "x", "step": 1}],
            candidate_steps=[0, 1],
        )
        self.assertEqual(decision.decision, "keep")
        self.assertIn("format-retries-exhausted fallback keep", decision.reason)
        self.assertEqual(decision.raw_output, "bad-output-3")

    def test_retry_on_yaml_parse_error_uses_conversational_feedback(self) -> None:
        judge = _FakeJudge(advice="- Fix YAML syntax and keep only valid mapping keys.")
        model = _FakeModel(
            [
                "<backoff_judgement>\n"
                "decision: keep\n"
                "reason: |\n"
                "  malformed yaml payload\n"
                "broken: [1, 2\n"
                "</backoff_judgement>",
                "<backoff_judgement>\n"
                "decision: keep\n"
                "reason: |\n"
                "  recovered after yaml fix\n"
                "</backoff_judgement>",
            ]
        )
        evaluator = BackoffEvaluator(
            model=model,
            format_judge=judge,
            system_template="You are a strict backoff evaluator.",
            user_template="{{ interaction_log }}",
            max_retries=3,
        )
        decision = evaluator.evaluate(
            log_messages=[{"role": "assistant", "content": "x", "step": 1}],
            candidate_steps=[0, 1],
        )
        self.assertEqual(decision.decision, "keep")
        self.assertEqual(model.calls, 2)
        self.assertEqual(len(judge.calls), 1)
        second_query = model.queries[1]
        self.assertEqual(second_query[2]["role"], "assistant")
        self.assertEqual(second_query[3]["role"], "user")
        self.assertIn("Parser reason:", second_query[3]["content"])
        self.assertIn("while parsing a flow sequence", second_query[3]["content"])

    def test_mixed_non_format_and_format_exhaustion_still_raises(self) -> None:
        model = _FakeModel(
            [
                RuntimeError("transport failure"),
                "bad-output-2",
                "bad-output-3",
            ]
        )
        evaluator = BackoffEvaluator(
            model=model,
            system_template="You are a strict backoff evaluator.",
            user_template="{{ interaction_log }}",
            max_retries=3,
        )
        with self.assertRaises(RuntimeError) as ctx:
            evaluator.evaluate(
                log_messages=[{"role": "assistant", "content": "x", "step": 1}],
                candidate_steps=[0, 1],
            )
        text = str(ctx.exception)
        self.assertIn("failed after 3 retries", text)
        self.assertIn("bad-output-3", text)

    def test_non_format_error_does_not_inject_feedback(self) -> None:
        judge = _FakeJudge()
        model = _FakeModel(
            [
                RuntimeError("transport failure"),
                "<backoff_judgement>\n"
                "decision: keep\n"
                "reason: |\n"
                "  recovered after transient failure\n"
                "</backoff_judgement>",
            ]
        )
        evaluator = BackoffEvaluator(
            model=model,
            format_judge=judge,
            system_template="You are a strict backoff evaluator.",
            user_template="{{ interaction_log }}",
            max_retries=3,
        )
        decision = evaluator.evaluate(
            log_messages=[{"role": "assistant", "content": "x", "step": 1}],
            candidate_steps=[0, 1],
        )
        self.assertEqual(decision.decision, "keep")
        self.assertEqual(model.calls, 2)
        self.assertEqual(len(model.queries[0]), 2)
        self.assertEqual(len(model.queries[1]), 2)
        self.assertEqual(judge.calls, [])

    def test_reject_reason_before_decision(self) -> None:
        model = _FakeModel(
            [
                "<backoff_judgement>\n"
                "reason: |\n"
                "  details first\n"
                "decision: keep\n"
                "</backoff_judgement>"
            ]
        )
        evaluator = BackoffEvaluator(
            model=model,
            system_template="You are a strict backoff evaluator.",
            user_template="{{ interaction_log }}",
            max_retries=1,
        )
        decision = evaluator.evaluate(
            log_messages=[{"role": "assistant", "content": "x", "step": 1}],
            candidate_steps=[0, 1],
        )
        self.assertEqual(decision.decision, "keep")
        self.assertIn("format-retries-exhausted fallback keep", decision.reason)

    def test_reject_rollback_without_agent_advice(self) -> None:
        model = _FakeModel(
            [
                "<backoff_judgement>\n"
                "decision: rollback\n"
                "rollback_to_step: 1\n"
                "reason: |\n"
                "  loop detected\n"
                "</backoff_judgement>"
            ]
        )
        evaluator = BackoffEvaluator(
            model=model,
            system_template="You are a strict backoff evaluator.",
            user_template="{{ interaction_log }}",
            max_retries=1,
        )
        decision = evaluator.evaluate(
            log_messages=[{"role": "assistant", "content": "x", "step": 1}],
            candidate_steps=[0, 1],
        )
        self.assertEqual(decision.decision, "keep")
        self.assertIn("format-retries-exhausted fallback keep", decision.reason)

    def test_reject_rollback_with_missing_should_not(self) -> None:
        model = _FakeModel(
            [
                "<backoff_judgement>\n"
                "decision: rollback\n"
                "rollback_to_step: 1\n"
                "reason: |\n"
                "  loop detected\n"
                "agent_advice:\n"
                "  should_do: |\n"
                "    try a different strategy\n"
                "</backoff_judgement>"
            ]
        )
        evaluator = BackoffEvaluator(
            model=model,
            system_template="You are a strict backoff evaluator.",
            user_template="{{ interaction_log }}",
            max_retries=1,
        )
        decision = evaluator.evaluate(
            log_messages=[{"role": "assistant", "content": "x", "step": 1}],
            candidate_steps=[0, 1],
        )
        self.assertEqual(decision.decision, "keep")
        self.assertIn("format-retries-exhausted fallback keep", decision.reason)

    def test_reject_rollback_with_missing_should_do(self) -> None:
        model = _FakeModel(
            [
                "<backoff_judgement>\n"
                "decision: rollback\n"
                "rollback_to_step: 1\n"
                "reason: |\n"
                "  loop detected\n"
                "agent_advice:\n"
                "  should_not: |\n"
                "    do not repeat the same failing path\n"
                "</backoff_judgement>"
            ]
        )
        evaluator = BackoffEvaluator(
            model=model,
            system_template="You are a strict backoff evaluator.",
            user_template="{{ interaction_log }}",
            max_retries=1,
        )
        decision = evaluator.evaluate(
            log_messages=[{"role": "assistant", "content": "x", "step": 1}],
            candidate_steps=[0, 1],
        )
        self.assertEqual(decision.decision, "keep")
        self.assertIn("format-retries-exhausted fallback keep", decision.reason)


if __name__ == "__main__":
    unittest.main()
