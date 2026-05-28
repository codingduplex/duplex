from __future__ import annotations

import re
import unittest
from pathlib import Path

import yaml


_ROOT = Path(__file__).resolve().parents[1]
_PROMPT_NOTE_LINE_1 = (
    "Note: <project_modifications_since_start> only provides a file-level name-status list."
)
_PROMPT_NOTE_LINE_2 = (
    "If you need exact hunks/content, inspect them with git (e.g., `git diff --no-color`, "
    "`git diff --no-color -- <path>`)."
)


def _extract_tag_set(template: str) -> set[str]:
    tags: set[str] = set()
    for line in template.splitlines():
        m = re.match(r"\s*-\s*<([a-z_]+)>\s+\.\.\.\s*</\1>(?:\s+.*)?$", line)
        if m:
            tags.add(m.group(1))
    return tags


class StagePromptsGitDiffHintTests(unittest.TestCase):
    def test_stage_prompts_include_name_status_hint_and_keep_action_tags(self) -> None:
        cases = [
            (
                "configs/stage2_fix.yaml",
                {
                    "exec_bash_cmd",
                    "spawn_child_agent",
                    "reply_query",
                    "review_modify_result",
                    "state_update_report",
                    "ask_previous_stage",
                    "argue_previous_stage",
                    "submit_stage",
                },
            ),
            (
                "configs/stage3_cleanup.yaml",
                {
                    "exec_bash_cmd",
                    "spawn_child_agent",
                    "reply_query",
                    "review_modify_result",
                    "state_update_report",
                    "ask_previous_stage",
                    "argue_previous_stage",
                    "submit",
                },
            ),
            (
                "configs/stage2_fix_no_modify.yaml",
                {"exec_bash_cmd", "ask_previous_stage", "argue_previous_stage", "submit_stage"},
            ),
            (
                "configs/stage3_cleanup_no_modify.yaml",
                {"exec_bash_cmd", "ask_previous_stage", "argue_previous_stage", "submit"},
            ),
        ]

        for rel_path, expected_tags in cases:
            with self.subTest(path=rel_path):
                full_path = _ROOT / rel_path
                data = yaml.safe_load(full_path.read_text(encoding="utf-8"))

                instance_template = data["agent"]["instance_template"]
                self.assertIn(_PROMPT_NOTE_LINE_1, instance_template)
                self.assertIn(_PROMPT_NOTE_LINE_2, instance_template)

                system_tags = _extract_tag_set(data["agent"]["system_template"])
                format_error_tags = _extract_tag_set(data["agent"]["format_error_template"])
                self.assertEqual(system_tags, expected_tags)
                self.assertEqual(format_error_tags, expected_tags)

    def test_no_modify_prompts_use_base_style_edit_guidance(self) -> None:
        no_modify_prompt_paths = [
            "configs/stage1_repro_no_modify.yaml",
            "configs/stage2_fix_no_modify.yaml",
            "configs/stage3_cleanup_no_modify.yaml",
        ]
        forbidden_fragments = [
            "Runtime still blocks high-risk partial-edit commands",
            "## Using Python for File Edits",
            "DO NOT USE fragile regex patterns or standard `sed -i`/`perl -i` in-place edits.",
        ]
        required_fragments = [
            "Create a new file:",
            "cat <<'EOF' > newfile.py",
            "Edit files with sed:",
            "sed -i 's/old_string/new_string/g' filename.py",
            "sed -i 's/old_string/new_string/' filename.py",
            "sed -i '1s/old_string/new_string/' filename.py",
            "sed -i '1,10s/old_string/new_string/g' filename.py",
            "View file content:",
            "nl -ba filename.py | sed -n '10,20p'",
            "Any other command you want to run:",
            "anything",
        ]

        for rel_path in no_modify_prompt_paths:
            with self.subTest(path=rel_path):
                full_path = _ROOT / rel_path
                data = yaml.safe_load(full_path.read_text(encoding="utf-8"))
                instance_template = data["agent"]["instance_template"]

                for fragment in forbidden_fragments:
                    self.assertNotIn(fragment, instance_template)
                for fragment in required_fragments:
                    self.assertIn(fragment, instance_template)

    def test_no_modify_stage_prompts_include_inter_stage_query_guidance(self) -> None:
        stage2_path = _ROOT / "configs/stage2_fix_no_modify.yaml"
        stage3_path = _ROOT / "configs/stage3_cleanup_no_modify.yaml"

        stage2_template = yaml.safe_load(stage2_path.read_text(encoding="utf-8"))["agent"][
            "instance_template"
        ]
        self.assertIn("<ask_previous_stage>", stage2_template)
        self.assertIn("<argue_previous_stage>", stage2_template)
        self.assertIn("query Stage 1 directly", stage2_template)

        stage3_template = yaml.safe_load(stage3_path.read_text(encoding="utf-8"))["agent"][
            "instance_template"
        ]
        self.assertIn("<ask_previous_stage>", stage3_template)
        self.assertIn("<argue_previous_stage>", stage3_template)
        self.assertIn("Do not query Stage 1 directly from Stage 3.", stage3_template)

    def test_stage2_prompts_use_deterministic_previous_stage_failure_language(self) -> None:
        stage2_prompt_paths = [
            "configs/stage2_fix.yaml",
            "configs/stage2_fix_no_modify.yaml",
        ]

        stage2_required_fragments = [
            "naive and currently unreliable",
            "You MUST first enhance and repair",
            "Do not rebuild from scratch unless strictly necessary",
            "Only after this enhancement/repair pass is complete",
        ]
        stage2_forbidden_fragments = [
            "Do not assume the previous stage is always correct or complete.",
            "may be wrong, weak, or missing key checks.",
            "If review finds issues,",
        ]

        for rel_path in stage2_prompt_paths:
            with self.subTest(path=rel_path):
                full_path = _ROOT / rel_path
                data = yaml.safe_load(full_path.read_text(encoding="utf-8"))
                instance_template = data["agent"]["instance_template"]

                for fragment in stage2_required_fragments:
                    self.assertIn(fragment, instance_template)
                for fragment in stage2_forbidden_fragments:
                    self.assertNotIn(fragment, instance_template)

    def test_stage3_prompts_keep_softer_previous_stage_review_language(self) -> None:
        stage3_prompt_paths = [
            "configs/stage3_cleanup.yaml",
            "configs/stage3_cleanup_no_modify.yaml",
        ]

        stage3_required_fragments = [
            "The previous stage has already implemented the bug fix and finished verification.",
            "If Stage 2 work is incorrect or incomplete, repair or enhance it first, then continue cleanup.",
            "Do not assume the previous stage is always correct or complete.",
            "If review finds wrong conclusions, missing verification, or incorrect fix behavior, you MUST correct or enhance them first",
        ]
        stage3_forbidden_fragments = [
            "The previous stage output should be treated as a naive and currently unreliable implementation/verification baseline.",
            "Only after this enhancement/repair pass is complete may you proceed with Stage 3 cleanup and submission.",
        ]

        for rel_path in stage3_prompt_paths:
            with self.subTest(path=rel_path):
                full_path = _ROOT / rel_path
                data = yaml.safe_load(full_path.read_text(encoding="utf-8"))
                instance_template = data["agent"]["instance_template"]

                for fragment in stage3_required_fragments:
                    self.assertIn(fragment, instance_template)
                for fragment in stage3_forbidden_fragments:
                    self.assertNotIn(fragment, instance_template)

    def test_reasoning_standard_prompts_remove_visible_thought_sections(self) -> None:
        reasoning_prompt_paths = [
            (
                "configs/stage1_repro_reasoning.yaml",
                {
                    "exec_bash_cmd",
                    "spawn_child_agent",
                    "reply_query",
                    "review_modify_result",
                    "state_update_report",
                    "submit_stage",
                },
            ),
            (
                "configs/stage2_fix_reasoning.yaml",
                {
                    "exec_bash_cmd",
                    "spawn_child_agent",
                    "reply_query",
                    "review_modify_result",
                    "state_update_report",
                    "ask_previous_stage",
                    "argue_previous_stage",
                    "submit_stage",
                },
            ),
            (
                "configs/stage3_cleanup_reasoning.yaml",
                {
                    "exec_bash_cmd",
                    "spawn_child_agent",
                    "reply_query",
                    "review_modify_result",
                    "state_update_report",
                    "ask_previous_stage",
                    "argue_previous_stage",
                    "submit",
                },
            ),
            (
                "configs/modify_reasoning.yaml",
                {
                    "exec_bash_cmd",
                    "report",
                    "ask_parent",
                    "argue_parent",
                },
            ),
        ]

        for rel_path, expected_tags in reasoning_prompt_paths:
            with self.subTest(path=rel_path):
                data = yaml.safe_load((_ROOT / rel_path).read_text(encoding="utf-8"))
                agent_block = data["agent"]
                joined = "\n".join(
                    [
                        agent_block["system_template"],
                        agent_block["instance_template"],
                        agent_block["format_error_template"],
                    ]
                )

                self.assertNotIn("Include a THOUGHT", joined)
                self.assertNotIn("THOUGHT:", joined)
                self.assertIn("reason privately", joined)
                self.assertIn("smartest and most robust approach", joined)

                system_tags = _extract_tag_set(agent_block["system_template"])
                format_error_tags = _extract_tag_set(agent_block["format_error_template"])
                self.assertEqual(system_tags, expected_tags)
                self.assertEqual(format_error_tags, expected_tags)


if __name__ == "__main__":
    unittest.main()
