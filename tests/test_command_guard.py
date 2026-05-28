from __future__ import annotations

import unittest

from subagents.command_guard import detect_high_risk_partial_edit


class CommandGuardTests(unittest.TestCase):
    def test_detects_sed_in_place(self) -> None:
        reason = detect_high_risk_partial_edit("sed -i 's/a/b/' /testbed/a.py")
        self.assertIsNotNone(reason)
        self.assertIn("sed -i", reason or "")

    def test_detects_perl_in_place(self) -> None:
        reason = detect_high_risk_partial_edit("perl -0777 -i -pe 's/a/b/g' /testbed/a.py")
        self.assertIsNotNone(reason)
        self.assertIn("sed -i/perl -i", reason or "")

    def test_allows_patch_related_commands(self) -> None:
        self.assertIsNone(detect_high_risk_partial_edit("patch -p0 < /tmp/fix.patch"))
        self.assertIsNone(detect_high_risk_partial_edit("git apply /tmp/fix.patch"))
        self.assertIsNone(detect_high_risk_partial_edit("apply_patch < /tmp/fix.patch"))

    def test_detects_interactive_editor(self) -> None:
        reason = detect_high_risk_partial_edit("vim /testbed/foo.py")
        self.assertIsNotNone(reason)
        self.assertIn("interactive editor", reason or "")

    def test_allows_heredoc_write(self) -> None:
        self.assertIsNone(
            detect_high_risk_partial_edit(
                "cat > /testbed/x.py << 'EOF'\nprint('ok')\nEOF"
            )
        )

    def test_allows_python_script_execution(self) -> None:
        self.assertIsNone(detect_high_risk_partial_edit("python /tmp/edit.py"))

    def test_allows_tee_write(self) -> None:
        self.assertIsNone(detect_high_risk_partial_edit("echo hi | tee /testbed/x.txt"))

    def test_allows_rm(self) -> None:
        self.assertIsNone(detect_high_risk_partial_edit("rm -f /testbed/tmp.txt"))


if __name__ == "__main__":
    unittest.main()
