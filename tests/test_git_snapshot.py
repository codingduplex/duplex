from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from subagents.git_snapshot import (
    capture_snapshot,
    diff_snapshots,
    restore_snapshot,
    reverse_apply_patch,
)


def _exec_local(command: str) -> tuple[int, bytes]:
    proc = subprocess.run(
        command,
        shell=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=False,
        env={**os.environ, "PAGER": "cat"},
    )
    if proc.returncode == 0:
        return proc.returncode, proc.stdout
    return proc.returncode, proc.stdout + proc.stderr


def _exec_local_all(command: str) -> tuple[int, bytes]:
    """
    Mimic Docker's exec behavior where stdout/stderr are returned together
    even on success.
    """
    proc = subprocess.run(
        command,
        shell=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=False,
        env={**os.environ, "PAGER": "cat"},
    )
    return proc.returncode, proc.stdout + proc.stderr


class GitSnapshotTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = Path(tempfile.mkdtemp(prefix="argue-agent-snap-"))
        subprocess.run(f"git -C {self.tmp_dir} init", shell=True, check=True, stdout=subprocess.DEVNULL)
        (self.tmp_dir / "a.txt").write_text("line-1\n", encoding="utf-8")

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_capture_diff_and_reverse_apply(self) -> None:
        before = capture_snapshot(_exec_local, repo_path=str(self.tmp_dir))

        (self.tmp_dir / "a.txt").write_text("line-1\nline-2\n", encoding="utf-8")
        (self.tmp_dir / "b.txt").write_text("new-file\n", encoding="utf-8")

        after = capture_snapshot(_exec_local, repo_path=str(self.tmp_dir))
        patch = diff_snapshots(_exec_local, before, after, repo_path=str(self.tmp_dir))

        self.assertIn("diff --git a/a.txt b/a.txt", patch)
        self.assertIn("diff --git a/b.txt b/b.txt", patch)

        reverse_apply_patch(_exec_local, patch, repo_path=str(self.tmp_dir))

        self.assertEqual((self.tmp_dir / "a.txt").read_text(encoding="utf-8"), "line-1\n")
        self.assertFalse((self.tmp_dir / "b.txt").exists())

    def test_reverse_apply_empty_patch_is_noop(self) -> None:
        before = capture_snapshot(_exec_local, repo_path=str(self.tmp_dir))
        after = capture_snapshot(_exec_local, repo_path=str(self.tmp_dir))
        patch = diff_snapshots(_exec_local, before, after, repo_path=str(self.tmp_dir))
        self.assertEqual(patch, "")

        reverse_apply_patch(_exec_local, patch, repo_path=str(self.tmp_dir))
        self.assertEqual((self.tmp_dir / "a.txt").read_text(encoding="utf-8"), "line-1\n")

    def test_restore_snapshot_restores_exact_state(self) -> None:
        baseline = capture_snapshot(_exec_local, repo_path=str(self.tmp_dir))

        (self.tmp_dir / "a.txt").write_text("mutated\n", encoding="utf-8")
        (self.tmp_dir / "c.txt").write_text("new\n", encoding="utf-8")

        restore_snapshot(_exec_local, baseline, repo_path=str(self.tmp_dir))
        self.assertEqual((self.tmp_dir / "a.txt").read_text(encoding="utf-8"), "line-1\n")
        self.assertFalse((self.tmp_dir / "c.txt").exists())

    def test_diff_snapshots_with_embedded_repo_warning(self) -> None:
        # Ensure the advice is enabled so git prints the embedded-repo warning on add.
        subprocess.run(
            f"git -C {self.tmp_dir} config advice.addEmbeddedRepo true",
            shell=True,
            check=True,
            stdout=subprocess.DEVNULL,
        )

        embedded = self.tmp_dir / "astropy_helpers"
        embedded.mkdir()
        subprocess.run(f"git -C {embedded} init", shell=True, check=True, stdout=subprocess.DEVNULL)
        (embedded / "inner.txt").write_text("inner\n", encoding="utf-8")
        subprocess.run(f"git -C {embedded} add -A", shell=True, check=True, stdout=subprocess.DEVNULL)
        subprocess.run(
            f"git -C {embedded} -c user.email=test@example.com -c user.name=test commit -m init",
            shell=True,
            check=True,
            stdout=subprocess.DEVNULL,
        )

        before = capture_snapshot(_exec_local_all, repo_path=str(self.tmp_dir))
        self.assertRegex(before.tree, r"^[0-9a-f]{40}$")

        (self.tmp_dir / "a.txt").write_text("line-1\nline-2\n", encoding="utf-8")
        after = capture_snapshot(_exec_local_all, repo_path=str(self.tmp_dir))
        patch = diff_snapshots(_exec_local_all, before, after, repo_path=str(self.tmp_dir))
        self.assertIn("diff --git a/a.txt b/a.txt", patch)

    def test_restore_snapshot_handles_binary_files(self) -> None:
        binary_path = self.tmp_dir / "sphinx_test" / "_build" / ".doctrees" / "environment.pickle"
        binary_path.parent.mkdir(parents=True, exist_ok=True)
        baseline_bytes = b"\x00\x01\x02abc\xff"
        binary_path.write_bytes(baseline_bytes)
        baseline = capture_snapshot(_exec_local, repo_path=str(self.tmp_dir))

        binary_path.write_bytes(b"\x10\x11\x12def\xfe\xfd")
        restored_before = capture_snapshot(_exec_local, repo_path=str(self.tmp_dir))
        self.assertNotEqual(restored_before.tree, baseline.tree)

        restore_snapshot(_exec_local, baseline, repo_path=str(self.tmp_dir))
        self.assertEqual(binary_path.read_bytes(), baseline_bytes)

    def test_restore_snapshot_does_not_pass_large_patch_via_argv(self) -> None:
        large = self.tmp_dir / "large.txt"
        large.write_text("A" * 350000 + "\n", encoding="utf-8")
        baseline = capture_snapshot(_exec_local, repo_path=str(self.tmp_dir))

        large.write_text("B" * 350000 + "\n", encoding="utf-8")

        commands: list[str] = []

        def _exec_record(command: str) -> tuple[int, bytes]:
            commands.append(command)
            return _exec_local(command)

        restore_snapshot(_exec_record, baseline, repo_path=str(self.tmp_dir))
        self.assertEqual(large.read_text(encoding="utf-8"), "A" * 350000 + "\n")
        self.assertTrue(commands)
        self.assertLess(max(len(cmd) for cmd in commands), 10000)


if __name__ == "__main__":
    unittest.main()
