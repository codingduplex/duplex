from __future__ import annotations

import re
import shlex
import uuid
from dataclasses import dataclass
from typing import Callable


ExecCommand = Callable[[str], tuple[int, bytes]]


class GitSnapshotError(RuntimeError):
    """Raised when git snapshot/diff/revert operations fail."""


@dataclass(frozen=True)
class GitSnapshot:
    tree: str


def _decode_output(output: bytes) -> str:
    return output.decode("utf-8", errors="replace")


def _run_checked(exec_command: ExecCommand, command: str, *, op_name: str) -> str:
    rc, out = exec_command(command)
    text = _decode_output(out)
    if rc != 0:
        raise GitSnapshotError(f"{op_name} failed (rc={rc}).\n{text}")
    return text


def capture_snapshot(exec_command: ExecCommand, *, repo_path: str = "/testbed") -> GitSnapshot:
    """
    Capture repository state as a git tree object using an isolated temporary index.

    This keeps HEAD and the real index untouched while still including untracked files
    in the captured tree (via `git add -A` against the temporary index).
    """
    repo_q = shlex.quote(repo_path)
    script = "\n".join(
        [
            "tmp_index=$(mktemp /tmp/argue_agent_index.XXXXXX) || exit 1",
            "rm -f \"$tmp_index\"",
            f"GIT_INDEX_FILE=\"$tmp_index\" git -C {repo_q} add -A >/dev/null || {{ rc=$?; rm -f \"$tmp_index\"; exit $rc; }}",
            f"tree=$(GIT_INDEX_FILE=\"$tmp_index\" git -C {repo_q} write-tree) || {{ rc=$?; rm -f \"$tmp_index\"; exit $rc; }}",
            "rm -f \"$tmp_index\"",
            # Prefix the tree hash so we can reliably parse it even if exec_command
            # returns combined stdout/stderr and git prints warnings to stderr.
            "printf '__ARGUE_AGENT_TREE__=%s' \"$tree\"",
        ]
    )
    out = _run_checked(exec_command, script, op_name="capture_snapshot")
    m = re.search(r"__ARGUE_AGENT_TREE__=([0-9a-f]{40})", out)
    if m is None:
        raise GitSnapshotError(f"capture_snapshot returned no parseable tree hash.\n{out}")
    tree = m.group(1)
    return GitSnapshot(tree=tree)


def diff_snapshots(
    exec_command: ExecCommand,
    before: GitSnapshot,
    after: GitSnapshot,
    *,
    repo_path: str = "/testbed",
) -> str:
    repo_q = shlex.quote(repo_path)
    before_q = shlex.quote(before.tree)
    after_q = shlex.quote(after.tree)
    cmd = f"git -C {repo_q} diff --no-color {before_q} {after_q}"
    return _run_checked(exec_command, cmd, op_name="diff_snapshots")


def list_snapshot_changes_name_status(
    exec_command: ExecCommand,
    before: GitSnapshot,
    after: GitSnapshot,
    *,
    repo_path: str = "/testbed",
) -> str:
    """
    List file-level changes between two snapshots using git name-status format.

    Example lines:
    - M\tpath/to/file.py
    - A\tpath/to/new_file.py
    - D\tpath/to/deleted_file.py
    - R100\told.py\tnew.py
    """
    repo_q = shlex.quote(repo_path)
    before_q = shlex.quote(before.tree)
    after_q = shlex.quote(after.tree)
    cmd = (
        f"git -C {repo_q} diff --name-status --find-renames=50% "
        f"{before_q} {after_q}"
    )
    return _run_checked(exec_command, cmd, op_name="list_snapshot_changes_name_status")


def reverse_apply_patch(
    exec_command: ExecCommand,
    patch_text: str,
    *,
    repo_path: str = "/testbed",
    tmp_dir: str = "/tmp",
) -> None:
    """
    Revert changes represented by `patch_text` from the current working tree.

    The patch is applied in reverse (`git apply -R`). This intentionally touches
    only files included in the patch, avoiding broad resets of unrelated files.
    """
    if not (patch_text or "").strip():
        return

    patch_path = f"{tmp_dir.rstrip('/')}/argue_agent_revert_{uuid.uuid4().hex}.patch"
    delimiter = f"__ARGUE_AGENT_PATCH_{uuid.uuid4().hex}__"
    patch_q = shlex.quote(patch_path)
    repo_q = shlex.quote(repo_path)
    body = patch_text.rstrip("\n")
    script = (
        f"cat > {patch_q} <<'{delimiter}'\n"
        f"{body}\n"
        f"{delimiter}\n"
        f"git -C {repo_q} apply -R --whitespace=nowarn {patch_q}\n"
        "rc=$?\n"
        f"rm -f {patch_q}\n"
        "exit $rc"
    )
    _run_checked(exec_command, script, op_name="reverse_apply_patch")


def restore_snapshot(
    exec_command: ExecCommand,
    target: GitSnapshot,
    *,
    repo_path: str = "/testbed",
) -> None:
    """
    Restore working tree to the target snapshot without moving HEAD.

    Implementation:
    1) capture current snapshot
    2) generate diff(target -> current) inside the target environment
       with --binary --full-index into a temporary patch file
    3) reverse-apply that patch to reach target

    The diff is generated and applied fully in the target environment so we never
    pass huge patch text through argv (avoids "argument list too long").
    """
    current = capture_snapshot(exec_command, repo_path=repo_path)
    if current.tree == target.tree:
        return

    repo_q = shlex.quote(repo_path)
    target_q = shlex.quote(target.tree)
    current_q = shlex.quote(current.tree)
    patch_path = f"/tmp/argue_agent_restore_{uuid.uuid4().hex}.patch"
    patch_q = shlex.quote(patch_path)
    script = "\n".join(
        [
            f"git -C {repo_q} diff --no-color --binary --full-index {target_q} {current_q} > {patch_q}",
            "rc=$?",
            f"if [ $rc -ne 0 ]; then rm -f {patch_q}; exit $rc; fi",
            f"git -C {repo_q} apply -R --whitespace=nowarn {patch_q}",
            "rc=$?",
            f"rm -f {patch_q}",
            "exit $rc",
        ]
    )
    _run_checked(exec_command, script, op_name="restore_snapshot")
