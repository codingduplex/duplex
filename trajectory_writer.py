from __future__ import annotations

import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from minisweagent.run.utils.save import save_traj
from subagents.global_budget import snapshot_global_budget


@dataclass
class TrajectoryWriter:
    """
    Incrementally persists the *same* trajectory schema by rewriting the whole JSON.

    Strategy:
    - write to a temp file with a monotonically increasing version suffix
    - atomically replace the target file (os.replace)
    - optionally clean up older temp files
    """

    target_path: Path
    keep_tmp: int = 2
    static_top_level: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        self.target_path = Path(self.target_path)
        self.target_path.parent.mkdir(parents=True, exist_ok=True)
        self._version = 0

    @property
    def version(self) -> int:
        return self._version

    def _tmp_path(self) -> Path:
        # Keep the version in the temp filename so it's easy to identify the newest
        # temp file after a crash.
        self._version += 1
        return self.target_path.with_name(
            f"{self.target_path.name}.tmp.v{self._version:08d}"
        )

    def flush(
        self,
        agent: Any,
        *,
        exit_status: str | None = None,
        result: str | None = None,
        extra_info: dict | None = None,
    ) -> None:
        tmp_path = self._tmp_path()
        snap = snapshot_global_budget()
        runtime_model_stats = {
            "instance_cost": float(snap.used_cost),
            "api_calls": int(snap.used_steps),
            "llm_api_calls": int(snap.used_llm_calls),
        }
        merged_extra_info = dict(extra_info or {})
        existing_model_stats = merged_extra_info.get("model_stats")
        if isinstance(existing_model_stats, dict):
            next_model_stats = dict(existing_model_stats)
            next_model_stats.update(runtime_model_stats)
            merged_extra_info["model_stats"] = next_model_stats
        else:
            merged_extra_info["model_stats"] = runtime_model_stats
        # Persist using the standard mini-swe-agent trajectory schema (same "messages" list).
        save_traj(
            agent,
            tmp_path,
            print_path=False,
            exit_status=exit_status,
            result=result,
            extra_info=merged_extra_info,
            # Additive metadata only (do not remove existing fields)
            write_version=self._version,
            write_time=time.time(),
            **(self.static_top_level or {}),
        )

        # Atomic replace of the target file.
        os.replace(tmp_path, self.target_path)

        # Best-effort cleanup of older temp files.
        if self.keep_tmp <= 0:
            return
        try:
            tmp_glob = f"{self.target_path.name}.tmp.v*"
            tmp_files = sorted(self.target_path.parent.glob(tmp_glob))
            # Keep the newest N temp files (if any still exist).
            for p in tmp_files[:-self.keep_tmp]:
                try:
                    p.unlink()
                except OSError:
                    pass
        except OSError:
            # Non-fatal; keep going.
            pass
