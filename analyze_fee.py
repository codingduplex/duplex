"""
Analyze cost/fee from trajectory files only.

Reads model_stats (instance_cost, api_calls, llm_api_calls) from each traj JSON
and reports cost statistics. No dependency on preds, difficulty, or backtest results.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class CostRecord:
    instance_id: str
    path: str
    parsed: bool
    parse_error: str | None
    instance_cost: float | None
    api_calls: float | None
    llm_api_calls: float | None
    project: str | None


def safe_float(value: Any) -> float | None:
    try:
        if value is None:
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def quantile(values: list[float], p: float) -> float:
    if not values:
        return float("nan")
    if len(values) == 1:
        return values[0]
    if p <= 0:
        return values[0]
    if p >= 100:
        return values[-1]
    idx = (len(values) - 1) * (p / 100.0)
    low = int(math.floor(idx))
    high = int(math.ceil(idx))
    if low == high:
        return values[low]
    weight = idx - low
    return values[low] * (1.0 - weight) + values[high] * weight


def fmt_float(value: float | None, digits: int = 3) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "NA"
    return f"{value:.{digits}f}"


def fmt_pct(num: int, den: int) -> str:
    if den == 0:
        return "NA"
    return f"{(100.0 * num / den):.2f}%"


def instance_id_from_path(path: Path) -> str:
    name = path.name
    suffix = ".traj.json"
    if name.endswith(suffix):
        return name[: -len(suffix)]
    if name.endswith(".json"):
        return name[:-5]
    return path.stem


def project_from_instance(instance_id: str) -> str:
    if "-" in instance_id:
        return instance_id.rsplit("-", 1)[0]
    return instance_id


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_cost_records(trajs_dir: Path) -> tuple[list[CostRecord], list[Path]]:
    records: list[CostRecord] = []
    files = sorted(trajs_dir.rglob("*.traj.json"))

    for path in files:
        instance_id = instance_id_from_path(path)
        instance_cost = None
        api_calls = None
        llm_api_calls = None

        try:
            payload = load_json(path)
            info = payload.get("info") if isinstance(payload, dict) else None
            if isinstance(info, dict):
                model_stats = info.get("model_stats")
                if isinstance(model_stats, dict):
                    instance_cost = safe_float(model_stats.get("instance_cost"))
                    api_calls = safe_float(model_stats.get("api_calls"))
                    llm_api_calls = safe_float(model_stats.get("llm_api_calls"))
            records.append(
                CostRecord(
                    instance_id=instance_id,
                    path=str(path),
                    parsed=True,
                    parse_error=None,
                    instance_cost=instance_cost,
                    api_calls=api_calls,
                    llm_api_calls=llm_api_calls,
                    project=project_from_instance(instance_id),
                )
            )
        except Exception as exc:  # pylint: disable=broad-except
            records.append(
                CostRecord(
                    instance_id=instance_id,
                    path=str(path),
                    parsed=False,
                    parse_error=f"{type(exc).__name__}: {exc}",
                    instance_cost=None,
                    api_calls=None,
                    llm_api_calls=None,
                    project=project_from_instance(instance_id),
                )
            )

    return records, files


def describe(values: list[float]) -> dict[str, float]:
    if not values:
        return {}
    vals = sorted(values)
    mean_val = statistics.mean(vals)
    std_val = statistics.pstdev(vals) if len(vals) > 1 else 0.0
    return {
        "n": float(len(vals)),
        "min": vals[0],
        "p25": quantile(vals, 25),
        "median": quantile(vals, 50),
        "p75": quantile(vals, 75),
        "p90": quantile(vals, 90),
        "p95": quantile(vals, 95),
        "p98": quantile(vals, 98),
        "p99": quantile(vals, 99),
        "max": vals[-1],
        "mean": mean_val,
        "std": std_val,
    }


def print_section(title: str) -> None:
    print()
    print("=" * 70)
    print(title)
    print("=" * 70)


def print_distribution_block(name: str, values: list[float]) -> None:
    stats = describe(values)
    if not stats:
        print(f"{name:<18} n=0")
        return
    print(
        f"{name:<18} "
        f"n={int(stats['n']):<4d} "
        f"mean={fmt_float(stats['mean'], 3):>8} "
        f"median={fmt_float(stats['median'], 3):>8} "
        f"p90={fmt_float(stats['p90'], 3):>8} "
        f"p95={fmt_float(stats['p95'], 3):>8} "
        f"p99={fmt_float(stats['p99'], 3):>8} "
        f"max={fmt_float(stats['max'], 3):>8}"
    )


def run_analysis(trajs_dir: Path) -> int:
    records, discovered_files = load_cost_records(trajs_dir)

    print_section("Cost Analysis (Trajectories Only)")
    print("Scope: Trajectory JSON files only. No preds, difficulty, or backtest.")
    print(f"Trajs directory: {trajs_dir}")

    # 1) Data quality
    print_section("1) Data Quality")
    parsed_ok = [r for r in records if r.parsed]
    parsed_fail = [r for r in records if not r.parsed]
    model_stats_missing = [
        r
        for r in parsed_ok
        if r.instance_cost is None and r.api_calls is None and r.llm_api_calls is None
    ]
    metric_complete = [
        r
        for r in parsed_ok
        if r.instance_cost is not None and r.api_calls is not None and r.llm_api_calls is not None
    ]

    print(f"Discovered .traj.json files: {len(discovered_files)}")
    print(f"Parsed successfully: {len(parsed_ok)} ({fmt_pct(len(parsed_ok), len(records))})")
    print(f"Parse failures: {len(parsed_fail)} ({fmt_pct(len(parsed_fail), len(records))})")
    print(
        "Missing model_stats (cost/api/llm all missing): "
        f"{len(model_stats_missing)} ({fmt_pct(len(model_stats_missing), len(parsed_ok))} of parsed)"
    )
    print(
        "Records with complete cost metrics: "
        f"{len(metric_complete)} ({fmt_pct(len(metric_complete), len(parsed_ok))} of parsed)"
    )

    if parsed_fail:
        print()
        print("Sample parse failures (up to 5):")
        for rec in parsed_fail[:5]:
            print(f"- {rec.instance_id}: {rec.parse_error}")

    # 2) Cost distribution
    all_cost = [r.instance_cost for r in metric_complete if r.instance_cost is not None]
    all_api = [r.api_calls for r in metric_complete if r.api_calls is not None]
    all_llm = [r.llm_api_calls for r in metric_complete if r.llm_api_calls is not None]
    all_overhead = [
        r.llm_api_calls - r.api_calls
        for r in metric_complete
        if r.api_calls is not None and r.llm_api_calls is not None
    ]
    all_overhead_ratio = [
        r.llm_api_calls / r.api_calls
        for r in metric_complete
        if r.api_calls is not None and r.llm_api_calls is not None and r.api_calls > 0
    ]

    print_section("2) Cost Distribution")
    print_distribution_block("instance_cost($)", all_cost)
    print_distribution_block("api_calls", all_api)
    print_distribution_block("llm_api_calls", all_llm)
    print_distribution_block("llm_overhead", all_overhead)
    print_distribution_block("llm/api ratio", all_overhead_ratio)

    # 3) Aggregate cost
    print_section("3) Aggregate Cost")
    total_cost = sum(all_cost) if all_cost else 0.0
    total_api = sum(all_api) if all_api else 0
    total_llm = sum(all_llm) if all_llm else 0
    n = len(metric_complete)
    print(f"Total instance cost: ${fmt_float(total_cost, 3)}")
    print(f"Total api_calls: {int(total_api)}")
    print(f"Total llm_api_calls: {int(total_llm)}")
    if n > 0:
        print(f"Mean cost per instance: ${fmt_float(total_cost / n, 3)}")

    # 4) By project
    print_section("4) Cost by Project")
    by_project: dict[str, list[CostRecord]] = defaultdict(list)
    for rec in metric_complete:
        by_project[rec.project or "unknown"].append(rec)

    project_rows = []
    for project, group in by_project.items():
        costs = [r.instance_cost for r in group if r.instance_cost is not None]
        project_rows.append(
            (
                project,
                len(group),
                sum(costs) if costs else 0.0,
                statistics.median(costs) if costs else float("nan"),
            )
        )

    for project, n, total, med in sorted(project_rows, key=lambda row: row[2], reverse=True)[:15]:
        print(
            f"- {project:<35} n={n:<4d} "
            f"total=${fmt_float(total, 3):>8} "
            f"median=${fmt_float(med, 3):>8}"
        )

    print()
    print("Analysis complete.")
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze cost from trajectory files only (no preds/difficulty/backtest)."
    )
    parser.add_argument(
        "--trajs-dir",
        type=Path,
        default=Path("trajs"),
        help="Path to trajectory folder (default: trajs).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    return run_analysis(trajs_dir=args.trajs_dir)


if __name__ == "__main__":
    raise SystemExit(main())
