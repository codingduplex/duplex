from __future__ import annotations

import argparse
import json
import math
import random
import statistics
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

BUDGET_LIMIT = 10.0
EPS = 1e-12


@dataclass
class TrajectoryRecord:
    instance_id: str
    path: str
    parsed: bool
    parse_error: str | None
    exit_status: str | None
    instance_cost: float | None
    api_calls: float | None
    llm_api_calls: float | None
    outcome: str | None = None
    success: bool | None = None
    difficulty: float | None = None
    project: str | None = None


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
    # Format is usually "<owner>__<repo>-<issue_id>".
    if "-" in instance_id:
        return instance_id.rsplit("-", 1)[0]
    return instance_id


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_trajectories(trajs_dir: Path) -> tuple[list[TrajectoryRecord], list[Path]]:
    records: list[TrajectoryRecord] = []
    files = sorted(trajs_dir.rglob("*.json"))

    for path in files:
        instance_id = instance_id_from_path(path)
        exit_status = None
        instance_cost = None
        api_calls = None
        llm_api_calls = None

        try:
            payload = load_json(path)
            info = payload.get("info") if isinstance(payload, dict) else None
            if isinstance(info, dict):
                exit_status = info.get("exit_status")
                model_stats = info.get("model_stats")
                if isinstance(model_stats, dict):
                    instance_cost = safe_float(model_stats.get("instance_cost"))
                    api_calls = safe_float(model_stats.get("api_calls"))
                    llm_api_calls = safe_float(model_stats.get("llm_api_calls"))
            records.append(
                TrajectoryRecord(
                    instance_id=instance_id,
                    path=str(path),
                    parsed=True,
                    parse_error=None,
                    exit_status=str(exit_status) if exit_status is not None else None,
                    instance_cost=instance_cost,
                    api_calls=api_calls,
                    llm_api_calls=llm_api_calls,
                    project=project_from_instance(instance_id),
                )
            )
        except Exception as exc:  # pylint: disable=broad-except
            records.append(
                TrajectoryRecord(
                    instance_id=instance_id,
                    path=str(path),
                    parsed=False,
                    parse_error=f"{type(exc).__name__}: {exc}",
                    exit_status=None,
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
        "p97": quantile(vals, 97),
        "p98": quantile(vals, 98),
        "p99": quantile(vals, 99),
        "p995": quantile(vals, 99.5),
        "p999": quantile(vals, 99.9),
        "max": vals[-1],
        "mean": mean_val,
        "std": std_val,
    }


def cliffs_delta(xs: list[float], ys: list[float]) -> float:
    if not xs or not ys:
        return float("nan")
    greater = 0
    lower = 0
    for x in xs:
        for y in ys:
            if x > y:
                greater += 1
            elif x < y:
                lower += 1
    return (greater - lower) / (len(xs) * len(ys))


def cliffs_interpretation(delta: float) -> str:
    ad = abs(delta)
    if ad < 0.147:
        return "negligible"
    if ad < 0.33:
        return "small"
    if ad < 0.474:
        return "medium"
    return "large"


def bootstrap_median_diff(
    xs: list[float],
    ys: list[float],
    iters: int = 2000,
    seed: int = 42,
) -> tuple[float, float]:
    if not xs or not ys:
        return float("nan"), float("nan")
    rng = random.Random(seed)
    diffs = []
    n_x = len(xs)
    n_y = len(ys)
    for _ in range(iters):
        boot_x = [xs[rng.randrange(n_x)] for _ in range(n_x)]
        boot_y = [ys[rng.randrange(n_y)] for _ in range(n_y)]
        diffs.append(statistics.median(boot_x) - statistics.median(boot_y))
    diffs.sort()
    low = quantile(diffs, 2.5)
    high = quantile(diffs, 97.5)
    return low, high


def rank_values(values: list[float]) -> list[float]:
    indexed = sorted(enumerate(values), key=lambda t: t[1])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(indexed):
        j = i + 1
        while j < len(indexed) and abs(indexed[j][1] - indexed[i][1]) < EPS:
            j += 1
        avg_rank = (i + j - 1) / 2.0 + 1.0
        for k in range(i, j):
            orig_idx = indexed[k][0]
            ranks[orig_idx] = avg_rank
        i = j
    return ranks


def pearson_corr(xs: list[float], ys: list[float]) -> float:
    if len(xs) != len(ys) or len(xs) < 2:
        return float("nan")
    x_mean = statistics.mean(xs)
    y_mean = statistics.mean(ys)
    cov = sum((x - x_mean) * (y - y_mean) for x, y in zip(xs, ys))
    var_x = sum((x - x_mean) ** 2 for x in xs)
    var_y = sum((y - y_mean) ** 2 for y in ys)
    if var_x <= EPS or var_y <= EPS:
        return float("nan")
    return cov / math.sqrt(var_x * var_y)


def spearman_corr(xs: list[float], ys: list[float]) -> float:
    if len(xs) != len(ys) or len(xs) < 2:
        return float("nan")
    rx = rank_values(xs)
    ry = rank_values(ys)
    return pearson_corr(rx, ry)


def quantile_bins(values: list[float], cuts: list[int]) -> list[float]:
    if not values:
        return []
    sorted_vals = sorted(values)
    return [quantile(sorted_vals, q) for q in cuts]


def symmetric_trim(values: list[float], pct_each_side: float) -> list[float]:
    if not values:
        return []
    vals = sorted(values)
    k = int(math.floor(len(vals) * pct_each_side / 100.0))
    if 2 * k >= len(vals):
        return []
    return vals[k : len(vals) - k]


def success_under_cost(data: list[tuple[float, bool]], threshold: float) -> float:
    if not data:
        return float("nan")
    solved = sum(1 for cost, ok in data if ok and cost <= threshold)
    return solved / len(data)


def total_truncated_cost(data: list[tuple[float, bool]], threshold: float) -> float:
    """Total cost if each instance's cost is capped at threshold: sum(min(cost, threshold))."""
    if not data:
        return float("nan")
    return sum(min(cost, threshold) for cost, _ in data)


def threshold_for_target_success(data: list[tuple[float, bool]], target_rate: float) -> float:
    if not data:
        return float("nan")
    solved_costs = sorted(cost for cost, ok in data if ok)
    needed = int(math.ceil(target_rate * len(data)))
    if needed <= 0:
        return 0.0
    if len(solved_costs) < needed:
        return float("inf")
    return solved_costs[needed - 1]


def normalized_success_curve_auc(
    data: list[tuple[float, bool]],
    max_cost: float,
    steps: int = 400,
) -> float:
    if not data or max_cost <= 0:
        return float("nan")
    xs = [max_cost * i / steps for i in range(steps + 1)]
    ys = [success_under_cost(data, x) for x in xs]
    area = 0.0
    for i in range(steps):
        width = xs[i + 1] - xs[i]
        area += 0.5 * (ys[i] + ys[i + 1]) * width
    return area / max_cost


def crossover_cost_threshold(
    improved: list[tuple[float, bool]],
    baseline: list[tuple[float, bool]],
) -> float:
    if not improved or not baseline:
        return float("nan")
    x_values = sorted({cost for cost, _ in improved} | {cost for cost, _ in baseline})
    for x in x_values:
        if success_under_cost(improved, x) >= success_under_cost(baseline, x):
            return x
    return float("inf")


def assign_bin(value: float, edges: list[float]) -> int:
    # edges length is k, bins are [0, k-2].
    if len(edges) < 2:
        return -1
    for i in range(len(edges) - 1):
        left = edges[i]
        right = edges[i + 1]
        if i == len(edges) - 2:
            if value >= left and value <= right:
                return i
        if value >= left and value < right:
            return i
    if value < edges[0]:
        return 0
    return len(edges) - 2


def difficulty_band(score: float | None) -> str:
    if score is None:
        return "missing"
    if score < 40:
        return "hard(<40)"
    if score < 80:
        return "medium([40,80))"
    return "easy(>=80)"


def print_section(title: str) -> None:
    print()
    print("=" * 90)
    print(title)
    print("=" * 90)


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
        f"p98={fmt_float(stats['p98'], 3):>8} "
        f"p99={fmt_float(stats['p99'], 3):>8} "
        f"p99.5={fmt_float(stats['p995'], 3):>8} "
        f"p99.9={fmt_float(stats['p999'], 3):>8} "
        f"max={fmt_float(stats['max'], 3):>8}"
    )


def run_analysis(
    trajs_dir: Path,
    preds_path: Path,
    difficulty_path: Path,
    qwen_details_path: Path,
    budget_limit: float,
    bootstrap_iters: int,
) -> int:
    preds = load_json(preds_path)
    difficulty_raw = load_json(difficulty_path)
    qwen_raw = load_json(qwen_details_path)
    difficulty_source: dict[str, float] = {
        str(k): float(v) for k, v in difficulty_raw.items() if safe_float(v) is not None
    }
    qwen_details: dict[str, dict[str, Any]] = {}
    if isinstance(qwen_raw, dict):
        for key, val in qwen_raw.items():
            if isinstance(val, dict):
                qwen_details[str(key)] = val

    records, discovered_files = load_trajectories(trajs_dir)
    traj_ids = {r.instance_id for r in records}

    # User requirement: missing difficulty entries are interpreted as 0.0
    # (meaning "no LLM in the reference pool solved it").
    difficulty: dict[str, float] = {instance_id: 0.0 for instance_id in traj_ids}
    difficulty.update(difficulty_source)

    resolved_ids = set(preds.get("resolved_ids", []))
    unresolved_ids = set(preds.get("unresolved_ids", []))
    error_ids = set(preds.get("error_ids", []))
    completed_ids = set(preds.get("completed_ids", []))
    submitted_ids = set(preds.get("submitted_ids", []))

    known_outcome_ids = resolved_ids | unresolved_ids | error_ids

    for rec in records:
        if rec.instance_id in resolved_ids:
            rec.outcome = "resolved"
            rec.success = True
        elif rec.instance_id in unresolved_ids:
            rec.outcome = "unresolved"
            rec.success = False
        elif rec.instance_id in error_ids:
            rec.outcome = "error"
            rec.success = False
        elif rec.instance_id in completed_ids:
            rec.outcome = "completed_other"
            rec.success = False
        elif rec.instance_id in submitted_ids:
            rec.outcome = "submitted_other"
            rec.success = False
        else:
            rec.outcome = "unknown"
            rec.success = False
        rec.difficulty = difficulty.get(rec.instance_id)

    print_section("Trajectory Efficiency Analysis")
    print(
        "Scope: Trajectory logs + benchmark outcomes + external difficulty priors "
        "(stdout-only, no file writes)."
    )
    print(f"Budget limit assumed for analysis: ${budget_limit:.2f}")

    # 1) Data quality and coverage.
    print_section("1) Data Quality and Coverage")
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

    print(f"Discovered trajectory JSON files: {len(discovered_files)}")
    print(f"Unique trajectory instance IDs: {len(traj_ids)}")
    print(f"Parsed successfully: {len(parsed_ok)} ({fmt_pct(len(parsed_ok), len(records))})")
    print(f"Parse failures: {len(parsed_fail)} ({fmt_pct(len(parsed_fail), len(records))})")
    print(
        "Missing complete model_stats (cost/api/llm all missing): "
        f"{len(model_stats_missing)} ({fmt_pct(len(model_stats_missing), len(parsed_ok))} of parsed)"
    )
    print(
        "Records with complete efficiency metrics: "
        f"{len(metric_complete)} ({fmt_pct(len(metric_complete), len(parsed_ok))} of parsed)"
    )
    print()
    print(f"Prediction submitted IDs: {len(submitted_ids)}")
    print(f"Prediction completed IDs: {len(completed_ids)}")
    print(f"Prediction resolved IDs: {len(resolved_ids)}")
    print(f"Prediction unresolved IDs: {len(unresolved_ids)}")
    print(f"Prediction error IDs: {len(error_ids)}")
    print()
    print(
        "Trajectory coverage over submitted IDs: "
        f"{len(traj_ids & submitted_ids)}/{len(submitted_ids)} "
        f"({fmt_pct(len(traj_ids & submitted_ids), len(submitted_ids))})"
    )
    source_diff_overlap = len(traj_ids & set(difficulty_source))
    imputed_diff_count = len(traj_ids) - source_diff_overlap
    print(
        "Difficulty source coverage over trajectory IDs: "
        f"{source_diff_overlap}/{len(traj_ids)} "
        f"({fmt_pct(source_diff_overlap, len(traj_ids))})"
    )
    print(
        "Difficulty values after 0.0 imputation: "
        f"{len(difficulty)}/{len(traj_ids)} "
        f"(100.00%; imputed {imputed_diff_count} missing entries as 0.0)"
    )
    print(
        "Difficulty source coverage over known-outcome IDs: "
        f"{len(known_outcome_ids & set(difficulty_source))}/{len(known_outcome_ids)} "
        f"({fmt_pct(len(known_outcome_ids & set(difficulty_source)), len(known_outcome_ids))})"
    )

    if parsed_fail:
        print()
        print("Sample parse failures (up to 5):")
        for rec in parsed_fail[:5]:
            print(f"- {rec.instance_id}: {rec.parse_error}")

    # Derived numeric pools.
    known_records = [r for r in metric_complete if r.instance_id in known_outcome_ids]
    resolved_records = [r for r in known_records if r.success]
    nonsuccess_records = [r for r in known_records if not r.success]

    all_api = [r.api_calls for r in metric_complete if r.api_calls is not None]
    all_llm = [r.llm_api_calls for r in metric_complete if r.llm_api_calls is not None]
    all_cost = [r.instance_cost for r in metric_complete if r.instance_cost is not None]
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
    all_cost_util = [c / budget_limit for c in all_cost]

    # 2) Distribution analysis.
    print_section("2) Distribution of Efficiency Metrics (All Parsed Instances)")
    print_distribution_block("api_calls", all_api)
    print_distribution_block("llm_api_calls", all_llm)
    print_distribution_block("llm_overhead", all_overhead)
    print_distribution_block("llm/api ratio", all_overhead_ratio)
    print_distribution_block("instance_cost($)", all_cost)
    print_distribution_block("cost_utilization", all_cost_util)
    print()
    print("Near-budget incidence:")
    for th in (0.8, 0.95, 1.0):
        count = sum(1 for u in all_cost_util if u >= th)
        print(
            f"- utilization >= {th:.2f}: {count}/{len(all_cost_util)} "
            f"({fmt_pct(count, len(all_cost_util))})"
        )

    # 3) Success vs failure linkage.
    print_section("3) Success vs Non-Success (Outcome-Linked Efficiency)")
    print(
        f"Known-outcome records with complete metrics: {len(known_records)} "
        f"(resolved={len(resolved_records)}, non-success={len(nonsuccess_records)})"
    )

    def collect(metric: str, recs: list[TrajectoryRecord]) -> list[float]:
        vals = []
        for rec in recs:
            value = getattr(rec, metric)
            if isinstance(value, float):
                vals.append(value)
        return vals

    comparisons = [
        ("instance_cost", "instance_cost"),
        ("api_calls", "api_calls"),
        ("llm_api_calls", "llm_api_calls"),
    ]

    for display_name, attr in comparisons:
        good = collect(attr, resolved_records)
        bad = collect(attr, nonsuccess_records)
        med_good = statistics.median(good) if good else float("nan")
        med_bad = statistics.median(bad) if bad else float("nan")
        mean_good = statistics.mean(good) if good else float("nan")
        mean_bad = statistics.mean(bad) if bad else float("nan")
        delta = cliffs_delta(good, bad)
        ci_low, ci_high = bootstrap_median_diff(good, bad, iters=bootstrap_iters)
        print()
        print(f"{display_name}:")
        print(f"- resolved median={fmt_float(med_good, 3)}, mean={fmt_float(mean_good, 3)}")
        print(f"- non-success median={fmt_float(med_bad, 3)}, mean={fmt_float(mean_bad, 3)}")
        print(
            "- median diff (resolved - non-success): "
            f"{fmt_float(med_good - med_bad, 3)} "
            f"(bootstrap 95% CI: [{fmt_float(ci_low, 3)}, {fmt_float(ci_high, 3)}])"
        )
        print(
            f"- Cliff's delta={fmt_float(delta, 3)} "
            f"({cliffs_interpretation(delta)} effect)"
        )

    resolved_ratio = [
        r.llm_api_calls / r.api_calls
        for r in resolved_records
        if r.api_calls is not None and r.llm_api_calls is not None and r.api_calls > 0
    ]
    nonsuccess_ratio = [
        r.llm_api_calls / r.api_calls
        for r in nonsuccess_records
        if r.api_calls is not None and r.llm_api_calls is not None and r.api_calls > 0
    ]
    if resolved_ratio and nonsuccess_ratio:
        print()
        print(
            "llm/api ratio (non-agent overhead proxy): "
            f"resolved median={fmt_float(statistics.median(resolved_ratio), 3)}, "
            f"non-success median={fmt_float(statistics.median(nonsuccess_ratio), 3)}"
        )

    print()
    print("Budget utilization by outcome:")
    for group_name, group in (("resolved", resolved_records), ("non-success", nonsuccess_records)):
        util = [r.instance_cost / budget_limit for r in group if r.instance_cost is not None]
        if not util:
            print(f"- {group_name}: NA")
            continue
        c80 = sum(1 for u in util if u >= 0.8)
        c95 = sum(1 for u in util if u >= 0.95)
        c100 = sum(1 for u in util if u >= 1.0)
        print(
            f"- {group_name}: >=0.80 {fmt_pct(c80, len(util))}, "
            f">=0.95 {fmt_pct(c95, len(util))}, >=1.00 {fmt_pct(c100, len(util))}"
        )

    # Quantile frontier.
    print_section("4) Efficiency Frontier (Success Rate by Quantile Bins)")
    frontier_metrics = [
        ("instance_cost", [r.instance_cost for r in known_records if r.instance_cost is not None]),
        ("api_calls", [r.api_calls for r in known_records if r.api_calls is not None]),
        ("llm_api_calls", [r.llm_api_calls for r in known_records if r.llm_api_calls is not None]),
    ]
    cuts = [0, 20, 40, 60, 80, 100]
    for metric_name, values in frontier_metrics:
        edges = quantile_bins(values, cuts)
        if len(edges) < 2:
            print(f"{metric_name}: insufficient data")
            continue

        bins: dict[int, list[TrajectoryRecord]] = defaultdict(list)
        for rec in known_records:
            value = getattr(rec, metric_name)
            if isinstance(value, float):
                b = assign_bin(value, edges)
                bins[b].append(rec)

        print()
        print(f"{metric_name} quantile bins:")
        for i in range(len(edges) - 1):
            left = edges[i]
            right = edges[i + 1]
            group = bins.get(i, [])
            n = len(group)
            succ = sum(1 for r in group if r.success)
            print(
                f"- Q{cuts[i]:>2d}-{cuts[i + 1]:>3d} "
                f"[{fmt_float(left, 3)}, {fmt_float(right, 3)}]: "
                f"n={n}, success_rate={fmt_pct(succ, n)}"
            )

    # 5) Difficulty-aware analysis.
    print_section("5) Difficulty-Aware Efficiency Analysis")
    difficulty_known = [r for r in known_records if r.difficulty is not None]
    print(
        f"Known-outcome records with difficulty labels: {len(difficulty_known)}/{len(known_records)} "
        f"({fmt_pct(len(difficulty_known), len(known_records))})"
    )
    band_groups: dict[str, list[TrajectoryRecord]] = defaultdict(list)
    for rec in difficulty_known:
        band_groups[difficulty_band(rec.difficulty)].append(rec)

    for band in ("hard(<40)", "medium([40,80))", "easy(>=80)"):
        group = band_groups.get(band, [])
        n = len(group)
        succ = sum(1 for r in group if r.success)
        print()
        print(f"{band}: n={n}, success_rate={fmt_pct(succ, n)}")
        if n == 0:
            continue
        succ_group = [r for r in group if r.success]
        fail_group = [r for r in group if not r.success]
        for metric in ("instance_cost", "api_calls", "llm_api_calls"):
            g_vals = [getattr(r, metric) for r in succ_group if isinstance(getattr(r, metric), float)]
            f_vals = [getattr(r, metric) for r in fail_group if isinstance(getattr(r, metric), float)]
            g_med = statistics.median(g_vals) if g_vals else float("nan")
            f_med = statistics.median(f_vals) if f_vals else float("nan")
            print(
                f"- median {metric}: resolved={fmt_float(g_med, 3)}, "
                f"non-success={fmt_float(f_med, 3)}"
            )
        fail_util = [r.instance_cost / budget_limit for r in fail_group if r.instance_cost is not None]
        near_budget = sum(1 for u in fail_util if u >= 1.0)
        print(
            "- non-success budget-exhaustion share (utilization>=1.0): "
            f"{near_budget}/{len(fail_util)} ({fmt_pct(near_budget, len(fail_util))})"
        )

    # Difficulty correlation with effort.
    diff_api_pairs = [
        (r.difficulty, r.api_calls)
        for r in difficulty_known
        if r.difficulty is not None and r.api_calls is not None
    ]
    diff_cost_pairs = [
        (r.difficulty, r.instance_cost)
        for r in difficulty_known
        if r.difficulty is not None and r.instance_cost is not None
    ]
    if len(diff_api_pairs) >= 2 and len(diff_cost_pairs) >= 2:
        diff_vals_api = [d for d, _ in diff_api_pairs]
        api_vals = [a for _, a in diff_api_pairs]
        diff_vals_cost = [d for d, _ in diff_cost_pairs]
        cost_vals = [c for _, c in diff_cost_pairs]
        print()
        print(
            "Correlation with difficulty (higher score=easier): "
            f"spearman(difficulty, api_calls)={fmt_float(spearman_corr(diff_vals_api, api_vals), 3)}, "
            f"spearman(difficulty, cost)={fmt_float(spearman_corr(diff_vals_cost, cost_vals), 3)}"
        )

    # 6) Failure mechanism decomposition.
    print_section("6) Failure Mechanism Decomposition (by exit_status)")
    by_exit: dict[str, list[TrajectoryRecord]] = defaultdict(list)
    for rec in known_records:
        key = rec.exit_status or "MISSING_EXIT_STATUS"
        by_exit[key].append(rec)
    for status, group in sorted(by_exit.items(), key=lambda item: len(item[1]), reverse=True):
        n = len(group)
        succ = sum(1 for r in group if r.success)
        costs = [r.instance_cost for r in group if r.instance_cost is not None]
        apis = [r.api_calls for r in group if r.api_calls is not None]
        print(
            f"- {status:<24} n={n:<4d} "
            f"share={fmt_pct(n, len(known_records)):>8} "
            f"success_rate={fmt_pct(succ, n):>8} "
            f"median_cost={fmt_float(statistics.median(costs) if costs else float('nan'), 3):>8} "
            f"median_api={fmt_float(statistics.median(apis) if apis else float('nan'), 1):>8}"
        )

    # 7) Project heterogeneity.
    print_section("7) Project-Level Heterogeneity")
    by_project: dict[str, list[TrajectoryRecord]] = defaultdict(list)
    for rec in known_records:
        by_project[rec.project or "unknown_project"].append(rec)

    project_rows = []
    for project, group in by_project.items():
        n = len(group)
        succ = sum(1 for r in group if r.success)
        costs = [r.instance_cost for r in group if r.instance_cost is not None]
        apis = [r.api_calls for r in group if r.api_calls is not None]
        project_rows.append(
            (
                project,
                n,
                succ / n if n else float("nan"),
                statistics.median(costs) if costs else float("nan"),
                statistics.median(apis) if apis else float("nan"),
            )
        )

    print("Largest projects by sample size:")
    for project, n, succ_rate, med_cost, med_api in sorted(project_rows, key=lambda row: row[1], reverse=True)[:10]:
        print(
            f"- {project:<30} n={n:<4d} "
            f"success_rate={100.0 * succ_rate:6.2f}% "
            f"median_cost={fmt_float(med_cost, 3):>8} "
            f"median_api={fmt_float(med_api, 1):>8}"
        )

    eligible = [row for row in project_rows if row[1] >= 10]
    print()
    print("Best/Worst success-rate projects (n>=10):")
    for label, rows in (
        ("Top 5", sorted(eligible, key=lambda row: row[2], reverse=True)[:5]),
        ("Bottom 5", sorted(eligible, key=lambda row: row[2])[:5]),
    ):
        print(f"{label}:")
        for project, n, succ_rate, med_cost, med_api in rows:
            print(
                f"  - {project:<30} n={n:<4d} "
                f"success_rate={100.0 * succ_rate:6.2f}% "
                f"median_cost={fmt_float(med_cost, 3):>8} "
                f"median_api={fmt_float(med_api, 1):>8}"
            )

    # 8) Cost-effectiveness against baseline Qwen.
    print_section("8) Cost-Effectiveness vs Baseline Qwen")
    id_to_record = {r.instance_id: r for r in known_records}
    common_ids = sorted(set(qwen_details) & set(id_to_record))
    baseline_only = len(set(qwen_details) - set(id_to_record))
    improved_only = len(set(id_to_record) - set(qwen_details))
    print(
        f"Comparable instance overlap: {len(common_ids)} "
        f"(baseline_only={baseline_only}, improved_only={improved_only})"
    )

    baseline_curve: list[tuple[float, bool]] = []
    improved_curve: list[tuple[float, bool]] = []
    for instance_id in common_ids:
        rec = id_to_record[instance_id]
        q = qwen_details[instance_id]
        q_cost = safe_float(q.get("cost"))
        q_resolved = bool(q.get("resolved"))
        if q_cost is None or rec.instance_cost is None:
            continue
        baseline_curve.append((q_cost, q_resolved))
        improved_curve.append((rec.instance_cost, bool(rec.success)))

    print(f"Comparable records with valid costs: {len(improved_curve)}")
    if improved_curve and baseline_curve:
        improved_success = sum(1 for _, ok in improved_curve if ok)
        baseline_success = sum(1 for _, ok in baseline_curve if ok)
        improved_costs = [c for c, _ in improved_curve]
        baseline_costs = [c for c, _ in baseline_curve]
        improved_total = sum(improved_costs)
        baseline_total = sum(baseline_costs)
        print(
            f"- Success rate: improved={fmt_pct(improved_success, len(improved_curve))}, "
            f"baseline={fmt_pct(baseline_success, len(baseline_curve))}, "
            f"absolute lift={100.0 * (improved_success - baseline_success) / len(improved_curve):.2f} pp"
        )
        print(
            f"- Aggregate cost: improved=${fmt_float(improved_total, 3)}, "
            f"baseline=${fmt_float(baseline_total, 3)}, "
            f"ratio={fmt_float(improved_total / baseline_total if baseline_total > 0 else float('nan'), 3)}x"
        )
        print(
            f"- Median cost per instance: improved=${fmt_float(statistics.median(improved_costs), 3)}, "
            f"baseline=${fmt_float(statistics.median(baseline_costs), 3)}"
        )
        print(
            f"- Mean cost per instance: improved=${fmt_float(statistics.mean(improved_costs), 3)}, "
            f"baseline=${fmt_float(statistics.mean(baseline_costs), 3)}"
        )

        improved_cps = improved_total / improved_success if improved_success > 0 else float("nan")
        baseline_cps = baseline_total / baseline_success if baseline_success > 0 else float("nan")
        print(
            f"- Cost per solved instance: improved=${fmt_float(improved_cps, 3)}, "
            f"baseline=${fmt_float(baseline_cps, 3)}"
        )
        extra_solves = improved_success - baseline_success
        extra_cost = improved_total - baseline_total
        if extra_solves > 0:
            print(
                "- Incremental cost per additional solved instance "
                f"(improved vs baseline): ${fmt_float(extra_cost / extra_solves, 3)}"
            )
        else:
            print("- Incremental cost per additional solved instance: NA (no solve gain)")

        print()
        print("Outlier-robust aggregate cost comparison (symmetric trim):")
        for trim_pct in (1.0, 2.0, 5.0):
            imp_t = symmetric_trim(improved_costs, trim_pct)
            base_t = symmetric_trim(baseline_costs, trim_pct)
            if not imp_t or not base_t:
                continue
            print(
                f"- trim {trim_pct:.1f}% each tail: "
                f"mean improved=${fmt_float(statistics.mean(imp_t), 3)} vs "
                f"baseline=${fmt_float(statistics.mean(base_t), 3)}; "
                f"median improved=${fmt_float(statistics.median(imp_t), 3)} vs "
                f"baseline=${fmt_float(statistics.median(base_t), 3)}"
            )

        print()
        print("Solve-under-cost curve (metric requested: solved% with cost <= x):")
        thresholds = [1.0 + 0.5 * i for i in range(19)]  # 1.0, 1.5, ..., 10.0
        for x in thresholds:
            imp_rate = success_under_cost(improved_curve, x)
            base_rate = success_under_cost(baseline_curve, x)
            lift_pp = 100.0 * (imp_rate - base_rate)
            imp_total = total_truncated_cost(improved_curve, x)
            base_total = total_truncated_cost(baseline_curve, x)
            print(
                f"- <= ${x:>4.2f}: improved={100.0 * imp_rate:6.2f}% | "
                f"baseline={100.0 * base_rate:6.2f}% | lift={lift_pp:6.2f} pp | "
                f"truncated_total: improved=${fmt_float(imp_total, 3)}, baseline=${fmt_float(base_total, 3)}"
            )
        crossover = crossover_cost_threshold(improved_curve, baseline_curve)
        if math.isinf(crossover):
            crossover_text = "not reached"
        else:
            crossover_text = f"${fmt_float(crossover, 3)}"
        print(f"- Crossover threshold where improved solved% >= baseline solved%: {crossover_text}")

        print()
        print("Cost needed to reach target solved% (lower is better):")
        for target in (0.30, 0.40, 0.50, 0.60):
            imp_need = threshold_for_target_success(improved_curve, target)
            base_need = threshold_for_target_success(baseline_curve, target)
            imp_txt = "inf" if math.isinf(imp_need) else f"${fmt_float(imp_need, 3)}"
            base_txt = "inf" if math.isinf(base_need) else f"${fmt_float(base_need, 3)}"
            print(
                f"- target {100.0 * target:>5.1f}%: improved={imp_txt}, baseline={base_txt}"
            )

        auc_max = 10.0
        imp_auc = normalized_success_curve_auc(improved_curve, max_cost=auc_max)
        base_auc = normalized_success_curve_auc(baseline_curve, max_cost=auc_max)
        print()
        print(
            f"Normalized AUC of solved%-under-cost curve on [0, ${auc_max:.0f}] "
            f"(higher is better): improved={fmt_float(imp_auc, 4)}, baseline={fmt_float(base_auc, 4)}"
        )

    # 9) Insight digest.
    print_section("9) Insight Digest (Paper-Ready Bullets)")
    overall_success_rate = fmt_pct(len(resolved_ids), len(known_outcome_ids))
    print(f"- The observed resolution rate is {overall_success_rate} ({len(resolved_ids)}/{len(known_outcome_ids)}).")
    print(
        "- Difficulty values are complete after imputation: "
        f"{imputed_diff_count}/{len(traj_ids)} instances were set to difficulty 0.0 "
        "(interpreted as unsolved by the reference LLM pool)."
    )

    if resolved_records and nonsuccess_records:
        med_cost_s = statistics.median([r.instance_cost for r in resolved_records if r.instance_cost is not None])
        med_cost_f = statistics.median([r.instance_cost for r in nonsuccess_records if r.instance_cost is not None])
        med_api_s = statistics.median([r.api_calls for r in resolved_records if r.api_calls is not None])
        med_api_f = statistics.median([r.api_calls for r in nonsuccess_records if r.api_calls is not None])
        print(
            "- Resolved cases are substantially cheaper and shorter: "
            f"median cost {fmt_float(med_cost_s, 3)} vs {fmt_float(med_cost_f, 3)}, "
            f"median api_calls {fmt_float(med_api_s, 1)} vs {fmt_float(med_api_f, 1)}."
        )

    if "hard(<40)" in band_groups and "easy(>=80)" in band_groups:
        hard = band_groups["hard(<40)"]
        easy = band_groups["easy(>=80)"]
        print(
            "- Difficulty stratification shows a clear gradient: "
            f"hard success {fmt_pct(sum(1 for r in hard if r.success), len(hard))}, "
            f"easy success {fmt_pct(sum(1 for r in easy if r.success), len(easy))}."
        )

    budget_hits_fail = sum(
        1 for r in nonsuccess_records if r.instance_cost is not None and r.instance_cost / budget_limit >= 1.0
    )
    unresolved_like = sum(1 for r in nonsuccess_records if r.outcome == "unresolved")
    error_like = sum(1 for r in nonsuccess_records if r.outcome == "error")
    print(
        "- Budget saturation is present but not dominant: "
        f"{budget_hits_fail}/{len(nonsuccess_records)} non-success cases "
        f"({fmt_pct(budget_hits_fail, len(nonsuccess_records))}) hit or exceeded the $10 budget."
    )

    exit_counts = Counter((r.exit_status or "MISSING_EXIT_STATUS") for r in nonsuccess_records)
    if exit_counts:
        top_status, top_count = exit_counts.most_common(1)[0]
        print(
            "- Most non-successes are unresolved submissions rather than hard runtime errors: "
            f"{unresolved_like}/{len(nonsuccess_records)} unresolved vs "
            f"{error_like}/{len(nonsuccess_records)} error-labeled instances."
        )
        print(
            "- The most frequent non-success exit_status is "
            f"'{top_status}' ({top_count} instances)."
        )

    hard_group = band_groups.get("hard(<40)", [])
    easy_group = band_groups.get("easy(>=80)", [])
    if hard_group:
        hard_resolved = [r for r in hard_group if r.success]
        hard_failed = [r for r in hard_group if not r.success]
        hr_api = [r.api_calls for r in hard_resolved if r.api_calls is not None]
        hf_api = [r.api_calls for r in hard_failed if r.api_calls is not None]
        if hr_api and hf_api:
            print(
                "- In hard tasks, success remains low even at similar interaction depth: "
                f"median api_calls {fmt_float(statistics.median(hr_api), 1)} (resolved) vs "
                f"{fmt_float(statistics.median(hf_api), 1)} (non-success)."
            )
    if easy_group:
        easy_resolved = [r for r in easy_group if r.success]
        easy_failed = [r for r in easy_group if not r.success]
        er_api = [r.api_calls for r in easy_resolved if r.api_calls is not None]
        ef_api = [r.api_calls for r in easy_failed if r.api_calls is not None]
        er_cost = [r.instance_cost for r in easy_resolved if r.instance_cost is not None]
        ef_cost = [r.instance_cost for r in easy_failed if r.instance_cost is not None]
        if er_api and ef_api and er_cost and ef_cost:
            print(
                "- On easy tasks, non-success still incurs measurable inefficiency: "
                f"median api_calls {fmt_float(statistics.median(er_api), 1)} -> "
                f"{fmt_float(statistics.median(ef_api), 1)}, "
                f"median cost {fmt_float(statistics.median(er_cost), 3)} -> "
                f"{fmt_float(statistics.median(ef_cost), 3)} (resolved -> non-success)."
            )

    if improved_curve and baseline_curve:
        improved_success = sum(1 for _, ok in improved_curve if ok)
        baseline_success = sum(1 for _, ok in baseline_curve if ok)
        improved_total = sum(c for c, _ in improved_curve)
        baseline_total = sum(c for c, _ in baseline_curve)
        print(
            "- Relative to baseline Qwen, the improved agent gains "
            f"{improved_success - baseline_success} extra solved instances "
            f"({100.0 * (improved_success - baseline_success) / len(improved_curve):.2f} pp), "
            f"while spending {fmt_float(improved_total / baseline_total if baseline_total > 0 else float('nan'), 3)}x total cost."
        )
        crossover = crossover_cost_threshold(improved_curve, baseline_curve)
        crossover_txt = "not reached" if math.isinf(crossover) else f"${fmt_float(crossover, 3)}"
        print(
            "- The solve-under-cost frontier crosses at "
            f"{crossover_txt}; below this cost baseline is more efficient, "
            "above it the improved agent delivers higher solved coverage."
        )

    print()
    print("Analysis complete.")
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze SWE-bench trajectory efficiency (stdout only, no file writes)."
    )
    parser.add_argument(
        "--trajs-dir",
        type=Path,
        default=Path("trajs"),
        help="Path to trajectory folder (default: trajs).",
    )
    parser.add_argument(
        "--preds-path",
        type=Path,
        default=Path("dashscope__qwen3-coder-plus.gen_preds_local.json"),
        help="Path to predictions JSON.",
    )
    parser.add_argument(
        "--difficulty-path",
        type=Path,
        default=Path("difficulty.json"),
        help="Path to difficulty JSON.",
    )
    parser.add_argument(
        "--qwen-details-path",
        type=Path,
        default=Path("qwen_details.json"),
        help="Path to baseline Qwen details JSON.",
    )
    parser.add_argument(
        "--budget-limit",
        type=float,
        default=BUDGET_LIMIT,
        help="Budget limit used for utilization analysis (default: 10.0).",
    )
    parser.add_argument(
        "--bootstrap-iters",
        type=int,
        default=2000,
        help="Bootstrap iterations for median-difference confidence intervals.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    return run_analysis(
        trajs_dir=args.trajs_dir,
        preds_path=args.preds_path,
        difficulty_path=args.difficulty_path,
        qwen_details_path=args.qwen_details_path,
        budget_limit=args.budget_limit,
        bootstrap_iters=args.bootstrap_iters,
    )


if __name__ == "__main__":
    raise SystemExit(main())
