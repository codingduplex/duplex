import argparse
import json
import math
import os

parser = argparse.ArgumentParser()
parser.add_argument(
    "--filter-binary",
    action="store_true",
    help="Read from gen_preds_local_filter_binary.json instead of gen_preds_local.json",
)
args = parser.parse_args()

PREDS_FILE = (
    "dashscope__qwen3-coder-plus.gen_preds_local_filter_binary.json"
    if args.filter_binary
    else "dashscope__qwen3-coder-plus.gen_preds_local.json"
)

with open(PREDS_FILE, "r") as f:
    data = json.load(f)

with open("all_results_temperature_09/per_instance_details.gen_preds_local.json", "r") as f:
# with open("all_results_temperature_09/dashscope__qwen3-coder-plus.gen_preds_local_once.json", "r") as f:
    data_old = json.load(f)

with open(os.path.expanduser("difficulty.json"), "r") as f:
    difficulty = json.load(f)

print(f"completed_ids count (new): {len(data['completed_ids'])}")

resolved = data['resolved_ids']

resolved_old = data_old['resolved_ids']

resolved_old = set(resolved_old) & set(data['completed_ids'])

print(f"resolved_ids count (new): {len(resolved)}")
print(f"resolved_ids count (old, filtered by new completed_ids): {len(resolved_old)}")
print('')

def percentile(sorted_values, p):
    if not sorted_values:
        return float("nan")
    if len(sorted_values) == 1:
        return sorted_values[0]
    idx = (len(sorted_values) - 1) * (p / 100.0)
    low = math.floor(idx)
    high = math.ceil(idx)
    if low == high:
        return sorted_values[low]
    weight = idx - low
    return sorted_values[low] * (1 - weight) + sorted_values[high] * weight


def format_group(title, instance_ids):
    records = []
    for instance_id in instance_ids:
        # Missing keys mean no agent solved the case, i.e. 0.0%.
        rate = float(difficulty.get(instance_id, 0.0))
        records.append((instance_id, rate))

    records.sort(key=lambda x: (-x[1], x[0]))

    details = " ".join(f"{instance_id}({rate:.1f}%)" for instance_id, rate in records)
    print(f"{title} ({len(records)}): {details}")

    values = sorted(rate for _, rate in records)
    if values:
        p25 = percentile(values, 25)
        p50 = percentile(values, 50)
        p75 = percentile(values, 75)
        mean = sum(values) / len(values)
        std = math.sqrt(sum((v - mean) ** 2 for v in values) / len(values))
        print(
            "stats: "
            f"min={values[0]:.2f}% "
            f"p25={p25:.2f}% "
            f"p50={p50:.2f}% "
            f"p75={p75:.2f}% "
            f"max={values[-1]:.2f}% "
            f"median={p50:.2f}% "
            f"mean={mean:.2f}% "
            f"std={std:.2f}%"
        )
    else:
        print("stats: min=NA p25=NA p50=NA p75=NA max=NA median=NA mean=NA std=NA")


new_only = set(resolved) - set(resolved_old)
old_only = set(resolved_old) - set(resolved)

format_group("new_only", new_only)
print()
format_group("old_only", old_only)
