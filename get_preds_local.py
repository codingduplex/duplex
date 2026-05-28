import os
import json

cases = os.listdir("./trajs")

lines = []

ok = 0
for case in cases:
    path = f"./trajs/{case}/{case}.traj.json"
    try:
        with open(path, "r") as f:
            raw = json.load(f)

        submission = raw["info"]["submission"]
        data = {
            "model_name_or_path": "dashscope/qwen3-coder-plus",
            "instance_id": case,
            "model_patch": submission
        }

        data = json.dumps(data)
        lines.append(data)

        ok += 1
    except Exception:
        pass

with open("gen_preds_local.jsonl", "w") as f:
    for line in lines:
        f.write(line + "\n")

print(f"Successfully generated predictions for {ok}/{len(cases)} cases.")
