import os
import json

cases = os.listdir("./trajs")

full = {}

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

        full[case] = data
        ok += 1
    except Exception:
        pass

with open("gen_preds.json", "w") as f:
    json.dump(full, f)

print(f"Successfully generated predictions for {ok}/{len(cases)} cases.")