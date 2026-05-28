#%%
import json
import os
import shutil

dir_name = "trajs"
tot = 0
no_patch_by_status = {}

for subdir in os.listdir(dir_name):
    # only check dirs
    case_dir = os.path.join(dir_name, subdir)
    if not os.path.isdir(case_dir):
        continue
    if "__" not in subdir:
        continue

    # only classify cases without patch file
    if os.path.exists(os.path.join(case_dir, f"{subdir}.patch")):
        continue

    tot += 1
    traj_path = os.path.join(case_dir, f"{subdir}.traj.json")
    try:
        with open(traj_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        info = data.get("info")
        if isinstance(info, dict) and "exit_status" in info:
            status = info["exit_status"]  # can be None
        else:
            status = "__missing_exit_status__"
    except Exception:
        status = "__json_read_error__"

    no_patch_by_status.setdefault(status, []).append(subdir)

print(no_patch_by_status)
print(tot)
for key in no_patch_by_status:
    print(key, len(no_patch_by_status[key]))

# Manually choose keys to delete
keys_to_delete = [
    # "__json_read_error__",
    # # # "__missing_exit_status__",
    # None,
    # 'UnknownError',
    # 'GlobalBudgetExceeded',
    # 'TerminatingException'
]

for key in keys_to_delete:
    for case in no_patch_by_status.get(key, []):
        case_dir = os.path.join(dir_name, case)
        if os.path.isdir(case_dir):
            shutil.rmtree(case_dir)
            print(f"{case} removed (status={key})")
