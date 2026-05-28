import json
import os
import sys
import random
import traceback
from pathlib import Path

from datasets import load_dataset
from minisweagent.run.extra.swebench import get_sb_environment

from config import meta_agent_config
from agent import MyAgent
from model_runtime import build_litellm_model_from_active_config
from phases.single_stage_merged import SingleStageMerged, SingleStageMergedConfig
from phases.stage1_repro import Stage1Repro, Stage1ReproConfig
from phases.stage1_repro_reasoning import Stage1ReproReasoning, Stage1ReproReasoningConfig
from phases.stage1_repro_no_modify import Stage1ReproNoModify, Stage1ReproNoModifyConfig
from phases.stage2_fix import Stage2Fix, Stage2FixConfig
from phases.stage2_fix_reasoning import Stage2FixReasoning, Stage2FixReasoningConfig
from phases.stage2_fix_no_modify import Stage2FixNoModify, Stage2FixNoModifyConfig
from phases.stage3_cleanup import Stage3Cleanup, Stage3CleanupConfig
from phases.stage3_cleanup_reasoning import Stage3CleanupReasoning, Stage3CleanupReasoningConfig
from phases.stage3_cleanup_no_modify import Stage3CleanupNoModify, Stage3CleanupNoModifyConfig
from subagents.format_judge import FormatJudge
from subagents.backoff_loader import load_backoff_config
from subagents.global_budget import BudgetedModelProxy, configure_global_budget
from trajectory_writer import TrajectoryWriter

_ROOT = Path(__file__).resolve().parent

VALID_KEYS_ENV = "ARGUE_AGENT_VALID_KEYS"
_VALID_MODES = ("standard", "no_modify_agent", "no_multi_stages")


def _normalize_keys(raw_keys) -> list[str]:
    if not isinstance(raw_keys, list):
        return []
    return [str(k).strip() for k in raw_keys if str(k).strip()]


def _load_valid_keys_from_env() -> list[str] | None:
    raw = os.getenv(VALID_KEYS_ENV, "").strip()
    if not raw:
        return None
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        print(f"[WARN] {VALID_KEYS_ENV} is invalid JSON. Ignore key filter.")
        return None
    return _normalize_keys(parsed)


def build_phases_by_mode(
    mode: str,
    *,
    use_reasoning_standard_prompts: bool = False,
) -> list[tuple[type, type]]:
    if mode == "standard":
        if use_reasoning_standard_prompts:
            return [
                (Stage1ReproReasoning, Stage1ReproReasoningConfig),
                (Stage2FixReasoning, Stage2FixReasoningConfig),
                (Stage3CleanupReasoning, Stage3CleanupReasoningConfig),
            ]
        return [
            (Stage1Repro, Stage1ReproConfig),
            (Stage2Fix, Stage2FixConfig),
            (Stage3Cleanup, Stage3CleanupConfig),
        ]
    if mode == "no_modify_agent":
        return [
            (Stage1ReproNoModify, Stage1ReproNoModifyConfig),
            (Stage2FixNoModify, Stage2FixNoModifyConfig),
            (Stage3CleanupNoModify, Stage3CleanupNoModifyConfig),
        ]
    if mode == "no_multi_stages":
        return [(SingleStageMerged, SingleStageMergedConfig)]
    valid = ", ".join(_VALID_MODES)
    raise ValueError(f"meta_agent_config['agent']['mode'] must be one of: {valid}")


def run_swebench_single(case_id: str, dataset_path: str):
    dataset = load_dataset("parquet", data_files=dataset_path)
    dataset_split = dataset["train"]

    instances = {}
    dataset_list = list(dataset_split)
    for item in dataset_list:
        item_dict = dict(item)
        instances[item_dict["instance_id"]] = item_dict

    instance = instances[case_id]

    print("Starting agent")

    env = get_sb_environment(meta_agent_config, instance)

    valid_keys = _load_valid_keys_from_env()
    all_model_keys = _normalize_keys((meta_agent_config.get("model_lb") or {}).get("keys"))
    if valid_keys is None:
        model_keys = all_model_keys
    else:
        valid_key_set = set(valid_keys)
        model_keys = [key for key in all_model_keys if key in valid_key_set]

    if not model_keys:
        raise RuntimeError("No valid API keys available for model_lb.")

    selected_model_key = random.choice(model_keys)
    agent_cfg = meta_agent_config.get("agent") or {}
    if not isinstance(agent_cfg, dict):
        raise ValueError("meta_agent_config['agent'] must be a mapping")
    mode = str(agent_cfg.get("mode", "standard")).strip() or "standard"
    use_reasoning_standard_prompts = bool(agent_cfg.get("use_reasoning_standard_prompts", False))
    phases = build_phases_by_mode(
        mode,
        use_reasoning_standard_prompts=use_reasoning_standard_prompts,
    )
    configure_global_budget(
        step_limit=int(agent_cfg.get("step_limit", 0)),
        cost_limit=float(agent_cfg.get("cost_limit", 0.0)),
    )
    format_inner_model = build_litellm_model_from_active_config(
        meta_agent_config,
        selected_model_key,
    )
    format_model = BudgetedModelProxy(
        format_inner_model,
        component="format_judge",
        count_towards_step=False,
    )
    format_judge = FormatJudge(model=format_model)
    backoff_config = load_backoff_config(_ROOT / "configs" / "backoff.yaml")

    agent = MyAgent(
        case_id,
        meta_agent_config,
        model_api_key=selected_model_key,
        env=env,
        phases=phases,
        format_judge=format_judge,
        backoff_config=backoff_config,
        traj_writer=TrajectoryWriter(
            Path(f"trajs/{case_id}/{case_id}.traj.json"),
            static_top_level={"instance_id": case_id},
        ),
    )
    task = instance["problem_statement"]
    exit_status = "UnknownError"
    result = "Unknown run state."
    try:
        exit_status, result = agent.run(task)
    except Exception as e:
        exit_status = type(e).__name__
        result = (
            f"{type(e).__name__}: {e}\n"
            f"{traceback.format_exc()}"
        )
        raise
    finally:
        # Final flush with exit_status/result (incremental flushes already happened during the run).
        if agent.traj_writer is not None:
            agent.traj_writer.flush(agent, exit_status=exit_status, result=result)


if __name__ == "__main__":
    params = sys.argv
    case_id = params[2]
    dataset_path = params[1]

    run_swebench_single(case_id, dataset_path)
