#!/usr/bin/env python3
"""WhiteMagic Environmental GRPO Launcher & Strict Schema Validator for Halo (Apache-2.0).

Registers `whitemagic_secure_swe` (`WhiteMagicSecureCodeEnvironment`) in Halo's environment registry
before invoking `scripts/training/grpo/environmental.py` or running offline schema validation.

Usage:
    # Offline strict validation on CPU or GPU (validates YAML against real Halo dataclasses + env build):
    python3 launch_whitemagic_grpo.py --validate-config gemma4_26b_a4b_whitemagic_grpo.yaml

    # Real distributed training inside Halo container:
    CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --nproc_per_node=4 launch_whitemagic_grpo.py \
        gemma4_26b_a4b_whitemagic_grpo.yaml
"""

from __future__ import annotations

import argparse
import dataclasses
import importlib.util
import json
import runpy
import sys
from pathlib import Path
from typing import Any

import yaml

from halo_cpu_loader import ensure_halo_importable

# Legacy single-turn `grpo/online` keys forbidden in `scripts/training/grpo/environmental.py`.
FORBIDDEN_ONLINE_GRPO_KEYS: frozenset[str] = frozenset(
    {
        "use_vllm",
        "vllm_mode",
        "vllm_server_host",
        "vllm_server_port",
        "max_completion_length",
        "temperature",
    }
)

# `trl.ModelConfig` + `trl.GRPOConfig` fields admitted alongside `transformers.TrainingArguments`
# when running offline schema validation without `trl` installed.
TRL_ENVIRONMENTAL_GRPO_FIELDS: frozenset[str] = frozenset(
    {
        # trl.ModelConfig
        "model_name_or_path",
        "model_revision",
        "attn_implementation",
        "dtype",
        "torch_dtype",
        "trust_remote_code",
        "load_in_4bit",
        "load_in_8bit",
        "use_peft",
        "lora_r",
        "lora_alpha",
        "lora_dropout",
        "lora_target_modules",
        "lora_modules_to_save",
        "lora_task_type",
        "use_rslora",
        # trl.GRPOConfig fields outside transformers.TrainingArguments
        "beta",
        "epsilon",
        "epsilon_high",
        "loss_type",
        "num_generations",
        "num_generations_eval",
        "num_iterations",
        "scale_rewards",
        "top_entropy_quantile",
        "mask_truncated_completions",
        "steps_per_generation",
        "disable_dropout",
        "log_completions",
        "num_completions_to_print",
        "save_completions",
    }
)


def _dataclass_init_fields(cls: type) -> dict[str, dataclasses.Field[Any]]:
    return {f.name: f for f in dataclasses.fields(cls) if f.init}


def _build_dataclass(cls: type, values: dict[str, Any]) -> Any:
    allowed = _dataclass_init_fields(cls)
    kwargs = {k: v for k, v in values.items() if k in allowed}
    return cls(**kwargs)


def validate_yaml_config(yaml_path: str | Path, *, halo_repo: Path | str | None = None) -> dict[str, Any]:
    """Validate an Environmental GRPO YAML strictly against real Halo v1.3+ dataclasses & registry."""
    repo = ensure_halo_importable(halo_repo)
    import transformers
    from halo.configs.grpo_environmental import (
        AsyncRolloutConfig,
        EnvironmentConfig,
        EnvironmentalGRPOScriptArguments,
    )
    from halo.configs.parallelism_arguments import ParallelismArguments
    from halo.configs.script_arguments import ModelArguments
    from halo.environments.registry import build_environment, get_registered_environments
    from whitemagic_secure_code_env import register_whitemagic_environments

    path = Path(yaml_path).resolve()
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: expected YAML mapping, got {type(raw).__name__}")

    bad_online = sorted(k for k in raw if k in FORBIDDEN_ONLINE_GRPO_KEYS)
    if bad_online:
        raise ValueError(
            f"{path}: contains single-turn grpo/online keys {bad_online} incompatible with environmental GRPO"
        )

    halo_dataclasses = (
        EnvironmentalGRPOScriptArguments,
        EnvironmentConfig,
        AsyncRolloutConfig,
        ModelArguments,
        ParallelismArguments,
    )
    known_keys: set[str] = set(TRL_ENVIRONMENTAL_GRPO_FIELDS)
    known_keys.update(_dataclass_init_fields(transformers.TrainingArguments))
    for cls in halo_dataclasses:
        known_keys.update(_dataclass_init_fields(cls))
    if importlib.util.find_spec("trl") is not None:
        import trl  # type: ignore[import-not-found]

        if dataclasses.is_dataclass(getattr(trl, "GRPOConfig", None)):
            known_keys.update(_dataclass_init_fields(trl.GRPOConfig))
        if dataclasses.is_dataclass(getattr(trl, "ModelConfig", None)):
            known_keys.update(_dataclass_init_fields(trl.ModelConfig))

    unknown = sorted(k for k in raw if k not in known_keys)
    if unknown:
        raise ValueError(f"{path}: unknown Environmental GRPO key(s): {unknown}")

    if raw.get("balance_token_mass"):
        lt = raw.get("loss_type", "grpo")
        if lt not in ("cispo", "dapo", "dr_grpo"):
            raise ValueError(f"{path}: balance_token_mass requires loss_type in (cispo, dapo, dr_grpo), got {lt!r}")
        if float(raw.get("top_entropy_quantile", 1.0)) != 1.0:
            raise ValueError(f"{path}: balance_token_mass requires top_entropy_quantile == 1.0")

    reg_name = register_whitemagic_environments(override=True)
    assert reg_name in get_registered_environments()

    script_args = _build_dataclass(EnvironmentalGRPOScriptArguments, raw)
    env_cfg = _build_dataclass(EnvironmentConfig, raw)
    async_cfg = _build_dataclass(AsyncRolloutConfig, raw)
    parallel_cfg = _build_dataclass(ParallelismArguments, raw)
    has_real_trl = (
        importlib.util.find_spec("trl") is not None
        and dataclasses.is_dataclass(getattr(sys.modules.get("trl"), "ModelConfig", None))
    )
    if has_real_trl:
        model_cfg = _build_dataclass(ModelArguments, raw)
        attn_impl = getattr(model_cfg, "attn_implementation", raw.get("attn_implementation"))
    else:
        lora_targets = raw.get("lora_target_modules")
        if isinstance(lora_targets, (list, tuple)):
            bad_rx = [t for t in lora_targets if frozenset("\\*+?()[]{}|^$") & set(str(t))]
            if bad_rx:
                raise ValueError(f"{path}: lora_target_modules list contains regex chars {bad_rx}")
        attn_impl = raw.get("attn_implementation")

    # Probe real environment instantiation cleanly (substituting local sandbox only if cloud/root daemon unavailable)
    probe_cfg = env_cfg.to_env_config()
    configured_backend = str(probe_cfg.get("sandbox_backend", "local"))
    probe_cfg["sandbox_backend"] = "local"
    env = build_environment(env_cfg.environment_type, probe_cfg)
    tools = [t["function"]["name"] for t in (env.get_tools_schema() or [])]
    reward_names = [t.name for t in env.reward_terms]
    env.close()

    return {
        "ok": True,
        "config": path.name,
        "halo_repo": repo.name,
        "environment_type": env_cfg.environment_type,
        "configured_sandbox_backend": configured_backend,
        "rollout_backend": async_cfg.rollout_backend,
        "loss_type": raw.get("loss_type", "grpo"),
        "model": raw.get("model_name_or_path"),
        "expert_parallel_size": parallel_cfg.expert_parallel_size,
        "attn_implementation": attn_impl,
        "use_chunked_grpo_logprobs": async_cfg.use_chunked_grpo_logprobs,
        "balance_token_mass": async_cfg.balance_token_mass,
        "drop_degenerate_groups": async_cfg.drop_degenerate_groups,
        "test_size": script_args.test_size,
        "reward_terms": reward_names,
        "tools": tools,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Launch or validate WhiteMagic Environmental GRPO under Halo.")
    parser.add_argument("--validate-config", metavar="YAML", help="Validate YAML config and environment without training")
    args, remaining = parser.parse_known_args(argv)

    if args.validate_config:
        summary = validate_yaml_config(args.validate_config)
        print(json.dumps(summary, indent=2))
        return 0

    if not remaining:
        parser.error("Provide a YAML config path (or --validate-config YAML)")

    repo = ensure_halo_importable()
    from whitemagic_secure_code_env import register_whitemagic_environments

    register_whitemagic_environments(override=True)
    entrypoint = repo / "scripts" / "training" / "grpo" / "environmental.py"
    sys.argv = [str(entrypoint), *remaining]
    runpy.run_path(str(entrypoint), run_name="__main__")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
