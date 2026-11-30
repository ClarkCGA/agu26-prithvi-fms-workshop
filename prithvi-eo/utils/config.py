"""Configuration loading, inspection, and path helpers."""

from __future__ import annotations

from collections import OrderedDict
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import yaml


STRATEGY_CONFIGS: "OrderedDict[str, str]" = OrderedDict(
    [
        ("linear_probe", "linear_probe.yaml"),
        ("frozen_nonlinear", "finetune_frozen.yaml"),
        ("lora", "finetune_lora.yaml"),
        ("full_finetuning", "finetune_full.yaml"),
    ]
)


STRATEGY_LABELS = {
    "linear_probe": "Linear probe",
    "frozen_nonlinear": "Frozen + nonlinear",
    "lora": "LoRA",
    "full_finetuning": "Full fine-tuning",
}


DATA_PATH_KEYS = (
    "train_data_root",
    "val_data_root",
    "test_data_root",
    "predict_data_root",
    "train_split",
    "val_split",
    "test_split",
    "predict_split",
)


@dataclass(frozen=True)
class PathCheck:
    """Result of checking one path declared in a TerraTorch configuration."""

    key: str
    path: Path
    exists: bool


def find_project_root(start: str | Path | None = None) -> Path:
    """Return an explicit root, or the project directory containing ``utils/``."""

    return Path(start).expanduser().resolve() if start else Path(__file__).resolve().parents[1]


def strategy_config_paths(root: str | Path | None = None) -> "OrderedDict[str, Path]":
    """Return the canonical ordered mapping from strategy names to YAML files."""

    project_root = find_project_root(root)
    return OrderedDict(
        (strategy, project_root / "configs" / filename)
        for strategy, filename in STRATEGY_CONFIGS.items()
    )


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a TerraTorch YAML configuration."""

    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def load_strategy_configs(root: str | Path | None = None) -> "OrderedDict[str, dict[str, Any]]":
    """Load the four adaptation configurations in comparison order."""

    paths = strategy_config_paths(root)
    return OrderedDict(
        (strategy, load_config(path)) for strategy, path in paths.items()
    )


def resolve_config_path(value: str | Path, root: str | Path) -> Path:
    """Resolve a TerraTorch path using the repository root as CLI working directory."""

    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (Path(root).resolve() / path).resolve()


def check_data_paths(config: Mapping[str, Any], root: str | Path | None = None) -> list[PathCheck]:
    """Check every data-root and split path declared by either workflow."""

    project_root = find_project_root(root)
    data_args = config["data"]["init_args"]
    checks = []
    for key in DATA_PATH_KEYS:
        value = data_args.get(key)
        if value:
            path = resolve_config_path(value, project_root)
            checks.append(PathCheck(key=key, path=path, exists=path.exists()))
    return checks


def with_dataset_root(config: Mapping[str, Any], dataset_root: str | Path) -> dict[str, Any]:
    """Return a workflow config copy pointed at ``dataset_root/{data,splits}``.

    This is useful for notebook exploration and manual evaluation. For CLI
    training, pass the matching values as jsonargparse overrides or edit all
    four YAML files so the recorded run configuration remains self-contained.
    """

    updated = deepcopy(config)
    root = Path(dataset_root).expanduser().resolve()
    args = updated["data"]["init_args"]
    for stage in ("train", "val", "test", "predict"):
        root_key = f"{stage}_data_root"
        split_key = f"{stage}_split"
        if root_key in args:
            args[root_key] = str(root / "data")
        if split_key in args:
            args[split_key] = str(root / "splits" / f"{stage}.txt")
    return updated


def strategy_settings(configs: Mapping[str, Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Extract the small set of settings that defines each adaptation strategy."""

    rows: list[dict[str, Any]] = []
    for strategy, config in configs.items():
        task = config["model"]["init_args"]
        args = task["model_args"]
        peft = args.get("peft_config") or {}
        peft_kwargs = peft.get("peft_config_kwargs", {})
        rows.append(
            {
                "strategy": STRATEGY_LABELS[strategy],
                "backbone frozen": task["freeze_backbone"],
                "decoder": args["decoder"],
                "LoRA": peft.get("method", "—"),
                "LoRA rank": peft_kwargs.get("r"),
                "learning rate": config["optimizer"]["init_args"]["lr"],
                "optimizer": str(config["optimizer"]["class_path"]).split(".")[-1],
            }
        )
    return rows


def config_excerpt(config: Mapping[str, Any]) -> str:
    """Return readable YAML containing only concept-defining model/optimizer fields."""

    task = config["model"]["init_args"]
    args = task["model_args"]
    keys = (
        "backbone",
        "backbone_pretrained",
        "necks",
        "decoder",
        "decoder_channels",
        "decoder_num_convs",
        "head_dropout",
        "num_classes",
        "rescale",
        "peft_config",
    )
    excerpt = {
        "model": {
            "freeze_backbone": task["freeze_backbone"],
            "freeze_decoder": task.get("freeze_decoder", False),
            "model_args": {key: args[key] for key in keys if key in args},
        },
        "optimizer": config["optimizer"],
    }
    return yaml.safe_dump(excerpt, sort_keys=False)
