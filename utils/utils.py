"""Small data, result, and analysis helpers shared by both tutorials.

Figure construction lives in ``plot.py``; TerraTorch config parsing and CLI
errors are intentionally left to TerraTorch itself.
"""

from __future__ import annotations

import csv
import json
import math
import os
import random
import time
from collections import OrderedDict
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import rasterio
import torch
import torch.nn.functional as functional
import yaml
from jsonargparse import ArgumentParser
from lightning.pytorch import LightningDataModule, LightningModule
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from terratorch.tasks import SemanticSegmentationTask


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

VAL_METRIC_TAGS = {
    "val_miou": "val/mIoU",
    "burn_iou": "val/IoU_1",
    "f1": "val/F1_Score",
    "precision": "val/Precision",
    # TerraTorch 1.2.13 logs per-class accuracy; for class 1 this is
    # TP / (TP + FN), i.e. burn-class recall.
    "recall": "val/Class_Accuracy_1",
    "pixel_accuracy": "val/Pixel_Accuracy",
    "val_loss": "val/loss",
}

SUMMARY_COLUMNS = [
    "strategy",
    "label",
    "status",
    "val_miou",
    "burn_iou",
    "f1",
    "precision",
    "recall",
    "pixel_accuracy",
    "train_loss",
    "val_loss",
    "test_miou",
    "test_burn_iou",
    "test_f1",
    "test_precision",
    "test_recall",
    "test_pixel_accuracy",
    "total_parameters",
    "trainable_parameters",
    "trainable_percent",
    "train_duration_seconds",
    "best_val_epoch",
    "best_checkpoint",
    "config_path",
    "notes",
]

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
    """Return an explicit root, or the repository root containing ``utils/``."""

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


def set_reproducibility(seed: int = 42) -> None:
    """Seed Python, NumPy, and PyTorch."""

    os.environ.setdefault("PYTHONHASHSEED", str(seed))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def device_summary() -> dict[str, Any]:
    """Describe the available PyTorch device."""

    if torch.cuda.is_available():
        index = torch.cuda.current_device()
        return {
            "device": f"cuda:{index}",
            "cuda": True,
            "name": torch.cuda.get_device_name(index),
            "memory_gb": round(torch.cuda.get_device_properties(index).total_memory / 2**30, 1),
        }
    return {"device": "cpu", "cuda": False}


def instantiate_model(config: Mapping[str, Any]) -> Any:
    """Construct the configured TerraTorch task without creating a Trainer."""

    model_spec = deepcopy(config["model"])
    parser = ArgumentParser(exit_on_error=False)
    parser.add_subclass_arguments(LightningModule, "model", required=True)
    parsed = parser.parse_object({"model": model_spec})
    return parser.instantiate_classes(parsed).model


def instantiate_datamodule(config: Mapping[str, Any], root: str | Path | None = None) -> Any:
    """Construct the configured data module with absolute data/split paths."""

    project_root = find_project_root(root)
    data_spec = deepcopy(config["data"])
    args = data_spec["init_args"]
    for key in DATA_PATH_KEYS:
        if args.get(key):
            args[key] = str(resolve_config_path(args[key], project_root))
    parser = ArgumentParser(exit_on_error=False)
    parser.add_subclass_arguments(LightningDataModule, "data", required=True)
    parsed = parser.parse_object({"data": data_spec})
    return parser.instantiate_classes(parsed).data


def _is_adapter_parameter(name: str) -> bool:
    lower = name.lower()
    return any(token in lower for token in ("lora_", "ia3_", "adapter", "modules_to_save"))


def _parameter_component(name: str) -> str:
    lower = name.lower()
    if _is_adapter_parameter(lower) and ("encoder" in lower or "backbone" in lower):
        return "LoRA adapters"
    if lower.startswith("model.encoder") or ".encoder." in lower or "backbone" in lower:
        return "Backbone (base)"
    if lower.startswith("model.necks") or ".necks." in lower or ".neck." in lower:
        return "Neck"
    if lower.startswith("model.decoder") or ".decoder." in lower:
        return "Decoder"
    if lower.startswith("model.head") or ".head." in lower:
        return "Prediction head"
    return "Other task modules"


def inspect_trainable_parameters(model: Any) -> list[dict[str, Any]]:
    """Count total/trainable parameters by pedagogical model component.

    LoRA parameters inside the wrapped encoder are separated from the frozen
    original backbone parameters. Shared parameters are counted once because
    ``named_parameters`` de-duplicates them by default.
    """

    order = [
        "Backbone (base)",
        "LoRA adapters",
        "Neck",
        "Decoder",
        "Prediction head",
        "Other task modules",
    ]
    counts = {name: {"total": 0, "trainable": 0} for name in order}
    for name, parameter in model.named_parameters():
        component = _parameter_component(name)
        number = int(parameter.numel())
        counts[component]["total"] += number
        if parameter.requires_grad:
            counts[component]["trainable"] += number

    rows: list[dict[str, Any]] = []
    for component in order:
        total = counts[component]["total"]
        trainable = counts[component]["trainable"]
        if not total and component in ("LoRA adapters", "Other task modules"):
            continue
        status = "No parameters" if total == 0 else (
            "Frozen" if trainable == 0 else ("Trainable" if trainable == total else "Mixed")
        )
        rows.append(
            {
                "component": component,
                "total_parameters": total,
                "trainable_parameters": trainable,
                "trainable_percent": 100 * trainable / total if total else None,
                "status": status,
            }
        )
    total = sum(item["total"] for item in counts.values())
    trainable = sum(item["trainable"] for item in counts.values())
    rows.append(
        {
            "component": "Total",
            "total_parameters": total,
            "trainable_parameters": trainable,
            "trainable_percent": 100 * trainable / total if total else None,
            "status": "Mixed" if 0 < trainable < total else ("Trainable" if trainable else "Frozen"),
        }
    )
    return rows


def checkpoint_metadata(path: str | Path, monitor: str = "val/mIoU") -> dict[str, Any]:
    """Read epoch and callback score from a Lightning checkpoint."""

    checkpoint_path = Path(path).resolve()
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
        mmap=True,
    )
    metadata: dict[str, Any] = {
        "path": checkpoint_path,
        "epoch": checkpoint.get("epoch"),
        "global_step": checkpoint.get("global_step"),
        "monitor": monitor,
        "score": None,
    }
    for state in checkpoint.get("callbacks", {}).values():
        if not isinstance(state, Mapping) or state.get("monitor") != monitor:
            continue
        score = state.get("current_score", state.get("best_model_score"))
        if hasattr(score, "item"):
            score = score.item()
        if score is not None:
            metadata["score"] = float(score)
            break
    del checkpoint
    return metadata


def find_best_checkpoint(
    run_root: str | Path,
    *,
    monitor: str = "val/mIoU",
    mode: str = "max",
) -> Path | None:
    """Select a checkpoint by its saved callback score, never by file time."""

    candidates = sorted(Path(run_root).glob("lightning_logs/version_*/checkpoints/*.ckpt"))
    scored: list[tuple[float, Path]] = []
    for candidate in candidates:
        metadata = checkpoint_metadata(candidate, monitor=monitor)
        if metadata["score"] is not None:
            scored.append((metadata["score"], candidate.resolve()))
    if not scored:
        return None
    chooser = max if mode == "max" else min
    return chooser(scored, key=lambda item: item[0])[1]


def read_tensorboard_scalars(run_dir: str | Path) -> dict[str, list[dict[str, float]]]:
    """Read all scalar events in a Lightning run."""

    merged: dict[str, dict[tuple[int, float], dict[str, float]]] = {}
    for event_file in sorted(Path(run_dir).glob("events.out.tfevents.*")):
        accumulator = EventAccumulator(str(event_file), size_guidance={"scalars": 0})
        accumulator.Reload()
        for tag in accumulator.Tags().get("scalars", []):
            points = merged.setdefault(tag, {})
            for point in accumulator.Scalars(tag):
                record = {"step": int(point.step), "value": float(point.value), "wall_time": float(point.wall_time)}
                points[(record["step"], record["wall_time"])] = record
    return {
        tag: sorted(points.values(), key=lambda item: (item["step"], item["wall_time"]))
        for tag, points in merged.items()
    }


def _metric_at_step(scalars: Mapping[str, list[dict[str, float]]], tag: str, step: int) -> float | None:
    points = scalars.get(tag, [])
    exact = [point for point in points if point["step"] == step]
    if exact:
        return exact[-1]["value"]
    earlier = [point for point in points if point["step"] <= step]
    return earlier[-1]["value"] if earlier else None


def _empty_summary(strategy: str, config_path: Path) -> dict[str, Any]:
    return {
        **{column: None for column in SUMMARY_COLUMNS},
        "strategy": strategy,
        "label": STRATEGY_LABELS[strategy],
        "status": "unavailable",
        "config_path": str(config_path),
        "notes": "No metric-bearing checkpoint is available.",
    }


def summarize_saved_experiment(
    strategy: str,
    config: Mapping[str, Any],
    config_path: str | Path,
    root: str | Path | None = None,
) -> tuple[dict[str, Any], dict[str, list[dict[str, float]]]]:
    """Summarize the best saved run using checkpoint metadata and real logs."""

    project_root = find_project_root(root)
    config_path = Path(config_path).resolve()
    summary = _empty_summary(strategy, config_path)
    run_root = resolve_config_path(config["trainer"]["default_root_dir"], project_root)
    checkpoint = find_best_checkpoint(run_root)
    if checkpoint is None:
        return summary, {}

    metadata = checkpoint_metadata(checkpoint)
    run_dir = checkpoint.parent.parent
    scalars = read_tensorboard_scalars(run_dir)
    miou_points = scalars.get(VAL_METRIC_TAGS["val_miou"], [])
    if miou_points:
        best_point = max(miou_points, key=lambda point: point["value"])
        best_step = best_point["step"]
        for key, tag in VAL_METRIC_TAGS.items():
            summary[key] = _metric_at_step(scalars, tag, best_step)
        summary["val_miou"] = best_point["value"]
        summary["train_loss"] = _metric_at_step(scalars, "train/loss", best_step)

    wall_times = [
        point["wall_time"]
        for points in scalars.values()
        for point in points
        if math.isfinite(point["wall_time"])
    ]
    if wall_times:
        summary["train_duration_seconds"] = max(wall_times) - min(wall_times)
    summary.update(
        {
            "status": "validation metrics available",
            "best_val_epoch": metadata["epoch"],
            "best_checkpoint": str(checkpoint),
            "notes": (
                "Validation metrics come from TensorBoard at the best val/mIoU step. "
                "Duration is the approximate scalar-log wall-time span; peak GPU memory and test metrics were not logged."
            ),
        }
    )
    return summary, scalars


def load_parameter_summaries(path: str | Path) -> dict[str, dict[str, Any]]:
    """Load the saved parameter totals used by the tutorial."""

    return json.loads(Path(path).read_text(encoding="utf-8"))


def collect_experiment_summaries(
    selection: str | Sequence[str] = "all",
    *,
    root: str | Path | None = None,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, list[dict[str, float]]]]]:
    """Collect available results for one strategy or all four, skipping missing runs."""

    project_root = find_project_root(root)
    paths = strategy_config_paths(project_root)
    configs = load_strategy_configs(project_root)
    selected = list(STRATEGY_CONFIGS) if selection == "all" else (
        [selection] if isinstance(selection, str) else list(selection)
    )
    parameter_summaries = load_parameter_summaries(project_root / "results" / "parameter_counts.json")
    summaries: list[dict[str, Any]] = []
    curves: dict[str, dict[str, list[dict[str, float]]]] = {}
    for strategy in selected:
        summary, scalar_data = summarize_saved_experiment(
            strategy, configs[strategy], paths[strategy], project_root
        )
        stored = parameter_summaries.get(strategy, {})
        for key in ("total_parameters", "trainable_parameters", "trainable_percent"):
            if stored.get(key) is not None:
                summary[key] = stored[key]
        summaries.append(summary)
        if scalar_data:
            curves[strategy] = scalar_data
    return summaries, curves


def save_experiment_summaries(
    summaries: Sequence[Mapping[str, Any]],
    results_dir: str | Path,
) -> tuple[Path, Path]:
    """Write the comparison to JSON and CSV without converting missing values to zero."""

    output_dir = Path(results_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "experiment_summaries.json"
    csv_path = output_dir / "experiment_summaries.csv"
    project_root = output_dir.resolve().parent
    normalized = []
    for row in summaries:
        record = {key: row.get(key) for key in SUMMARY_COLUMNS}
        for key in ("config_path", "best_checkpoint"):
            value = record.get(key)
            if value:
                try:
                    record[key] = str(Path(value).resolve().relative_to(project_root))
                except ValueError:
                    record[key] = str(value)
        normalized.append(record)
    json_path.write_text(json.dumps(normalized, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=SUMMARY_COLUMNS)
        writer.writeheader()
        writer.writerows(normalized)
    return json_path, csv_path


def comparison_rows(summaries: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Return concise rows for the notebook's consolidated comparison table."""

    return [
        {
            "Strategy": row.get("label"),
            "Val. mIoU": row.get("val_miou"),
            "Burn IoU": row.get("burn_iou"),
            "F1 / Dice": row.get("f1"),
            "Precision": row.get("precision"),
            "Recall": row.get("recall"),
            "Pixel accuracy": row.get("pixel_accuracy"),
            "Trainable params": row.get("trainable_parameters"),
            "Trainable %": row.get("trainable_percent"),
            "Train time (s)": row.get("train_duration_seconds"),
            "Best epoch": row.get("best_val_epoch"),
            "Status": row.get("status"),
        }
        for row in summaries
    ]


def load_checkpoint(path: str | Path, device: str | None = None) -> Any:
    """Load a TerraTorch semantic-segmentation checkpoint for inference."""

    selected_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    return SemanticSegmentationTask.load_from_checkpoint(
        str(path), map_location=selected_device
    ).to(selected_device).eval()


def _move_to_device(value: Any, device: str) -> Any:
    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, dict):
        return {key: _move_to_device(item, device) for key, item in value.items()}
    if isinstance(value, list):
        return [_move_to_device(item, device) for item in value]
    if isinstance(value, tuple):
        return tuple(_move_to_device(item, device) for item in value)
    return value


def _apply_datamodule_augmentation(datamodule: Any, batch: Mapping[str, Any]) -> Mapping[str, Any]:
    augmentation = getattr(datamodule, "aug", None)
    return augmentation(batch) if callable(augmentation) else batch


def binary_metrics_from_confusion(confusion: Any) -> dict[str, float | None]:
    """Compute binary segmentation metrics from a 2×2 confusion matrix."""

    try:
        values = confusion.detach().cpu().numpy().tolist()
    except AttributeError:
        values = confusion
    tn, fp = float(values[0][0]), float(values[0][1])
    fn, tp = float(values[1][0]), float(values[1][1])

    def divide(numerator: float, denominator: float) -> float | None:
        return numerator / denominator if denominator else None

    burn_iou = divide(tp, tp + fp + fn)
    background_iou = divide(tn, tn + fp + fn)
    precision = divide(tp, tp + fp)
    recall = divide(tp, tp + fn)
    f1 = divide(2 * tp, 2 * tp + fp + fn)
    valid_ious = [value for value in (background_iou, burn_iou) if value is not None]
    return {
        "miou": sum(valid_ious) / len(valid_ious) if valid_ious else None,
        "burn_iou": burn_iou,
        "f1": f1,
        "precision": precision,
        "recall": recall,
        "pixel_accuracy": divide(tp + tn, tp + tn + fp + fn),
    }


def evaluate_checkpoint(
    config: Mapping[str, Any],
    checkpoint_path: str | Path,
    *,
    split: str = "test",
    root: str | Path | None = None,
    device: str | None = None,
    max_batches: int | None = None,
) -> dict[str, Any]:
    """Evaluate a checkpoint with explicit, consistent binary confusion metrics.

    ``max_batches`` is useful for a smoke test. Leave it as ``None`` for metrics
    that may be reported as final validation or test results.
    """

    selected_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    datamodule = instantiate_datamodule(config, root=root)
    datamodule.setup("validate" if split == "val" else "test")
    loader = datamodule.val_dataloader() if split == "val" else datamodule.test_dataloader()
    task = load_checkpoint(checkpoint_path, selected_device)
    ignore_index = int(config["model"]["init_args"].get("ignore_index", -1))
    confusion = torch.zeros((2, 2), dtype=torch.int64)
    loss_sum = 0.0
    valid_pixel_count = 0
    if selected_device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    evaluated_batches = 0
    with torch.inference_mode():
        for batch_index, batch in enumerate(loader):
            if max_batches is not None and batch_index >= max_batches:
                break
            batch = _move_to_device(batch, selected_device)
            batch = _apply_datamodule_augmentation(datamodule, batch)
            target = batch["mask"].long()
            logits = task(batch["image"])
            logits = logits.output if hasattr(logits, "output") else logits
            prediction = logits.argmax(dim=1)
            valid = target != ignore_index
            encoded = target[valid] * 2 + prediction[valid]
            confusion += torch.bincount(encoded.cpu(), minlength=4).reshape(2, 2)
            valid_count = int(valid.sum().item())
            if valid_count:
                loss = functional.cross_entropy(logits, target, ignore_index=ignore_index, reduction="sum")
                loss_sum += float(loss.item())
                valid_pixel_count += valid_count
            evaluated_batches += 1
    elapsed = time.perf_counter() - started
    result = binary_metrics_from_confusion(confusion)
    result.update(
        {
            "split": split,
            "loss": loss_sum / valid_pixel_count if valid_pixel_count else None,
            "evaluated_batches": evaluated_batches,
            "limited_evaluation": max_batches is not None,
            "evaluation_seconds": elapsed,
            "peak_gpu_memory_mb": (
                torch.cuda.max_memory_allocated() / 2**20 if selected_device.startswith("cuda") else None
            ),
            "confusion_matrix": confusion.tolist(),
        }
    )
    return result


def sample_from_stage(
    config: Mapping[str, Any],
    *,
    stage: str,
    index: int = 0,
    root: str | Path | None = None,
) -> tuple[Any, Mapping[str, Any]]:
    """Return one sample from any configured train/val/test/predict stage."""

    datamodule = instantiate_datamodule(config, root=root)
    setup_stage = "fit" if stage in {"train", "val"} else stage
    datamodule.setup(setup_stage)
    dataset = getattr(datamodule, f"{stage}_dataset")
    return datamodule, dataset[index]


def rgb_from_sample(sample: Mapping[str, Any], rgb_indices: Sequence[int]) -> Any:
    """Create a 2–98% contrast-stretched RGB array for display only."""

    image = sample["image"].detach().cpu()
    rgb = image[list(rgb_indices)].permute(1, 2, 0).numpy().astype(float)
    low, high = np.percentile(rgb, (2, 98), axis=(0, 1))
    return np.clip((rgb - low) / np.maximum(high - low, 1e-6), 0, 1)


def predict_sample(task: Any, datamodule: Any, sample: Mapping[str, Any], device: str | None = None) -> Any:
    """Predict a single data-module sample using the same normalization hook."""

    selected_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    batch = {key: (value.unsqueeze(0) if hasattr(value, "unsqueeze") else [value]) for key, value in sample.items()}
    batch = _move_to_device(batch, selected_device)
    batch = _apply_datamodule_augmentation(datamodule, batch)
    with torch.inference_mode():
        output = task(batch["image"])
        logits = output.output if hasattr(output, "output") else output
    return logits.argmax(dim=1)[0].detach().cpu().numpy()


# ---------------------------------------------------------------------------
# Embedding extraction and numerical analysis
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TSNEResult:
    """A two-dimensional t-SNE projection and its reproducibility settings."""

    coordinates: Any
    settings: dict[str, Any]


def embedding_config_summary(config: Mapping[str, Any]) -> dict[str, Any]:
    """Extract the settings that determine the meaning of exported vectors."""

    data = config["data"]["init_args"]
    task = config["model"]["init_args"]
    model = task["model_args"]
    return {
        "backbone": model["backbone"],
        "pretrained": model["backbone_pretrained"],
        "input_bands": data["output_bands"],
        "crop_size": _transform_crop_size(data.get("test_transform", [])),
        "selected_layers": task["layers"],
        "has_cls_token": task["has_cls"],
        "pooling": task["embedding_pooling"],
        "output_format": task["output_format"],
        "output_directory": task["output_dir"],
    }


def _transform_crop_size(transforms: Sequence[Mapping[str, Any]]) -> tuple[int, int] | None:
    for transform in transforms:
        class_path = str(transform.get("class_path", ""))
        if class_path.endswith(("CenterCrop", "RandomCrop")):
            args = transform.get("init_args", {})
            if "height" in args and "width" in args:
                return int(args["height"]), int(args["width"])
    return None


def check_embedding_input(config: Mapping[str, Any], root: str | Path | None = None) -> dict[str, Any]:
    """Resolve the prediction root and count matching source images."""

    data = config["data"]["init_args"]
    checks = {check.key: check for check in check_data_paths(config, root)}
    predict_check = checks["predict_data_root"]
    input_root = predict_check.path
    pattern = data.get("img_grep", "**/*")
    image_files = sorted(input_root.glob(pattern)) if input_root.is_dir() else []
    return {
        "input_root": input_root,
        "exists": predict_check.exists and input_root.is_dir(),
        "pattern": pattern,
        "image_count": len(image_files),
        "example_path": image_files[0] if image_files else None,
    }


def embedding_output_directory(config: Mapping[str, Any], root: str | Path | None = None) -> Path:
    """Resolve the configured TerraTorch embedding output directory."""

    project_root = find_project_root(root)
    output_dir = config["model"]["init_args"]["output_dir"]
    return resolve_config_path(output_dir, project_root)


def locate_embedding_files(config: Mapping[str, Any], root: str | Path | None = None) -> list[Path]:
    """Locate joined layer-level Parquet files produced by TerraTorch."""

    output_dir = embedding_output_directory(config, root)
    return sorted(output_dir.glob("layer_*/embeddings.parquet"))


def validate_embedding_matrix(matrix: Any, *, minimum_samples: int = 1) -> Any:
    array = np.asarray(matrix, dtype=np.float64)
    if array.ndim != 2 or len(array) < minimum_samples:
        raise ValueError(f"Expected at least {minimum_samples} embedding vectors; received {array.shape}")
    if not np.isfinite(array).all():
        raise ValueError("Embedding matrix contains NaN or infinite values")
    return array


def load_embeddings(
    path: str | Path,
    *,
    embedding_column: str = "embedding",
    id_column: str = "file_id",
) -> tuple[Any, Any]:
    """Load a TerraTorch joined Parquet file and validate its vector schema."""

    table = pd.read_parquet(path)
    if id_column not in table.columns:
        raise KeyError(f"Embedding table has no {id_column!r} column")
    matrix = validate_embedding_matrix(np.stack(table[embedding_column].map(np.asarray)))
    return table, matrix


def burn_fraction_metadata(
    file_ids: Sequence[str],
    data_root: str | Path,
    crop_size: tuple[int, int],
    *,
    image_suffix: str = "_merged",
    mask_suffix: str = ".mask.tif",
    ignore_index: int = -1,
) -> pd.DataFrame:
    """Measure the burned share of each chip's reference mask in the model's centre crop.

    ``file_ids`` are TerraTorch's embedding identifiers (image stems such as
    ``..._merged``); each is matched to ``<stem without image_suffix><mask_suffix>``
    anywhere below ``data_root``. The crop matches Albumentations ``CenterCrop``,
    so the fraction describes exactly the pixels that produced each embedding.
    Ignored pixels are excluded.
    """

    masks = {path.name.removesuffix(mask_suffix): path for path in Path(data_root).glob(f"**/*{mask_suffix}")}
    height, width = crop_size
    rows = []
    for file_id in file_ids:
        mask_path = masks[Path(str(file_id)).name.removesuffix(image_suffix)]
        with rasterio.open(mask_path) as source:
            mask = source.read(1)
        top, left = (mask.shape[0] - height) // 2, (mask.shape[1] - width) // 2
        crop = mask[top:top + height, left:left + width]
        valid = crop != ignore_index
        valid_count = int(valid.sum())
        rows.append({
            "file_id": file_id,
            "valid_pixels": valid_count,
            "burn_fraction": float((crop[valid] == 1).mean()) if valid_count else np.nan,
        })
    return pd.DataFrame(rows)


def summarize_embeddings(matrix: Any) -> dict[str, Any]:
    """Return global value and per-vector norm statistics for an embedding matrix."""

    array = validate_embedding_matrix(matrix)
    norms = np.linalg.norm(array, axis=1)
    return {
        "number_of_images": int(array.shape[0]),
        "embedding_dimensions": int(array.shape[1]),
        "minimum_value": float(array.min()),
        "maximum_value": float(array.max()),
        "mean_value": float(array.mean()),
        "standard_deviation": float(array.std()),
        "minimum_l2_norm": float(norms.min()),
        "maximum_l2_norm": float(norms.max()),
        "mean_l2_norm": float(norms.mean()),
        "standard_deviation_l2_norm": float(norms.std()),
    }


def compute_tsne(
    matrix: Any,
    *,
    perplexity: float | None = None,
    random_seed: int = 42,
    metric: str = "euclidean",
    pca_components: int | None = 50,
    max_iter: int = 1000,
) -> TSNEResult:
    """Compute a deterministic 2D t-SNE projection with optional PCA preprocessing."""

    array = validate_embedding_matrix(matrix, minimum_samples=3)
    sample_count, original_dimensions = array.shape
    effective_perplexity = (
        min(30.0, max(2.0, (sample_count - 1) / 3))
        if perplexity is None
        else float(perplexity)
    )

    reduced = array
    applied_pca_components: int | None = None
    if pca_components is not None:
        candidate = min(int(pca_components), sample_count - 1, original_dimensions)
        if candidate < original_dimensions:
            reduced = PCA(n_components=candidate, random_state=random_seed).fit_transform(array)
            applied_pca_components = candidate

    coordinates = TSNE(
        n_components=2,
        perplexity=effective_perplexity,
        metric=metric,
        init="pca",
        learning_rate="auto",
        max_iter=max_iter,
        random_state=random_seed,
        method="barnes_hut",
        n_jobs=1,
    ).fit_transform(reduced)
    coordinates = np.asarray(coordinates, dtype=np.float64)
    settings = {
        "n_samples": sample_count,
        "original_dimensions": original_dimensions,
        "pca_components_requested": pca_components,
        "pca_components_applied": applied_pca_components,
        "perplexity": effective_perplexity,
        "metric": metric,
        "random_seed": random_seed,
        "max_iter": max_iter,
        "sklearn_algorithm": "TSNE(method='barnes_hut', init='pca', learning_rate='auto')",
    }
    return TSNEResult(coordinates=coordinates, settings=settings)


def save_tsne_artifacts(
    result: TSNEResult,
    output_dir: str | Path,
    *,
    identifiers: Sequence[Any] | None = None,
) -> tuple[Path, Path]:
    """Save t-SNE coordinates and exact settings for reproducibility."""

    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    coordinates = result.coordinates
    if identifiers is not None and len(identifiers) != len(coordinates):
        raise ValueError("identifiers length must match t-SNE coordinates")
    frame = pd.DataFrame({"tsne_1": coordinates[:, 0], "tsne_2": coordinates[:, 1]})
    if identifiers is not None:
        frame.insert(0, "file_id", list(identifiers))
    coordinate_path = directory / "tsne_coordinates.csv"
    settings_path = directory / "tsne_settings.json"
    frame.to_csv(coordinate_path, index=False)
    settings_path.write_text(json.dumps(result.settings, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return coordinate_path, settings_path

