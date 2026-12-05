"""Checkpoint evaluation and experiment-result summaries."""

from __future__ import annotations

import csv
import json
import math
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
import torch.nn.functional as functional
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from utils.config import (
    STRATEGY_CONFIGS, STRATEGY_LABELS, find_project_root,
    load_strategy_configs, resolve_config_path,
    strategy_config_paths,
)
from utils.utils import (
    _apply_datamodule_augmentation, _move_to_device, default_device,
    instantiate_datamodule, load_checkpoint,
)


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


def strategy_checkpoint(config: Mapping[str, Any], root: str | Path | None = None) -> Path | None:
    """Return the best saved checkpoint (by val/mIoU) for one strategy config, if any."""

    run_root = resolve_config_path(config["trainer"]["default_root_dir"], find_project_root(root))
    return find_best_checkpoint(run_root) if run_root.exists() else None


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
    parameter_summaries = load_parameter_summaries(project_root / "configs" / "parameter_counts.json")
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

    selected_device = device or default_device()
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


def load_reference_summaries(
    path: str | Path,
    selection: str | Sequence[str] = "all",
) -> list[dict[str, Any]]:
    """Load the committed reference results (``results/experiment_summaries.json``).

    Used when no local training runs exist, so the comparison sections still
    show what a full 20-epoch run of every strategy produced. Checkpoint paths
    in the file point to the original run and are usually absent locally.
    """

    rows = json.loads(Path(path).read_text(encoding="utf-8"))
    if selection == "all":
        return rows
    wanted = {selection} if isinstance(selection, str) else set(selection)
    return [row for row in rows if row.get("strategy") in wanted]
