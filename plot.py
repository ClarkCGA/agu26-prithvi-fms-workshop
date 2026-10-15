"""Plotting helpers shared by the Prithvi-EO course notebooks.

Data loading, validation, model execution, and numerical transformations live
in :mod:`utils`.  This module contains only figure construction and saving, so
the computational utilities remain readable and usable in non-graphical jobs.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap

from utils import STRATEGY_LABELS, TSNEResult, rgb_from_sample, validate_embedding_matrix


def save_figure(figure: Any, path: str | Path, *, dpi: int = 160) -> Path:
    """Save a figure, creating its destination directory if needed."""

    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=dpi, bbox_inches="tight")
    return output_path


def _mask_colormap() -> Any:
    colormap = ListedColormap(["#202020", "#ef5b2a"])
    colormap.set_bad("#d1d5db")
    return colormap


def _show_rgb(axis: Any, sample: Mapping[str, Any], rgb_indices: Sequence[int], title: str) -> None:
    axis.imshow(rgb_from_sample(sample, rgb_indices))
    axis.set_title(title)
    axis.axis("off")


def plot_rgb_composite(
    sample: Mapping[str, Any],
    rgb_indices: Sequence[int],
    *,
    title: str = "HLS RGB composite",
) -> Any:
    """Plot a display-stretched RGB composite from a multispectral sample."""

    figure, axis = plt.subplots(figsize=(6, 5))
    _show_rgb(axis, sample, rgb_indices, title)
    figure.tight_layout()
    return figure


def plot_dataset_example(
    sample: Mapping[str, Any],
    rgb_indices: Sequence[int],
    *,
    ignore_index: int = -1,
) -> Any:
    """Plot an HLS RGB composite beside its binary burn-scar label."""

    mask = sample["mask"].detach().cpu().numpy()
    figure, axes = plt.subplots(1, 2, figsize=(9, 4))
    _show_rgb(axes[0], sample, rgb_indices, "HLS RGB composite (display stretch)")
    axes[1].imshow(
        np.ma.masked_where(mask == ignore_index, mask),
        cmap=_mask_colormap(),
        vmin=0,
        vmax=1,
    )
    axes[1].set_title("Reference: 0 unburned, 1 burn")
    axes[1].axis("off")
    figure.tight_layout()
    return figure


def plot_metric_bars(
    summaries: Sequence[Mapping[str, Any]],
    metric: str = "val_miou",
    *,
    title: str | None = None,
) -> Any:
    """Plot only available metric values; missing experiments remain absent."""

    available = [(row.get("label", row.get("strategy")), row.get(metric)) for row in summaries]
    available = [(label, value) for label, value in available if value is not None]
    figure, axis = plt.subplots(figsize=(8, 4))
    if available:
        labels, values = zip(*available)
        bars = axis.bar(labels, values, color="#4267ac")
        axis.bar_label(bars, fmt="%.3f", padding=3)
        if metric in {"val_miou", "burn_iou", "f1", "precision", "recall", "pixel_accuracy"}:
            axis.set_ylim(0, 1)
        axis.tick_params(axis="x", rotation=20)
    else:
        axis.text(0.5, 0.5, "No saved values available", ha="center", va="center", transform=axis.transAxes)
        axis.set_xticks([])
    axis.set_ylabel(metric.replace("_", " "))
    axis.set_title(title or f"Strategy comparison: {metric.replace('_', ' ')}")
    axis.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    return figure


def plot_trainable_parameters(summaries: Sequence[Mapping[str, Any]]) -> Any:
    """Plot available trainable-parameter counts on a logarithmic axis."""

    available = [
        (row.get("label", row.get("strategy")), row.get("trainable_parameters"))
        for row in summaries
        if row.get("trainable_parameters") is not None
    ]
    figure, axis = plt.subplots(figsize=(8, 4))
    if available:
        labels, values = zip(*available)
        bars = axis.bar(labels, values, color="#d97706")
        count_labels = [
            f"{value / 1e6:.2f}M" if value >= 1e6 else f"{value / 1e3:.2f}K"
            for value in values
        ]
        axis.bar_label(bars, labels=count_labels, padding=3)
        axis.set_yscale("log")
        axis.tick_params(axis="x", rotation=20)
    else:
        axis.text(
            0.5,
            0.5,
            "Run model inspection to populate parameter counts",
            ha="center",
            va="center",
            transform=axis.transAxes,
        )
        axis.set_xticks([])
    axis.set_ylabel("Trainable parameters (log scale)")
    axis.set_title("Optimization footprint")
    axis.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    return figure


def plot_loss_curves(curves: Mapping[str, Mapping[str, list[dict[str, float]]]]) -> Any:
    """Plot available train/validation loss series for all strategies."""

    figure, axes = plt.subplots(1, 2, figsize=(11, 4))
    found = False
    for strategy, scalars in curves.items():
        label = STRATEGY_LABELS.get(strategy, strategy)
        for axis, tag, split in (
            (axes[0], "train/loss", "train"),
            (axes[1], "val/loss", "validation"),
        ):
            points = scalars.get(tag, [])
            if points:
                found = True
                axis.plot(
                    [point["step"] for point in points],
                    [point["value"] for point in points],
                    label=label,
                )
            axis.set_title(f"{split.title()} loss")
            axis.set_xlabel("logged training step")
            axis.set_ylabel("cross-entropy")
            axis.grid(alpha=0.25)
    if found:
        for axis in axes:
            if axis.lines:
                axis.legend()
    else:
        for axis in axes:
            axis.text(
                0.5,
                0.5,
                "No saved loss logs available",
                ha="center",
                va="center",
                transform=axis.transAxes,
            )
    figure.tight_layout()
    return figure


def plot_prediction_comparison(
    rgb: Any,
    target: Any,
    predictions: Mapping[str, Any],
    *,
    ignore_index: int = -1,
) -> Any:
    """Compare reference and available strategy predictions on one image."""

    items = [("HLS RGB", rgb), ("Reference", target), *predictions.items()]
    figure, axes = plt.subplots(1, len(items), figsize=(4 * len(items), 4), squeeze=False)
    colormap = _mask_colormap()
    for axis, (title, image) in zip(axes[0], items):
        if title == "HLS RGB":
            axis.imshow(image)
        else:
            array = np.asarray(image)
            axis.imshow(
                np.ma.masked_where(np.asarray(target) == ignore_index, array),
                cmap=colormap,
                vmin=0,
                vmax=1,
            )
        axis.set_title(title)
        axis.axis("off")
    figure.tight_layout()
    return figure


def plot_efficiency_tradeoff(
    summaries: Sequence[Mapping[str, Any]],
    *,
    x_metric: str = "trainable_parameters",
    y_metric: str = "val_miou",
) -> Any:
    """Plot performance against an available compute or parameter proxy."""

    available = [row for row in summaries if row.get(x_metric) is not None and row.get(y_metric) is not None]
    figure, axis = plt.subplots(figsize=(7, 4.5))
    if available:
        for row in available:
            axis.scatter(row[x_metric], row[y_metric], s=70)
            axis.annotate(
                row.get("label", row["strategy"]),
                (row[x_metric], row[y_metric]),
                xytext=(5, 5),
                textcoords="offset points",
            )
        if x_metric.endswith("parameters"):
            axis.set_xscale("log")
        axis.set_ylim(0, 1)
    else:
        axis.text(
            0.5,
            0.5,
            "No strategies have both values available",
            ha="center",
            va="center",
            transform=axis.transAxes,
        )
    axis.set_xlabel(x_metric.replace("_", " "))
    axis.set_ylabel(y_metric.replace("_", " "))
    axis.set_title("Performance–efficiency trade-off")
    axis.grid(alpha=0.25)
    figure.tight_layout()
    return figure


def plot_embedding_heatmap(
    matrix: Any,
    *,
    sample_labels: Sequence[str] | None = None,
    max_samples: int = 30,
    max_dimensions: int = 128,
    title: str = "Prithvi-EO embedding values",
) -> Any:
    """Plot a legible subset of images × learned embedding dimensions."""

    array = validate_embedding_matrix(matrix)
    if max_samples < 1 or max_dimensions < 1:
        raise ValueError("max_samples and max_dimensions must be positive")
    row_indices = np.linspace(0, array.shape[0] - 1, min(max_samples, array.shape[0]), dtype=int)
    column_indices = np.linspace(0, array.shape[1] - 1, min(max_dimensions, array.shape[1]), dtype=int)
    subset = array[np.ix_(row_indices, column_indices)]
    limit = float(np.percentile(np.abs(subset), 99))
    limit = limit if limit > 0 else 1.0
    figure, axis = plt.subplots(figsize=(12, max(4, 0.22 * len(row_indices))))
    image = axis.imshow(
        subset,
        aspect="auto",
        cmap="coolwarm",
        vmin=-limit,
        vmax=limit,
        interpolation="nearest",
    )
    axis.set_title(title)
    axis.set_xlabel("Sampled embedding dimension")
    axis.set_ylabel("Satellite image")
    tick_positions = np.linspace(0, len(column_indices) - 1, min(9, len(column_indices)), dtype=int)
    axis.set_xticks(tick_positions, [str(column_indices[position]) for position in tick_positions])
    if sample_labels is not None:
        if len(sample_labels) != array.shape[0]:
            raise ValueError("sample_labels length must match the number of embedding rows")
        labels = [Path(str(sample_labels[index])).name[:28] for index in row_indices]
        axis.set_yticks(range(len(row_indices)), labels, fontsize=7)
    else:
        axis.set_yticks(range(len(row_indices)), [str(index) for index in row_indices], fontsize=7)
    figure.colorbar(image, ax=axis, label="Embedding value", fraction=0.025, pad=0.02)
    figure.tight_layout()
    return figure


def plot_tsne(
    result: TSNEResult | Any,
    *,
    metadata: Any | None = None,
    color_by: str | None = None,
    title: str = "t-SNE projection of Prithvi-EO embeddings",
) -> Any:
    """Plot one point per image, optionally colored by genuine sample metadata."""

    coordinates = result.coordinates if isinstance(result, TSNEResult) else result
    coordinates = np.asarray(coordinates, dtype=float)
    if coordinates.ndim != 2 or coordinates.shape[1] != 2 or not np.isfinite(coordinates).all():
        raise ValueError(f"Expected finite t-SNE coordinates with shape (n, 2); received {coordinates.shape}")
    figure, axis = plt.subplots(figsize=(8, 6))
    if color_by is None:
        axis.scatter(
            coordinates[:, 0],
            coordinates[:, 1],
            s=34,
            alpha=0.8,
            color="#4267ac",
            edgecolor="white",
            linewidth=0.35,
        )
    else:
        if metadata is None:
            raise ValueError("metadata is required when color_by is specified")
        frame = pd.DataFrame(metadata)
        if len(frame) != len(coordinates):
            raise ValueError("metadata rows must match t-SNE coordinates")
        if color_by not in frame.columns:
            raise KeyError(f"Metadata column {color_by!r} is unavailable; choose from {list(frame.columns)}")
        values = frame[color_by]
        if pd.api.types.is_numeric_dtype(values) and values.nunique(dropna=True) > 12:
            points = axis.scatter(
                coordinates[:, 0],
                coordinates[:, 1],
                c=values,
                cmap="viridis",
                s=36,
                alpha=0.85,
                edgecolor="white",
                linewidth=0.3,
            )
            figure.colorbar(points, ax=axis, label=color_by)
        else:
            categories = list(pd.unique(values.dropna()))
            palette = plt.get_cmap("tab10")
            for index, category in enumerate(categories):
                selected = values == category
                axis.scatter(
                    coordinates[selected, 0],
                    coordinates[selected, 1],
                    s=36,
                    alpha=0.82,
                    label=str(category),
                    color=palette(index % 10),
                    edgecolor="white",
                    linewidth=0.3,
                )
            missing = values.isna()
            if missing.any():
                axis.scatter(
                    coordinates[missing, 0],
                    coordinates[missing, 1],
                    s=36,
                    alpha=0.7,
                    label="missing",
                    color="#9ca3af",
                )
            axis.legend(title=color_by, bbox_to_anchor=(1.02, 1), loc="upper left", frameon=False)
    axis.set_title(title)
    axis.set_xlabel("t-SNE coordinate 1 (arbitrary units)")
    axis.set_ylabel("t-SNE coordinate 2 (arbitrary units)")
    axis.grid(alpha=0.2)
    figure.tight_layout()
    return figure
