"""Plotting helpers shared by the Prithvi-EO course notebooks.

Data loading, validation, model execution, and numerical transformations live
in :mod:`utils`.  This module contains only figure construction and saving, so
the computational utilities remain readable and usable in non-graphical jobs.
"""

from __future__ import annotations

from bisect import bisect_right
from pathlib import Path
import json
from typing import Any, Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import ConnectionPatch, FancyArrowPatch, FancyBboxPatch, Patch, Rectangle

from utils.config import STRATEGY_LABELS
from utils.embed import TSNEResult
from utils.utils import component_training_status, pca_rgb, rgb_from_sample, trace_activations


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
    axis.set_title("Trainable parameter per adaptation strategy")
    axis.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    return figure


def _loss_by_epoch(
    scalars: Mapping[str, list[dict[str, float]]],
    tag: str,
) -> tuple[list[int], list[float]]:
    """Return one loss value for each completed epoch.

    Current runs already log ``train/loss`` once per epoch. Older saved runs
    contain step-sampled training loss, so use validation epoch-end steps to
    combine those samples into one mean per epoch before plotting them.
    """

    points = scalars.get(tag, [])
    if not points:
        return [], []

    epoch_ends = [point["step"] for point in scalars.get("val/loss", [])]
    if tag != "train/loss" or not epoch_ends:
        epochs = list(range(1, len(points) + 1))
        return epochs, [point["value"] for point in points]

    values: list[float] = []
    previous_end = -1
    for epoch_end in epoch_ends:
        epoch_values = [
            point["value"]
            for point in points
            if previous_end < point["step"] <= epoch_end
        ]
        if epoch_values:
            values.append(float(np.mean(epoch_values)))
        previous_end = epoch_end

    return list(range(1, len(values) + 1)), values


def plot_loss_curves(curves: Mapping[str, Mapping[str, list[dict[str, float]]]]) -> Any:
    """Plot one train/validation loss value per completed epoch."""

    figure, axes = plt.subplots(1, 2, figsize=(11, 4))
    found = False
    missing_epochs = [False, False]
    for strategy, scalars in curves.items():
        label = STRATEGY_LABELS.get(strategy, strategy)
        epoch_points = scalars.get("epoch", [])
        epoch_steps = [point["step"] for point in epoch_points]
        epoch_values = [point["value"] + 1 for point in epoch_points]
        for axis_index, (axis, tag, split) in enumerate(
            (
                (axes[0], "train/loss", "train"),
                (axes[1], "val/loss", "validation"),
            )
        ):
<<<<<<< Updated upstream
            points = scalars.get(tag, [])
            if points:
                epochs = [
                    bisect_right(epoch_steps, point["step"]) - 1
                    for point in points
                ]
                available = [
                    (epoch_values[index], point["value"])
                    for index, point in zip(epochs, points)
                    if index >= 0
                ]
                if available:
                    found = True
                    axis.plot(
                        [epoch for epoch, _ in available],
                        [value for _, value in available],
                        label=label,
                    )
                if len(available) != len(points):
                    missing_epochs[axis_index] = True
=======
            epochs, values = _loss_by_epoch(scalars, tag)
            if values:
                found = True
                axis.plot(epochs, values, label=label)
>>>>>>> Stashed changes
            axis.set_title(f"{split.title()} loss")
            axis.set_xlabel("epoch")
            axis.set_ylabel("cross-entropy")
            axis.grid(alpha=0.25)
    if found:
        for axis in axes:
            if axis.lines:
                axis.legend()
<<<<<<< Updated upstream
    if found:
        for axis, missing in zip(axes, missing_epochs):
            if missing:
                axis.text(
                    0.02,
                    0.98,
                    "Some loss events lack epoch metadata and were omitted",
                    ha="left",
                    va="top",
                    fontsize=8,
                    transform=axis.transAxes,
                )
=======
                final_epoch = max(int(max(line.get_xdata())) for line in axis.lines)
                axis.set_xlim(1, final_epoch)
                tick_step = max(1, (final_epoch + 9) // 10)
                integer_ticks = list(range(tick_step, final_epoch + 1, tick_step))
                if integer_ticks[-1] != final_epoch:
                    integer_ticks.append(final_epoch)
                axis.set_xticks(integer_ticks)
>>>>>>> Stashed changes
    else:
        for axis, missing in zip(axes, missing_epochs):
            axis.text(
                0.5,
                0.5,
                (
                    "Loss events lack epoch metadata"
                    if missing
                    else "No saved loss logs available"
                ),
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


def plot_tsne(
    panels: Sequence[tuple[str, TSNEResult | Any, Sequence[Any] | None]],
    *,
    cmap: str = "viridis",
    color_label: str | None = None,
    title: str | None = None,
) -> Any:
    """Plot one or more t-SNE projections side by side.

    Each panel is ``(title, result_or_coordinates, values)``. ``values`` holds
    one genuine metadata value per point (or ``None`` for a single colour).
    Numeric values with many levels share one colour scale and colour bar across
    panels; other values become categories with consistent colours and a legend.
    """

    prepared = []
    for panel_title, result, values in panels:
        coordinates = np.asarray(result.coordinates if isinstance(result, TSNEResult) else result, dtype=float)
        if coordinates.ndim != 2 or coordinates.shape[1] != 2 or not np.isfinite(coordinates).all():
            raise ValueError(f"Expected finite t-SNE coordinates with shape (n, 2); received {coordinates.shape}")
        series = None if values is None else pd.Series(list(values))
        if series is not None and len(series) != len(coordinates):
            raise ValueError(f"{panel_title}: values must match the number of t-SNE points")
        prepared.append((panel_title, coordinates, series))

    colored = [series for _, _, series in prepared if series is not None]
    continuous = bool(colored) and all(
        pd.api.types.is_numeric_dtype(series) and series.nunique(dropna=True) > 12 for series in colored
    )
    if continuous:
        combined = pd.concat(colored)
        limits = (float(combined.min()), float(combined.max()))
    categories = [] if continuous else list(pd.unique(pd.concat(colored).dropna())) if colored else []
    palette = plt.get_cmap("tab10")

    figure, axes = plt.subplots(1, len(prepared), figsize=(5.4 * len(prepared), 5), squeeze=False, layout="constrained")
    mappable = None
    for axis, (panel_title, coordinates, series) in zip(axes[0], prepared):
        size = 30 if len(coordinates) <= 2000 else 6
        style = {"s": size, "alpha": 0.85, "linewidth": 0.25 if size > 10 else 0}
        if series is None:
            axis.scatter(coordinates[:, 0], coordinates[:, 1], color="#4267ac", edgecolor="white", **style)
        elif continuous:
            order = np.argsort(series.fillna(-np.inf).to_numpy())  # draw high values last so they stay visible
            mappable = axis.scatter(
                coordinates[order, 0], coordinates[order, 1], c=series.to_numpy()[order], cmap=cmap,
                vmin=limits[0], vmax=limits[1], edgecolor="#6b7280", plotnonfinite=True, **style,
            )
        else:
            for index, category in enumerate(categories):
                chosen = (series == category).to_numpy()
                axis.scatter(coordinates[chosen, 0], coordinates[chosen, 1], label=str(category),
                             color=palette(index % 10), edgecolor="white", **style)
            missing = series.isna().to_numpy()
            if missing.any():
                axis.scatter(coordinates[missing, 0], coordinates[missing, 1], label="missing", color="#9ca3af", **style)
        axis.set_title(f"{panel_title}\n({len(coordinates):,} points)")
        axis.set_xlabel("t-SNE coordinate 1")
        axis.set_ylabel("t-SNE coordinate 2")
        axis.grid(alpha=0.2)
    if mappable is not None:
        figure.colorbar(mappable, ax=axes[0].tolist(), label=color_label, shrink=0.9)
    elif categories:
        axes[0, -1].legend(title=color_label, bbox_to_anchor=(1.02, 1), loc="upper left", frameon=False, markerscale=2)
    if title:
        figure.suptitle(title)
    return figure


# ---------------------------------------------------------------------------
# Pipeline figures: one real batch through the model, and the four strategies
# ---------------------------------------------------------------------------

# One colour code for every pipeline figure: outline/text colour and a light fill.
STATUS_COLORS = {"frozen": "#64748b", "trainable": "#e8710a", "lora": "#7c3aed", "none": "#9ca3af", "data": "#374151"}
STATUS_FILLS = {"frozen": "#e2e8f0", "trainable": "#fde4cc", "lora": "#ece3fd", "none": "#ffffff", "data": "#f3f4f6"}
STATUS_LEGEND = {
    "frozen": "frozen (pretrained, not updated)",
    "trainable": "trainable",
    "lora": "LoRA adapter (trainable)",
    "none": "no parameters",
}
HIGHLIGHT = "#00b4d8"

# Strategy pathways for the data-free schematic; its parameter counts come from
# configs/parameter_counts.json.
_SCHEMATIC_STATUS = {
    "linear_probe": {"backbone": "frozen", "decoder": "none", "head": "trainable"},
    "frozen_nonlinear": {"backbone": "frozen", "decoder": "trainable", "head": "trainable"},
    "lora": {"backbone": "lora", "decoder": "trainable", "head": "trainable"},
    "full_finetuning": {"backbone": "trainable", "decoder": "trainable", "head": "trainable"},
}


def _stretch(array: Any) -> Any:
    low, high = np.percentile(array, (2, 98), axis=(0, 1))
    return np.clip((array - low) / np.maximum(high - low, 1e-6), 0, 1)


def _shape_text(shape: Any) -> str:
    return shape if isinstance(shape, str) else str(tuple(shape))


def _style_stage(axis: Any, name: str, status: str, shape: Any = None, caption: str | None = None) -> None:
    """Stage-name box above a panel, the batch shape in monospace below, then a caption."""

    axis.set_xticks([])
    axis.set_yticks([])
    color = STATUS_COLORS[status]
    for spine in axis.spines.values():
        spine.set_edgecolor(color)
        spine.set_linewidth(2)
        spine.set_linestyle("--" if status == "none" else "-")
    axis.set_title(
        name, fontsize=10, color="#111827", pad=8,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": STATUS_FILLS[status], "edgecolor": color,
              "linewidth": 1.4, "linestyle": "--" if status == "none" else "-"},
    )
    offset = -4
    if shape is not None:
        axis.annotate(_shape_text(shape), (0.5, 0), xycoords="axes fraction", xytext=(0, offset),
                      textcoords="offset points", ha="center", va="top", family="monospace", fontsize=9,
                      color="#111827", annotation_clip=False)
        offset -= 14
    if caption:
        axis.annotate(caption, (0.5, 0), xycoords="axes fraction", xytext=(0, offset), textcoords="offset points",
                      ha="center", va="top", fontsize=9, color="#4b5563", style="italic", annotation_clip=False)


def _place_row(figure: Any, panels: Sequence[tuple[str, float, float, float]], y_center: float,
               *, left: float = 0.45, right: float = 0.45) -> dict[str, Any]:
    """Create axes for ``(key, width, height, gap_after)`` panels (inches), centred on ``y_center``.

    The row shrinks uniformly if it would not fit the figure width.
    """

    fig_w, fig_h = figure.get_size_inches()
    total = sum(width + gap for _, width, _, gap in panels) - panels[-1][3]
    scale = min(1.0, (fig_w - left - right) / total)
    x = left
    axes = {}
    for key, width, height, gap in panels:
        width, height = width * scale, height * scale
        axes[key] = figure.add_axes([x / fig_w, (y_center - height / 2) / fig_h, width / fig_w, height / fig_h])
        x += width + gap * scale
    return axes


def _box(axis: Any) -> tuple[float, float, float, float]:
    position = axis.get_position()
    return position.x0, position.y0, position.x1, position.y1


def _arrow(figure: Any, start: tuple[float, float], end: tuple[float, float], *,
           color: str = "#374151", style: str = "-", label: str | None = None, label_offset: float = 0.012) -> None:
    figure.add_artist(FancyArrowPatch(start, end, transform=figure.transFigure, arrowstyle="-|>",
                                      mutation_scale=14, color=color, linewidth=1.6, linestyle=style))
    if label:
        figure.text((start[0] + end[0]) / 2, (start[1] + end[1]) / 2 + label_offset, label, ha="center",
                    va="bottom", fontsize=9, color=color, family="monospace")


def _link(figure: Any, left_axis: Any, right_axis: Any, **kwargs: Any) -> None:
    lx0, ly0, lx1, ly1 = _box(left_axis)
    rx0, ry0, rx1, ry1 = _box(right_axis)
    y = (max(ly0, ry0) + min(ly1, ry1)) / 2
    _arrow(figure, (lx1 + 0.003, y), (rx0 - 0.003, y), **kwargs)


def _bracket(figure: Any, axes: Sequence[Any], y: float, label: str, color: str) -> float:
    """Draw a labelled span line under ``axes`` at figure height ``y``; return its centre x."""

    x0 = min(_box(axis)[0] for axis in axes)
    x1 = max(_box(axis)[2] for axis in axes)
    figure.add_artist(Line2D([x0, x0, x1, x1], [y + 0.008, y, y, y + 0.008], transform=figure.transFigure,
                             color=color, linewidth=1.8))
    figure.text((x0 + x1) / 2, y - 0.006, label, ha="center", va="top", fontsize=10, color=color, weight="bold")
    return (x0 + x1) / 2


def _highlight_patch(mask: Any, grid: tuple[int, int], ignore_index: int) -> tuple[int, int]:
    """Pick the patch with the largest burn-scar fraction (centre patch if there is no burn)."""

    rows, cols = grid
    if mask is None:
        return rows // 2, cols // 2
    height, width = mask.shape
    burn = (mask == 1).astype(float)
    burn[mask == ignore_index] = 0
    fractions = burn[: rows * (height // rows), : cols * (width // cols)].reshape(
        rows, height // rows, cols, width // cols).mean(axis=(1, 3))
    if fractions.max() <= 0:
        return rows // 2, cols // 2
    return tuple(int(value) for value in np.unravel_index(fractions.argmax(), fractions.shape))


def _draw_band_stack(axis: Any, image: Any, band_names: Sequence[str]) -> None:
    count = image.shape[0]
    step = 0.2
    for index in reversed(range(count)):  # first band in front
        offset = index * step
        band = _stretch(image[index][..., None])[..., 0]
        axis.imshow(band, cmap="gray", extent=(offset, offset + 1, offset, offset + 1), zorder=count - index)
        axis.add_patch(Rectangle((offset, offset), 1, 1, fill=False, edgecolor="white", linewidth=0.8,
                                 zorder=count - index))
        axis.text(1 + (count - 1) * step + 0.06, offset + 1 - 0.1, band_names[index], fontsize=9,
                  va="center", ha="left", color="#111827")
    axis.set_xlim(-0.03, 1 + (count - 1) * step + 1.15)
    axis.set_ylim(-0.03, 1 + (count - 1) * step + 0.03)
    axis.set_aspect("equal")


def _draw_encoder(axis: Any, blocks: int, status: str) -> tuple[float, float]:
    """Draw ``blocks`` stacked transformer layers; return data coords of the kept (last) layer's right edge."""

    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1)
    color, fill = STATUS_COLORS["frozen" if status == "lora" else status], STATUS_FILLS["frozen" if status == "lora" else status]
    bottom, top = 0.04, 0.96
    pitch = (top - bottom) / blocks
    width = 0.66 if status == "lora" else 0.84
    for index in range(blocks):
        y = bottom + index * pitch
        last = index == blocks - 1
        axis.add_patch(Rectangle((0.08, y + pitch * 0.12), width, pitch * 0.76,
                                 facecolor=color if last else fill, edgecolor=color, linewidth=0.8,
                                 hatch=None if (last or status == "trainable") else "////"))
        if status == "lora":
            axis.add_patch(Rectangle((0.08 + width + 0.03, y + pitch * 0.18), 0.17, pitch * 0.64,
                                     facecolor=STATUS_COLORS["lora"], edgecolor="none"))
    if status == "lora":
        axis.text(0.08 + width + 0.115, bottom - 0.005, "A·B", ha="center", va="top", fontsize=9,
                  color=STATUS_COLORS["lora"], weight="bold")
    axis.text(0.08 + width / 2, 0.5, f"{blocks} transformer\nblocks\n(attention + MLP)", ha="center", va="center",
              fontsize=9, bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "edgecolor": "none", "alpha": 0.9})
    axis.text(0.08 + width / 2, top - pitch / 2, f"block {blocks}", ha="center", va="center", fontsize=7,
              color="white", weight="bold")
    return 1.0, top - pitch / 2


def plot_batch_trace(
    task: Any,
    batch: Mapping[str, Any],
    rgb_indices: Sequence[int] = (2, 1, 0),
    sample: int = 0,
    strategy_name: str | None = None,
    *,
    band_names: Sequence[str] | None = None,
    class_names: Sequence[str] = ("unburned", "burn scar"),
    ignore_index: int = -1,
    weights_note: str | None = None,
) -> Any:
    """Show one real batch moving through a TerraTorch Prithvi-EO segmentation model.

    Every image panel is a real activation captured with forward hooks during a
    single inference pass over ``batch["image"]``; every shape label is read from
    those tensors (whole batch), while pictures show sample ``sample`` only.
    High-dimensional features (1024 or 128 channels) are shown as their first
    three principal components mapped to RGB. Panel outlines use one colour code:
    blue-gray = frozen, orange = trainable, purple = LoRA adapters, dashed = no
    parameters, derived from the model's ``requires_grad`` flags.
    """

    image = batch["image"]
    trace = trace_activations(task, image, sample, mask=batch.get("mask"), ignore_index=ignore_index)
    status = component_training_status(task)
    batch_size = trace["image_shape"][0]
    channels, height, width = trace["image"].shape
    band_names = list(band_names) if band_names is not None else [f"band {index}" for index in range(channels)]
    rgb = _stretch(trace["image"][list(rgb_indices)].transpose(1, 2, 0))
    grid_channels, grid_rows, grid_cols = trace["grid"].shape
    n_patches = grid_rows * grid_cols
    sequence = trace["sequence"]
    n_prefix = sequence.shape[0] - n_patches if sequence is not None else 0
    patch_px = height // grid_rows
    patch_row, patch_col = _highlight_patch(trace["mask"], (grid_rows, grid_cols), ignore_index)
    patch_index = patch_row * grid_cols + patch_col
    backbone = status["backbone"]
    backbone_outline = "frozen" if backbone == "lora" else backbone

    def size(pixels: int, base: float) -> float:  # log-scaled panel size: 224 → base, 14 → ~half
        return base * np.log2(pixels) / np.log2(height)

    figure = plt.figure(figsize=(20, 11))
    fig_w, fig_h = figure.get_size_inches()

    # ---- Row 1: input → patches → tokens → encoder → neck -----------------------------------
    base = 2.3
    grid_size = size(grid_rows, base)
    row1 = _place_row(figure, [
        ("rgb", base, base, 0.25),
        ("bands", 2.2, base, 0.75),
        ("patchify", base, base, 0.7),
        ("token", 0.3, base, 0.75),
        ("sequence", 2.4, base, 0.75),
        ("encoder", 1.9, 2.6, 1.9),
        ("grid", grid_size, grid_size, 0.0),
    ], y_center=8.3)

    axis = row1["rgb"]
    axis.imshow(rgb)
    _style_stage(axis, "Input (display RGB)", "data", caption="2–98% stretch,\ndisplay only")

    axis = row1["bands"]
    _draw_band_stack(axis, trace["image"], band_names)
    _style_stage(axis, f"What the model sees:\n{channels} normalized bands", "data", trace["image_shape"])
    for spine in axis.spines.values():
        spine.set_visible(False)

    _link(figure, row1["bands"], row1["patchify"])

    axis = row1["patchify"]
    axis.imshow(rgb)
    for edge in range(1, grid_rows):
        axis.axhline(edge * patch_px - 0.5, color="white", linewidth=0.5, alpha=0.7)
    for edge in range(1, grid_cols):
        axis.axvline(edge * patch_px - 0.5, color="white", linewidth=0.5, alpha=0.7)
    axis.add_patch(Rectangle((patch_col * patch_px - 0.5, patch_row * patch_px - 0.5), patch_px, patch_px,
                             fill=False, edgecolor=HIGHLIGHT, linewidth=2.5))
    _style_stage(axis, f"Patchify: {grid_rows}×{grid_cols} patches\nof {patch_px}×{patch_px} px",
                 backbone_outline, trace["patch_shape"], f"one patch → one token\n(highlighted: patch #{patch_index})")

    axis = row1["token"]
    if trace["patch_tokens"] is not None:
        vector = trace["patch_tokens"][patch_index][:, None]
        limit = np.percentile(np.abs(vector), 98)
        axis.imshow(vector, aspect="auto", cmap="RdBu_r", vmin=-limit, vmax=limit, interpolation="nearest")
    _style_stage(axis, "token", backbone_outline, caption=f"{trace['patch_shape'][-1]}\nnumbers")
    for spine in axis.spines.values():
        spine.set_edgecolor(HIGHLIGHT)
    figure.add_artist(ConnectionPatch(
        xyA=((patch_col + 1) * patch_px, (patch_row + 0.5) * patch_px), coordsA=row1["patchify"].transData,
        xyB=(0, 0.5), coordsB=row1["token"].transAxes, arrowstyle="-|>", mutation_scale=14,
        color=HIGHLIGHT, linewidth=1.8))

    axis = row1["sequence"]
    if sequence is not None:
        limit = np.percentile(np.abs(sequence), 98)
        axis.imshow(sequence.T, aspect="auto", cmap="RdBu_r", vmin=-limit, vmax=limit, interpolation="nearest")
        for prefix in range(n_prefix):
            axis.add_patch(Rectangle((prefix - 0.5, -0.5), 1, sequence.shape[1], fill=False,
                                     edgecolor="#111827", linewidth=2))
        axis.add_patch(Rectangle((n_prefix + patch_index - 0.5, -0.5), 1, sequence.shape[1], fill=False,
                                 edgecolor=HIGHLIGHT, linewidth=2))
    _style_stage(axis, f"Token sequence\n({n_patches} patches + {n_prefix} CLS)", backbone_outline,
                 trace["sequence_shape"], "the image is now a sequence\n(columns = tokens, rows = features;\nleft = CLS, cyan = patch #" + str(patch_index) + ")")
    _link(figure, row1["token"], row1["sequence"])

    axis = row1["encoder"]
    kept_x, kept_y = _draw_encoder(axis, trace["n_blocks"], backbone)
    encoder_caption = {"frozen": "frozen: weights not updated", "trainable": "all weights train",
                       "lora": "base frozen, adapters train"}.get(backbone, "")
    _style_stage(axis, "Encoder: Prithvi-EO ViT", backbone_outline, trace["encoder_shape"],
                 f"{encoder_caption}\nreturns all {trace['n_blocks']} block outputs")
    for spine in axis.spines.values():
        spine.set_visible(False)
    _link(figure, row1["sequence"], row1["encoder"])

    indices = trace["selected_indices"]
    selected = f"SelectIndices({indices})" if indices is not None else trace["neck"][0][0]
    figure.add_artist(ConnectionPatch(
        xyA=(kept_x, kept_y), coordsA=axis.transData, xyB=(0, 0.5), coordsB=row1["grid"].transAxes,
        arrowstyle="-|>", mutation_scale=14, color="#374151", linewidth=1.6))
    ex1, ey1 = _box(axis)[2], figure.transFigure.inverted().transform(axis.transData.transform((kept_x, kept_y)))[1]
    gx0 = _box(row1["grid"])[0]
    figure.text((ex1 + gx0) / 2, ey1 + 0.012, f"{selected}\nkeeps block {trace['n_blocks']} only\n"
                f"→ {trace['neck'][0][1]}", ha="center", va="bottom", fontsize=9, family="monospace",
                color="#374151")

    axis = row1["grid"]
    axis.imshow(pca_rgb(trace["grid"]), interpolation="nearest")
    _style_stage(axis, "ReshapeTokensToImage", status["neck"], trace["grid_shape"],
                 f"CLS dropped;\n{n_patches} tokens → {grid_rows}×{grid_cols} grid\n"
                 f"{grid_channels} channels shown\nas 3 PCA colors")

    # ---- Row 2: decoder → head logits → probability → prediction vs reference -------------
    small = 1.75
    decoder_panels: list[tuple[str, float, float, float]] = []
    if trace["decoder_stages"]:
        for index, stage in enumerate(trace["decoder_stages"]):
            side = size(stage.shape[-1], base)
            decoder_panels.append((f"decoder_{index}", side, side, 0.45))
    else:
        decoder_panels.append(("decoder_0", grid_size, grid_size, 0.45))
    decoder_panels[-1] = (*decoder_panels[-1][:3], 0.6)
    row2 = _place_row(figure, [
        *decoder_panels,
        ("logit_0", small, small, 0.12),
        ("logit_1", small, small, 0.08),
        ("logit_bar", 0.12, small, 0.75),
        ("probability", small, small, 0.08),
        ("probability_bar", 0.12, small, 0.75),
        ("prediction", small, small, 0.3),
        ("reference", small, small, 0.0),
    ], y_center=4.1, left=0.9)

    decoder_status = status["decoder"]
    decoder_keys = [key for key, *_ in decoder_panels]
    if trace["decoder_stages"]:
        previous = grid_rows
        for index, (key, stage) in enumerate(zip(decoder_keys, trace["decoder_stages"])):
            axis = row2[key]
            axis.imshow(pca_rgb(stage, period=stage.shape[-1] // grid_rows), interpolation="nearest")
            factor = stage.shape[-1] // previous
            _style_stage(axis, f"Up-block {index + 1}", decoder_status, trace["decoder_stage_shapes"][index],
                         f"×{factor} upsample\n{previous}→{stage.shape[-1]}")
            previous = stage.shape[-1]
            if index:
                _link(figure, row2[decoder_keys[index - 1]], axis)
        decoder_label = (f"Decoder: {trace['decoder_name']} learns to upsample "
                         f"{grid_rows}→{trace['decoder_stages'][-1].shape[-1]}\n"
                         f"({trace['decoder_stages'][-1].shape[0]} channels as 3 PCA colors, repeating "
                         f"upsampling pattern removed)")
    else:
        axis = row2[decoder_keys[0]]
        axis.imshow(pca_rgb(trace["grid"]), interpolation="nearest")
        _style_stage(axis, trace["decoder_name"], decoder_status, trace["decoder_shape"],
                     "pass-through\n(no parameters)")
        decoder_label = f"Decoder:\n{trace['decoder_name']}"

    head = trace["head"]
    head_in = trace["decoder_stages"][-1].shape[0] if trace["decoder_stages"] else grid_channels
    limit = max(float(np.percentile(np.abs(head), 99)), 1e-6)
    norm = TwoSlopeNorm(vcenter=0, vmin=-limit, vmax=limit)
    for index in range(2):
        axis = row2[f"logit_{index}"]
        mappable = axis.imshow(head[index], cmap="RdBu_r", norm=norm, interpolation="nearest")
        _style_stage(axis, f"Head logit:\n“{class_names[index]}”", status["head"],
                     trace["head_shape"] if index == 0 else None,
                     f"1×1 conv: {head_in} → {head.shape[0]}" if index == 0 else
                     (f"then bilinear resize\n→ {trace['logits_shape']}"
                      if tuple(trace["head_shape"]) != tuple(trace["logits_shape"]) else f"{head.shape[0]} logits per pixel"))
    figure.colorbar(mappable, cax=row2["logit_bar"]).ax.set_title("logit", fontsize=9)
    _link(figure, row2[decoder_keys[-1]], row2["logit_0"])

    logits = trace["logits"]
    shifted = np.exp(logits - logits.max(axis=0, keepdims=True))
    probability = shifted[1] / shifted.sum(axis=0)
    axis = row2["probability"]
    mappable = axis.imshow(probability, cmap="magma", vmin=0, vmax=1)
    _style_stage(axis, f"P({class_names[1]})", "data", trace["logits_shape"], "softmax over\nthe 2 logits")
    figure.colorbar(mappable, cax=row2["probability_bar"]).ax.tick_params(labelsize=9)
    _link(figure, row2["logit_bar"], row2["probability"])

    axis = row2["prediction"]
    overlay = rgb.copy()
    burn = trace["prediction"] == 1
    overlay[burn] = 0.45 * overlay[burn] + 0.55 * np.array([0.94, 0.36, 0.16])
    axis.imshow(overlay)
    _style_stage(axis, "Prediction (argmax)", "data", trace["prediction_shape"],
                 f"orange = {class_names[1]}")
    _link(figure, row2["probability_bar"], axis)

    axis = row2["reference"]
    if trace["mask"] is not None:
        axis.imshow(np.ma.masked_where(trace["mask"] == ignore_index, trace["mask"]), cmap=_mask_colormap(),
                    vmin=0, vmax=1, interpolation="nearest")
    _style_stage(axis, "Reference mask", "data", trace["mask_shape"], f"gray = ignored ({ignore_index})")

    # ---- Wrap arrow from the neck (row 1) to the decoder (row 2) ---------------------------
    gx1 = _box(row1["grid"])[2]
    gy = (_box(row1["grid"])[1] + _box(row1["grid"])[3]) / 2
    first = row2[decoder_keys[0]]
    fx0 = _box(first)[0]
    fy = (_box(first)[1] + _box(first)[3]) / 2
    wrap_y = 5.75 / fig_h
    right_x, left_x = 1 - 0.25 / fig_w, 0.3 / fig_w
    figure.add_artist(Line2D([gx1 + 0.004, right_x, right_x, left_x, left_x], [gy, gy, wrap_y, wrap_y, fy],
                             transform=figure.transFigure, color="#374151", linewidth=1.6))
    _arrow(figure, (left_x, fy), (fx0 - 0.004, fy))
    figure.text((left_x + right_x) / 2, wrap_y + 0.004, f"{grid_rows}×{grid_cols} feature grid "
                f"{_shape_text(trace['grid_shape'])} continues to the decoder", ha="center", va="bottom",
                fontsize=9, color="#374151", style="italic")

    # ---- Annotation bands ------------------------------------------------------------------
    band1 = 6.35 / fig_h
    _bracket(figure, [row1["rgb"], row1["bands"]], band1, "Input", STATUS_COLORS["data"])
    _bracket(figure, [row1["patchify"], row1["encoder"]], band1, "Backbone (Prithvi-EO, pretrained)",
             STATUS_COLORS[backbone])
    _bracket(figure, [row1["grid"]], band1, "Neck", STATUS_COLORS["none"])
    band2 = 2.15 / fig_h
    _bracket(figure, [row2[key] for key in decoder_keys], band2, decoder_label, STATUS_COLORS[decoder_status])
    _bracket(figure, [row2["logit_0"], row2["logit_bar"]], band2, "Prediction head (task-specific)",
             STATUS_COLORS[status["head"]])
    output_x = _bracket(figure, [row2["probability"], row2["reference"]], band2, "Output", STATUS_COLORS["data"])

    # ---- Loss and legend -------------------------------------------------------------------
    loss_text = "Cross-entropy loss (training only)\n" + f"pixels labelled {ignore_index} are ignored"
    if trace["loss"] is not None:
        loss_text += f"\nthis sample: {trace['loss']:.3f}"
    loss_y = 0.8 / fig_h
    figure.text(output_x, loss_y, loss_text, ha="center", va="center", fontsize=9.5,
                bbox={"boxstyle": "round,pad=0.45", "facecolor": "#fff7ed", "edgecolor": "#9a3412", "linestyle": "--"})
    _arrow(figure, (output_x, band2 - 0.03), (output_x, loss_y + 0.33 / fig_h), color="#9a3412", style="--")
    figure.text(output_x - 0.115, loss_y, "◀ gradients flow back only into\nthe orange / purple (trainable) parts",
                ha="right", va="center", fontsize=9.5, color="#9a3412")

    used = {backbone, status["neck"], decoder_status, status["head"]} | ({"frozen"} if backbone == "lora" else set())
    handles = [Patch(facecolor=STATUS_FILLS[key], edgecolor=STATUS_COLORS[key], linewidth=2,
                     linestyle="--" if key == "none" else "-", hatch="////" if key == "frozen" else None,
                     label=STATUS_LEGEND[key]) for key in ("frozen", "trainable", "lora", "none") if key in used]
    handles.append(Patch(facecolor="white", edgecolor=HIGHLIGHT, linewidth=2, label="the tracked patch / token"))
    handles += [Patch(facecolor="#202020", label=class_names[0]), Patch(facecolor="#ef5b2a", label=class_names[1]),
                Patch(facecolor="#d1d5db", label=f"ignored by the loss ({ignore_index})")]
    figure.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.02, 0.01), ncol=4, fontsize=9.5,
                  frameon=False, handlelength=1.8, columnspacing=1.4)

    title = "One real batch through Prithvi-EO" + (f" + {strategy_name}" if strategy_name else "")
    subtitle = (f"Showing sample {sample} of a batch of {batch_size}; shapes are for the whole batch. "
                "All pictures are real activations from this forward pass.")
    if weights_note:
        subtitle += f"\n{weights_note}"
    figure.text(0.5, 1 - 0.15 / fig_h, title, ha="center", va="top", fontsize=15, weight="bold")
    figure.text(0.5, 1 - 0.5 / fig_h, subtitle, ha="center", va="top", fontsize=10, color="#374151")
    return figure


def plot_strategy_schematic(parameter_counts: Mapping[str, Any] | str | Path) -> Any:
    """Draw the four adaptation strategies as one shared pipeline, coloured by what trains.

    Needs no data or weights. ``parameter_counts`` is the mapping from
    ``configs/parameter_counts.json`` or its path.
    """

    if isinstance(parameter_counts, (str, Path)):
        parameter_counts = json.loads(Path(parameter_counts).read_text(encoding="utf-8"))
    counts = {
        strategy: (parameter_counts[strategy]["trainable_parameters"], parameter_counts[strategy]["total_parameters"])
        for strategy in _SCHEMATIC_STATUS
    }

    def human(value: int) -> str:
        return f"{value / 1e6:.2f}M" if value >= 1e6 else f"{value / 1e3:.2f}K" if value >= 1e3 else str(value)

    figure, axis = plt.subplots(figsize=(16, 6.4))
    axis.set_xlim(0, 100)
    axis.set_ylim(-0.6, len(_SCHEMATIC_STATUS) - 0.2)
    axis.axis("off")
    height = 0.5

    def block(x: float, y: float, width: float, label: str, status: str, *, hatch: bool = False) -> None:
        axis.add_patch(FancyBboxPatch((x, y - height / 2), width, height, boxstyle="square,pad=0",
                                      facecolor=STATUS_FILLS[status], edgecolor=STATUS_COLORS[status], linewidth=2,
                                      linestyle="--" if status == "none" else "-", hatch="////" if hatch else None))
        axis.text(x + width / 2, y, label, ha="center", va="center", fontsize=10, color="#111827",
                  bbox={"boxstyle": "round,pad=0.15", "facecolor": STATUS_FILLS[status], "edgecolor": "none"}
                  if hatch else None)

    def arrow(x0: float, x1: float, y: float) -> None:
        axis.annotate("", xy=(x1, y), xytext=(x0, y),
                      arrowprops={"arrowstyle": "-|>", "color": "#374151", "linewidth": 1.4})

    for row, (strategy, pathway) in enumerate(_SCHEMATIC_STATUS.items()):
        y = len(_SCHEMATIC_STATUS) - 1 - row
        axis.text(0, y, STRATEGY_LABELS[strategy], ha="left", va="center", fontsize=11, weight="bold")
        layout = [(13, 9, "6-band\nimage", "data"), (25, 17, "Prithvi encoder ×24", pathway["backbone"]),
                  (45, 8, "neck", "none")]
        if pathway["decoder"] == "none":
            layout += [(56, 8, "Identity\n(pass-through)", "none"), (67, 6, "1×1 head", pathway["head"]),
                       (75.5, 6, "bilinear\nresize", "none")]
        else:
            layout += [(56, 11, "FCN decoder", pathway["decoder"]), (69.5, 6, "1×1 head", pathway["head"])]
        layout.append((84, 5.5, "mask", "data"))
        for index, (x, width, label, status) in enumerate(layout):
            if status == "lora":
                block(x, y, width, label, "frozen", hatch=True)
                for offset in np.linspace(x + 2, x + width - 4, 4):
                    axis.add_patch(Rectangle((offset, y + height / 2), 2.2, 0.17, facecolor=STATUS_COLORS["lora"]))
                axis.text(x + width / 2, y + height / 2 + 0.3, "A·B adapters in every block (q, v, fc1, fc2)",
                          fontsize=9, ha="center", va="center", color=STATUS_COLORS["lora"], weight="bold")
            else:
                block(x, y, width, label, status, hatch=status == "frozen")
            if index + 1 < len(layout):
                arrow(x + width + 0.2, layout[index + 1][0] - 0.2, y)
        trainable, total = counts[strategy]
        percent = 100 * trainable / total
        percent_text = f"{percent:.4f}" if percent < 0.01 else f"{percent:.3g}"
        axis.text(91, y, f"{human(trainable)} trainable\n({percent_text}% of {human(total)})",
                  ha="left", va="center", fontsize=10, color=STATUS_COLORS["trainable"] if trainable else "#374151")

    axis.text(91, len(_SCHEMATIC_STATUS) - 0.45, "Trainable parameters", ha="left", va="center", fontsize=10,
              weight="bold")
    handles = [Patch(facecolor=STATUS_FILLS[key], edgecolor=STATUS_COLORS[key], linewidth=2,
                     linestyle="--" if key == "none" else "-", hatch="////" if key == "frozen" else None,
                     label=label) for key, label in STATUS_LEGEND.items()]
    axis.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.06), ncol=4, frameon=False, fontsize=10)
    axis.set_title("Same pipeline, different parts trained", fontsize=14, weight="bold")
    figure.tight_layout()
    return figure
