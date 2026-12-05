"""Embedding extraction, validation, and numerical analysis."""

from __future__ import annotations

import json
import math
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import rasterio
import torch
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

from utils.config import check_data_paths, find_project_root, resolve_config_path
from utils.utils import (
    _apply_datamodule_augmentation, _move_to_device, default_device, instantiate_model,
)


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


def instantiate_embedding_task(config: Mapping[str, Any], root: str | Path | None = None) -> Any:
    """Construct the embedding task with its output directory resolved against the repository root.

    ``EmbeddingGenerationTask`` creates ``output_dir`` on construction, so a
    relative path would otherwise appear under the notebook's working directory.
    """

    task_config = deepcopy(config)
    task_config["model"]["init_args"]["output_dir"] = str(embedding_output_directory(config, root))
    return instantiate_model(task_config)


def collect_token_embeddings(
    task: Any,
    datamodule: Any,
    *,
    layer: int = -1,
    patch_position: tuple[int, int] | None = None,
    patch_size: int = 16,
    ignore_index: int = -1,
    device: str | None = None,
) -> tuple[pd.DataFrame, Any, pd.DataFrame, Any]:
    """Collect every chip's CLS token and one patch token from one encoder layer.

    ``patch_position`` is the ``(row, col)`` of the patch in the token grid and
    defaults to the centre patch (``grid // 2`` in both directions, whose top-left
    corner is the crop's centre pixel). Returns ``(cls_table, cls_matrix,
    patch_table, patch_matrix)``: both tables hold ``file_id`` in row order, and
    ``patch_table`` adds the patch ``row``/``col`` and ``burn_fraction``, the
    burned share of that patch's valid reference-mask pixels (``NaN`` when all
    are ignored).
    """

    selected_device = device or default_device()
    datamodule.setup("predict")
    task = task.to(selected_device).eval()
    file_ids: list[str] = []
    cls_vectors: list[Any] = []
    patch_vectors: list[Any] = []
    burn_fractions: list[Any] = []
    with torch.inference_mode():
        for batch in datamodule.predict_dataloader():
            batch = _apply_datamodule_augmentation(datamodule, _move_to_device(batch, selected_device))
            tokens = task.model.encoder(batch["image"])[layer]
            grid = int(math.isqrt(tokens.shape[1] - 1))
            row, col = patch_position or (grid // 2, grid // 2)
            cls_vectors.append(tokens[:, 0].float().cpu().numpy())
            patch_vectors.append(tokens[:, 1 + row * grid + col].float().cpu().numpy())
            patch_mask = batch["mask"][:, row * patch_size:(row + 1) * patch_size, col * patch_size:(col + 1) * patch_size]
            valid = (patch_mask != ignore_index).sum(dim=(1, 2))
            burned = (patch_mask == 1).sum(dim=(1, 2))
            burn_fractions.append(torch.where(valid > 0, burned / valid.clamp(min=1), torch.nan).cpu().numpy())
            file_ids += [Path(str(name)).stem for name in batch["filename"]]
    patch_table = pd.DataFrame({"file_id": file_ids, "row": row, "col": col, "burn_fraction": np.concatenate(burn_fractions)})
    return (
        pd.DataFrame({"file_id": file_ids}), validate_embedding_matrix(np.concatenate(cls_vectors)),
        patch_table, validate_embedding_matrix(np.concatenate(patch_vectors)),
    )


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
    for column in (id_column, embedding_column):
        if column not in table.columns:
            raise KeyError(f"Embedding table has no {column!r} column")
    duplicated = table[id_column][table[id_column].duplicated()]
    if not duplicated.empty:
        raise ValueError(f"{len(duplicated)} duplicate {id_column} values, e.g. {duplicated.iloc[0]!r}")
    lengths = table[embedding_column].map(len)
    if lengths.nunique() != 1:
        raise ValueError(f"Embedding vectors have inconsistent lengths: {sorted(lengths.unique())}")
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


def read_center_crop(
    file_id: str,
    data_root: str | Path,
    crop_size: tuple[int, int],
    *,
    image_suffix: str = "_merged",
) -> np.ndarray:
    """Read the reflectance centre crop (bands × H × W) that produced an embedding."""

    matches = list(Path(data_root).glob(f"**/{Path(str(file_id)).name}.tif"))
    if not matches:
        stem = Path(str(file_id)).name.removesuffix(image_suffix)
        matches = list(Path(data_root).glob(f"**/{stem}{image_suffix}.tif"))
    with rasterio.open(matches[0]) as source:
        image = source.read().astype(np.float32)
    height, width = crop_size
    top, left = (image.shape[1] - height) // 2, (image.shape[2] - width) // 2
    return image[:, top:top + height, left:left + width]


def chip_band_means(
    file_ids: Sequence[str],
    data_root: str | Path,
    crop_size: tuple[int, int],
) -> np.ndarray:
    """Mean reflectance of every band in each chip's centre crop (n_chips × bands).

    A simple, non-learned summary of each chip, useful as a baseline for
    comparing against learned embeddings.
    """

    return np.stack([read_center_crop(file_id, data_root, crop_size).mean(axis=(1, 2))
                     for file_id in file_ids])


def cosine_neighbours(embeddings: np.ndarray, query_index: int, k: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """Indices and cosine similarities of the ``k`` nearest chips (query excluded)."""

    matrix = np.asarray(embeddings, dtype=np.float64)
    unit = matrix / np.linalg.norm(matrix, axis=1, keepdims=True)
    similarity = unit @ unit[query_index]
    order = [i for i in np.argsort(-similarity) if i != query_index][:k]
    return np.array(order), similarity[order]
