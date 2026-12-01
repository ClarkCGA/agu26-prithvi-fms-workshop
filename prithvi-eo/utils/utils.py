"""Shared model, data, and activation-inspection helpers."""

from __future__ import annotations

import os
import random
from copy import deepcopy
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as functional
from jsonargparse import ArgumentParser
from lightning.pytorch import LightningDataModule, LightningModule
from terratorch.tasks import SemanticSegmentationTask

from utils.config import DATA_PATH_KEYS, find_project_root, resolve_config_path


def set_reproducibility(seed: int = 42) -> None:
    """Seed Python, NumPy, and PyTorch."""

    os.environ.setdefault("PYTHONHASHSEED", str(seed))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def default_device() -> str:
    """Return the best available PyTorch device: CUDA, then Apple MPS, then CPU."""

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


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
    return {"device": default_device(), "cuda": False}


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


def training_batch(config: Mapping[str, Any], root: str | Path | None = None, device: str | None = None) -> dict[str, Any]:
    """Return one augmented, normalized training batch exactly as the task would receive it."""

    selected_device = device or default_device()
    datamodule = instantiate_datamodule(config, root=root)
    datamodule.setup("fit")
    batch = next(iter(datamodule.train_dataloader()))
    return _apply_datamodule_augmentation(datamodule, _move_to_device(batch, selected_device))


def _describe_output(value: Any) -> str:
    if isinstance(value, torch.Tensor):
        return str(tuple(value.shape))
    if hasattr(value, "output"):
        return _describe_output(value.output)
    if isinstance(value, (list, tuple)) and value:
        shapes = {_describe_output(item) for item in value}
        return f"{len(value)} × {shapes.pop()}" if len(shapes) == 1 else str([_describe_output(item) for item in value])
    return type(value).__name__


def trace_shapes(task: Any, image: Any) -> list[dict[str, str]]:
    """Record the output shape of every stage of a TerraTorch pixel-wise model."""

    model = task.model
    stages = [("Encoder (Prithvi ViT)", model.encoder)]
    stages += [(f"Neck {index + 1}: {type(module).__name__}", module) for index, module in enumerate(model.neck.children())]
    stages += [(f"Decoder: {type(model.decoder).__name__}", model.decoder), ("Segmentation head", model.head)]
    rows = [{"stage": "Input image", "output shape": str(tuple(image.shape))}]
    handles = [
        module.register_forward_hook(
            lambda _module, _inputs, output, name=name: rows.append({"stage": name, "output shape": _describe_output(output)})
        )
        for name, module in stages
    ]
    try:
        with torch.inference_mode():
            output = task(image)
    finally:
        for handle in handles:
            handle.remove()
    logits = output.output if hasattr(output, "output") else output
    rows.append({"stage": "Logits after resize to input", "output shape": str(tuple(logits.shape))})
    rows.append({"stage": "Predicted mask (argmax)", "output shape": str(tuple(logits.argmax(dim=1).shape))})
    return rows


def component_training_status(task: Any) -> dict[str, str]:
    """Classify each model component as ``frozen``, ``trainable``, ``lora`` or ``none``.

    ``lora`` means the original backbone weights are frozen but injected adapter
    weights are trainable; ``none`` means the component has no parameters.
    """

    flags: dict[str, list[bool]] = {}
    for name, parameter in task.named_parameters():
        flags.setdefault(_parameter_component(name), []).append(parameter.requires_grad)

    def status(component: str) -> str:
        values = flags.get(component, [])
        if not values:
            return "none"
        return "trainable" if any(values) else "frozen"

    backbone = status("Backbone (base)")
    if status("LoRA adapters") == "trainable" and backbone != "trainable":
        backbone = "lora"
    return {
        "backbone": backbone,
        "neck": status("Neck"),
        "decoder": status("Decoder"),
        "head": status("Prediction head"),
    }


def _first_tensor(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value
    if hasattr(value, "output"):
        return _first_tensor(value.output)
    if isinstance(value, (list, tuple)) and value:
        return _first_tensor(value[-1])
    return None


def trace_activations(
    task: Any,
    image: Any,
    sample: int = 0,
    *,
    mask: Any = None,
    ignore_index: int = -1,
) -> dict[str, Any]:
    """Run one forward pass and keep every stage's real activation for one sample.

    Shapes are recorded for the whole batch; arrays are kept (on the CPU, as
    float32 NumPy) only for ``sample`` so plotting stays cheap. Hooks are always
    removed, even if the forward pass fails. If ``mask`` is given, the sample's
    reference mask and its cross-entropy loss (ignoring ``ignore_index``) are
    returned too.
    """

    model = task.model
    encoder = model.encoder
    captured: dict[str, Any] = {}

    def keep(key: str):
        def hook(_module: Any, _inputs: Any, output: Any) -> None:
            captured[key] = output
        return hook

    def keep_input(key: str):
        def hook(_module: Any, inputs: Any) -> None:
            captured[key] = inputs[0]
        return hook

    handles = []
    if hasattr(encoder, "patch_embed"):
        handles.append(encoder.patch_embed.register_forward_hook(keep("patch_embed")))
    if hasattr(encoder, "blocks") and len(encoder.blocks):
        handles.append(encoder.blocks[0].register_forward_pre_hook(keep_input("sequence")))
    handles.append(encoder.register_forward_hook(keep("encoder")))
    neck_modules = list(model.neck.children()) if hasattr(model, "neck") else []
    for index, module in enumerate(neck_modules):
        handles.append(module.register_forward_hook(keep(f"neck_{index}")))
    decoder_stages = list(model.decoder.convs.children()) if hasattr(model.decoder, "convs") else []
    for index, module in enumerate(decoder_stages):
        handles.append(module.register_forward_hook(keep(f"decoder_stage_{index}")))
    handles.append(model.decoder.register_forward_hook(keep("decoder")))
    handles.append(model.head.register_forward_hook(keep("head")))
    try:
        with torch.inference_mode():
            output = task(image)
    finally:
        for handle in handles:
            handle.remove()
    logits = output.output if hasattr(output, "output") else output

    def array(tensor: Any) -> Any:
        return tensor[sample].detach().float().cpu().numpy()

    patch_tokens = captured.get("patch_embed")
    if isinstance(patch_tokens, torch.Tensor) and patch_tokens.dim() > 3:
        patch_tokens = patch_tokens.flatten(2).transpose(1, 2)
    grid = _first_tensor(captured[f"neck_{len(neck_modules) - 1}"]) if neck_modules else None
    sequence = captured.get("sequence")
    encoder_outputs = captured["encoder"]
    head = _first_tensor(captured["head"])
    selector = next((module for module in neck_modules if hasattr(module, "indices")), None)
    trace = {
        "image": array(image),
        "image_shape": tuple(image.shape),
        "patch_tokens": array(patch_tokens) if patch_tokens is not None else None,
        "patch_shape": tuple(patch_tokens.shape) if patch_tokens is not None else None,
        "sequence": array(sequence) if sequence is not None else None,
        "sequence_shape": tuple(sequence.shape) if sequence is not None else None,
        "n_blocks": len(encoder_outputs) if isinstance(encoder_outputs, (list, tuple)) else 1,
        "encoder_shape": _describe_output(encoder_outputs),
        "selected_indices": list(selector.indices) if selector is not None else None,
        "neck": [(type(module).__name__, _describe_output(captured[f"neck_{index}"]))
                 for index, module in enumerate(neck_modules)],
        "grid": array(grid) if grid is not None else None,
        "grid_shape": tuple(grid.shape) if grid is not None else None,
        "decoder_name": type(model.decoder).__name__,
        "decoder_stages": [array(captured[f"decoder_stage_{index}"]) for index in range(len(decoder_stages))],
        "decoder_stage_shapes": [tuple(captured[f"decoder_stage_{index}"].shape) for index in range(len(decoder_stages))],
        "decoder_shape": _describe_output(captured["decoder"]),
        "head": array(head),
        "head_shape": tuple(head.shape),
        "logits": array(logits),
        "logits_shape": tuple(logits.shape),
        "prediction": logits.argmax(dim=1)[sample].cpu().numpy(),
        "prediction_shape": tuple(logits.argmax(dim=1).shape),
        "mask": None,
        "mask_shape": None,
        "loss": None,
    }
    if mask is not None:
        target = mask[:, 0] if mask.dim() == 4 else mask
        trace["mask"] = target[sample].cpu().numpy()
        trace["mask_shape"] = tuple(target.shape)
        sample_target = target[sample : sample + 1].long()
        if (sample_target != ignore_index).any():
            trace["loss"] = float(functional.cross_entropy(
                logits[sample : sample + 1].float(), sample_target, ignore_index=ignore_index
            ))
    del output, logits
    return trace


def pca_rgb(features: Any, components: int = 3, *, period: int = 1) -> Any:
    """Project a ``(channels, height, width)`` feature map onto its top principal components.

    Returns a ``(height, width, components)`` array, each component stretched to
    0–1 (2–98 percentile) so it can be shown as an RGB image. Signs are fixed so
    each component's largest loading is positive, keeping the colors repeatable.

    ``period > 1`` first subtracts, for each position inside a repeating
    ``period × period`` tile, that position's mean over the image. Stacked stride-2
    transposed convolutions add such a fixed tile pattern (a checkerboard); removing
    it lets the PCA colours show image content instead of the upsampling grid.
    """

    channels, height, width = features.shape
    array = np.asarray(features, dtype=np.float64)
    if period > 1 and height % period == 0 and width % period == 0:
        tiles = array.reshape(channels, height // period, period, width // period, period)
        array = (tiles - tiles.mean(axis=(1, 3), keepdims=True)).reshape(channels, height, width)
    matrix = array.reshape(channels, -1).T
    matrix = matrix - matrix.mean(axis=0, keepdims=True)
    # SVD of the centred data (not eigh of its covariance): more stable, and eigh
    # was observed to return wrong eigenpairs for 1024×1024 inputs in some kernels.
    basis = np.linalg.svd(matrix, full_matrices=False)[2][:components].T
    basis *= np.sign(basis[np.abs(basis).argmax(axis=0), np.arange(basis.shape[1])])
    projected = matrix @ basis
    low, high = np.percentile(projected, (2, 98), axis=0)
    projected = np.clip((projected - low) / np.maximum(high - low, 1e-6), 0, 1)
    return projected.reshape(height, width, components)


def training_step_report(
    task: Any,
    batch: Mapping[str, Any],
    config: Mapping[str, Any],
    device: str | None = None,
) -> tuple[list[dict[str, Any]], float | None]:
    """Run one training step and report which parameters received gradients.

    ``requires_grad`` only says a parameter *may* train. This performs a real
    forward pass, cross-entropy backward pass, and configured-optimizer step, then
    counts per component the parameters whose ``.grad`` exists and is non-zero.
    The step uses float16 mixed precision on CUDA and full precision elsewhere.
    Peak GPU memory covers weights, activations, gradients, and optimizer state;
    it is measured on CUDA only and is ``None`` on other devices.
    """

    selected_device = device or default_device()
    use_cuda = selected_device.startswith("cuda")
    task = task.to(selected_device).train()
    trainable = [parameter for parameter in task.parameters() if parameter.requires_grad]
    optimizer_args = config["optimizer"]["init_args"]
    optimizer = torch.optim.AdamW(trainable, lr=optimizer_args["lr"], weight_decay=optimizer_args.get("weight_decay", 0.0))
    scaler = torch.amp.GradScaler(enabled=use_cuda)
    ignore_index = int(config["model"]["init_args"].get("ignore_index", -1))
    if use_cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    with torch.autocast(device_type="cuda" if use_cuda else "cpu", dtype=torch.float16, enabled=use_cuda):
        output = task(batch["image"])
        logits = output.output if hasattr(output, "output") else output
        loss = functional.cross_entropy(logits.float(), batch["mask"].long(), ignore_index=ignore_index)
    scaler.scale(loss).backward()

    counts: dict[str, dict[str, int]] = {}
    for name, parameter in task.named_parameters():
        component = counts.setdefault(_parameter_component(name), {"total": 0, "trainable": 0, "received": 0, "nonzero": 0})
        number = int(parameter.numel())
        component["total"] += number
        component["trainable"] += number if parameter.requires_grad else 0
        if parameter.grad is not None:
            component["received"] += number
            component["nonzero"] += int(torch.count_nonzero(parameter.grad).item())
    scaler.step(optimizer)
    scaler.update()
    peak_mb = torch.cuda.max_memory_allocated() / 2**20 if use_cuda else None
    optimizer.zero_grad(set_to_none=True)
    del optimizer

    order = ["Backbone (base)", "LoRA adapters", "Neck", "Decoder", "Prediction head", "Other task modules"]
    rows = [
        {
            "component": component,
            "parameters": counts[component]["total"],
            "requires_grad": counts[component]["trainable"],
            "received a gradient": counts[component]["received"],
            "non-zero gradient values": counts[component]["nonzero"],
        }
        for component in order
        if counts.get(component, {}).get("total")
    ]
    return rows, peak_mb


def load_checkpoint(path: str | Path, device: str | None = None) -> Any:
    """Load a TerraTorch semantic-segmentation checkpoint for inference."""

    selected_device = device or default_device()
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

    selected_device = device or default_device()
    batch = {key: (value.unsqueeze(0) if hasattr(value, "unsqueeze") else [value]) for key, value in sample.items()}
    batch = _move_to_device(batch, selected_device)
    batch = _apply_datamodule_augmentation(datamodule, batch)
    with torch.inference_mode():
        output = task(batch["image"])
        logits = output.output if hasattr(output, "output") else output
    return logits.argmax(dim=1)[0].detach().cpu().numpy()
