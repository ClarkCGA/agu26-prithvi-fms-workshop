# Prithvi Foundation Model Tutorials

This repository brings together tutorials and supporting code for Prithvi
foundation models. Each model area is organized as a separate top-level
folder so its notebooks, README, and model-specific code stay together.

## Model areas

- [Prithvi WxC](prithvi-wxc/README.md) — weather and climate model overview
  and two hands-on demo notebooks for inference and rollout forecasting.
- [Prithvi EO](prithvi-eo/README.md) — Earth-observation tutorials for
  burn-scar mapping and embeddings.

## Repository layout

```text
.
├── prithvi-eo/
│   ├── configs/
│   ├── notebooks/
│   ├── results/
│   ├── utils/
│   └── README.md
├── prithvi-wxc/
│   ├── PrithviWxC/
│   ├── notebooks/
│   ├── arch_main.png
│   └── README.md
├── .gitignore
├── LICENSE
├── pixi.lock
├── pixi.toml
└── README.md
```

## Requirements

You need [Pixi](https://pixi.sh) to run the tutorials. If you don't have it,
follow the [Pixi installation guide](https://pixi.sh/latest/installation/).

## Set up the environment

The EO and WxC tutorials share one environment, defined in `pixi.toml` and
pinned in `pixi.lock`. From the repository root, run:

```bash
pixi install
```

### Supported systems

| System | Pixi platform | PyTorch device |
| --- | --- | --- |
| Linux (x86-64) | `linux-64-cuda` | NVIDIA GPU (CUDA) |
| Windows (x86-64) | `win-64-cuda` | NVIDIA GPU (CUDA) |
| macOS (Apple silicon) | `osx-arm64` | Apple GPU (MPS) |

Pixi selects the right platform for your machine. Linux and Windows require an
NVIDIA driver that supports CUDA 12.9 or newer; machines without an NVIDIA GPU
and Intel Macs are not supported.

The notebooks use the GPU automatically (CUDA, then MPS, then CPU).

On Apple silicon, both EO notebooks have been run without full training, and
the WxC model has been run with random weights. The Windows environment
resolves but has not yet been tested on a Windows machine.

## Run the notebooks

From the repository root, start JupyterLab:

```bash
pixi run lab
```

Open the Jupyter URL printed in the terminal, then open a notebook from one of
the folders below.

### Prithvi EO

Notebooks are in `prithvi-eo/notebooks/`:

1. [Fine-tuning](prithvi-eo/notebooks/01_prithvi_eo_finetuning.ipynb) adapts
   the model to burn-scar mapping.
2. [Embeddings](prithvi-eo/notebooks/02_prithvi_eo_embeddings.ipynb) extracts
   and explores image embeddings.

Both use the HLS Burn Scars dataset (about 2.65 GB compressed). Follow the
download steps at the start of notebook 01 before running either one. The
pretrained weights (about 1.3 GB) download automatically when first needed.
Peak GPU memory is reported on CUDA only.

### Prithvi WxC

Notebooks are in `prithvi-wxc/notebooks/`:

1. [Basic inference](prithvi-wxc/notebooks/01-basic-inference.ipynb) runs
   zero-shot inference.
2. [Rollout forecasting](prithvi-wxc/notebooks/02-rollout-forecast.ipynb) runs
   an autoregressive forecast.

The notebooks download their sample data and weights to `prithvi-wxc/data/`.
Each uses a different weights file of about 28 GB, so allow about 60 GB of disk
space to run both. A single forward pass of the full model used about 22 GB of
memory on Apple silicon.
