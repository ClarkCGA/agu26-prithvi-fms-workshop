# Prithvi Foundation Model Tutorials

This repository brings together tutorials and supporting code for Prithvi
foundation models. Each model area is organized as a separate top-level
folder so its notebooks, README, and model-specific code stay together.

## Model areas

- [Prithvi EO](prithvi-eo/README.md) — Earth-observation tutorials for
  burn-scar mapping and embeddings.
- [Prithvi WxC](prithvi-wxc/README.md) — weather and climate model overview
  and two hands-on notebooks for inference and rollout forecasting.

## Workshop at a glance

The workshop starts with a lecture on foundation models, Prithvi EO and
Prithvi WxC, followed by hands-on work with the notebooks.

| Order | Notebook | What you do | Runs on |
| --- | --- | --- | --- |
| 1 | [EO 01 · Fine-tuning](prithvi-eo/notebooks/01_prithvi_eo_finetuning.ipynb) | Compare four ways of adapting Prithvi-EO to burn-scar mapping | Local GPU or Colab T4 |
| 2 | [EO 02 · Embeddings](prithvi-eo/notebooks/02_prithvi_eo_embeddings.ipynb) | Extract, visualize, search and probe image embeddings | Local GPU or Colab T4 |
| 3 | [WxC 01 · Basic inference](prithvi-wxc/notebooks/01-basic-inference.ipynb) | Run a global forecast, score it against baselines, and fill in a hidden region | GPU with about 24 GB of memory |
| 4 | [WxC 02 · Rollout](prithvi-wxc/notebooks/02-rollout-forecast.ipynb) | Forecast step by step and watch the error grow with lead time | GPU with about 24 GB of memory |

Every notebook runs top to bottom with its default settings. Expensive steps,
such as training and large downloads, sit behind clearly marked switches near
the top of each notebook, and saved reference results are shown when you skip
them.

### Before the workshop

The datasets and model weights are large. Download them in advance so that
the session time goes into learning:

1. Install the environment (see below) with `pixi install`.
2. Download the EO dataset (about 2.65 GB, expanding to about 5.2 GB):

   ```bash
   pixi run download-eo
   ```

3. If your machine can run Prithvi WxC (see the requirements below), download
   its sample data and both checkpoints (about 58 GB):

   ```bash
   pixi run download-wxc
   ```

   Use `pixi run download-wxc --no-weights` to fetch only the sample data
   (about 2 GB). The WxC notebooks then run with random weights, which is
   enough to follow the code but not to get a meaningful forecast.

If you use Google Colab for the EO notebooks, nothing needs to be installed in
advance; see [Set up for Google Colab](prithvi-eo/README.md#set-up-for-google-colab).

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
│   ├── utils/
│   ├── arch_main.png
│   ├── download_data.py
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

Both use the HLS Burn Scars dataset (about 2.65 GB compressed). Download it
with `pixi run download-eo`, or let either notebook download it on first run.
The pretrained weights (about 1.3 GB) download automatically when first needed.
Training is optional: with the default settings, notebook 01 shows saved
reference results. Peak GPU memory is reported on CUDA only.

The EO notebooks can also run in Google Colab on a free T4 GPU; see
[Set up for Google Colab](prithvi-eo/README.md#set-up-for-google-colab).

### Prithvi WxC

Notebooks are in `prithvi-wxc/notebooks/`:

1. [Basic inference](prithvi-wxc/notebooks/01-basic-inference.ipynb) runs
   zero-shot inference, scores it against persistence and climatology, and
   reconstructs a masked region.
2. [Rollout forecasting](prithvi-wxc/notebooks/02-rollout-forecast.ipynb) runs
   an autoregressive forecast and tracks skill against lead time.

The notebooks download their sample data and weights to `prithvi-wxc/data/`,
or use `pixi run download-wxc` beforehand. Each notebook uses a different
weights file of about 28 GB, so allow about 60 GB of disk space to run both.
A single forward pass of the full model used about 22 GB of memory on Apple
silicon, so a GPU with about 24 GB of memory (or an Apple-silicon Mac with at
least 32 GB) is needed. The free Colab tier is not enough. Without the
weights, set `USE_PRETRAINED_WEIGHTS = False` to follow the code with random
weights.
