# AGU 2026 Workshop on Prithvi Foundation Models

<p align="center">
  <img src="_logos/AGU26.png" alt="AGU Annual Meeting 2026" height="80">
  &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;
  <img src="_logos/ClarkCGA.png" alt="Clark University Center for Geospatial Analytics" height="95">
</p>

This repository brings together tutorials and supporting code for Prithvi EO and WxC
foundation models as part of a workshop at 2026 AGU Fall Meeting. Each model
is organized as a separate top-level folder so its notebooks, README, and 
model-specific code stay together.

## Models

- [Prithvi EO](prithvi-eo/README.md) — Earth-observation tutorials for
  burn-scar mapping and embeddings.
- [Prithvi WxC](prithvi-wxc/README.md) — weather and climate model overview
  and two hands-on notebooks for inference and rollout forecasting.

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

You need [Pixi](https://pixi.sh) to run the tutorial locally. If you don't have it,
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
and Intel Macs are not supported in the current version.

The notebooks use the GPU automatically (CUDA, then MPS, then CPU).

### Preparations

The datasets and model weights are large. If you run these locally,
you can download them in advance to save time when experimenting with 
the notebooks:

1. Download the EO dataset (about 2.65 GB, expanding to about 5.2 GB):

   ```bash
   pixi run download-eo
   ```

2. If your machine can run Prithvi WxC (see the requirements below), download
   its sample data and both checkpoints (about 58 GB):

   ```bash
   pixi run download-wxc
   ```

   Use `pixi run download-wxc --no-weights` to fetch only the sample data
   (about 2 GB). The WxC notebooks then run with random weights, which is
   enough to follow the code but not to get a meaningful forecast.

If you use Google Colab for the EO notebooks, nothing needs to be installed in
advance; see [Set up for Google Colab](prithvi-eo/README.md#set-up-for-google-colab).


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

Both use the HLS Burn Scars dataset (about 2.65 GB compressed). If the data doesn't
exist locally, either notebook will download it on first run.
The pretrained weights (about 1.3 GB) download automatically when first needed.
Training is optional: with the default settings, notebook 01 shows saved
reference results. 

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
A single forward pass of the full model uses about 22 GB of memory on Apple
silicon or 20 GB of memory on a Linux machine with NVIDIA Quadro RTX 8000.
So a GPU with about 24 GB of memory (or an Apple-silicon Mac with at
least 32 GB) is needed. The free Colab tier is not enough. Without the
weights, set `USE_PRETRAINED_WEIGHTS = False` to follow the code with random
weights.

## Acknowledgements

The notebooks in this set of tutorials are built from existing examples ([1](https://github.com/NASA-IMPACT/Prithvi-WxC/) and [2](https://github.com/blumenstiel/TerraTorch-Examples/blob/main/prithvi_v2_eo_300_tl_unet_burnscars.ipynb)) from
NASA and IBM teams as part of the Prithvi Foundation Models projects.   

## Contributing

If you would like to contribute to these tutorials, feel free to open a PR with 
any revisions/additions. If you run into any issues running the notebooks, you 
can also open an issue to report it.