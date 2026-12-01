# Prithvi Foundation Model Tutorials

This repository brings together tutorials and supporting code for Prithvi
foundation models. Each model area is organized as a separate top-level
folder so its notebooks, README, and model-specific code stay together.

## Model areas

- [Prithvi WxC](prithvi-wxc/README.md) — weather and climate model overview,
  setup instructions, and two hands-on demo notebooks for inference and
  rollout forecasting.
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

The root `pixi.toml` defines one shared environment for all tutorials, and
`pixi.lock` pins it. See each model-area README for tutorial-specific
instructions.

## Run the Prithvi-EO notebooks

The tutorials use [Pixi](https://pixi.sh) to install the pinned project
environment and launch JupyterLab.

From the repository root, run:

```bash
pixi install
pixi run lab
```

Open the Jupyter URL printed in the terminal, then open a notebook under
`prithvi-eo/notebooks/`. Notebook 01 explains how to download and prepare the
HLS Burn Scars dataset before running the examples.

### Supported systems

| System | Pixi platform | PyTorch device |
| --- | --- | --- |
| Linux (x86-64) | `linux-64-cuda` | NVIDIA GPU (CUDA) |
| Windows (x86-64) | `win-64-cuda` | NVIDIA GPU (CUDA) |
| macOS (Apple silicon) | `osx-arm64` | Apple GPU (MPS) |

Pixi selects the right platform for your machine. Linux and Windows require an
NVIDIA driver that supports CUDA 12.9 or newer; machines without an NVIDIA GPU
and Intel Macs are not supported.

The notebooks use the GPU automatically (CUDA, then MPS, then CPU). Peak GPU
memory is reported on CUDA only.

The macOS environment has been tested by running both notebooks on Apple
silicon. The Windows environment resolves but has not yet been tested on a
Windows machine.
