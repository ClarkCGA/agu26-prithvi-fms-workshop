# Run the Prithvi-EO notebooks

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

The environment is configured for Linux with CUDA 12.9-enabled PyTorch. GPU
training requires a compatible NVIDIA driver; the notebooks can also run on
CPU, but model training will be slower.
