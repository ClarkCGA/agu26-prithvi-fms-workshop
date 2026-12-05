# Prithvi WxC: Foundation model for weather and climate

This folder contains the Prithvi WxC model package and hands-on notebooks for
weather and climate applications. This README describes the model and its
tutorials, with the [paper](#references) as the primary reference.

## What is Prithvi WxC?

Prithvi WxC is a foundation model for weather and climate applications. It is
a scalable 2D vision transformer pretrained with a task that blends masked
reconstruction and forecasting, supporting both zero-hour applications and
forecasting. Its masking strategy supports global and regional applications.

The architecture is designed for memory-efficient masked pretraining and
draws inspiration from Hiera, MaxViT, and Swin transformers. Inputs are
structured into windows, with alternating **local attention** (within a
window) and **global attention** (across windows). See the figure for an
overview:

![Prithvi WxC architecture](arch_main.png)

## Key ideas used in the notebooks

| Term | Meaning |
| --- | --- |
| MERRA-2 | NASA's global atmospheric reanalysis, 1980 to the present. It is the model's training data and the "truth" used for scoring here. |
| Channels | 20 surface variables plus 10 vertical variables on 14 model levels: 160 predicted channels on a 0.5° × 0.625° grid (360 × 576). |
| Input and lead time | The model sees two states `input_time` hours apart and predicts the state `lead_time` hours after the later one. |
| Climatology residual | The model predicts the departure from the long-term average for that day and hour (`residual="climate"`), not the raw state. |
| Mask unit | A 30 × 32-pixel (15° × 20°) block of the grid. Pretraining hid some mask units and learned to reconstruct them. |
| Rollout | Repeating a short forecast step and feeding each prediction back as input, to reach longer lead times. |
| Persistence and climatology baselines | "No change since the last input" and "the long-term average". A useful forecast has to beat both. |

## Tutorials

| Notebook | What you will do |
| --- | --- |
| [01 · Basic inference](notebooks/01-basic-inference.ipynb) | Inspect the inputs, build the model from its config, run an 18-hour forecast, score it with latitude-weighted RMSE and anomaly correlation against persistence and climatology, and reconstruct a region that is hidden from the model. |
| [02 · Rollout forecasting](notebooks/02-rollout-forecast.ipynb) | Write the autoregressive rollout loop with the rollout-tuned checkpoint, and plot how the error grows with lead time compared with the baselines. |

Both notebooks let you choose any 2020 date as the issue time; the matching
MERRA-2 files are downloaded automatically. Shared helpers for plotting,
scoring, downloads and model construction are in
[`utils/tutorial.py`](utils/tutorial.py).

### Requirements

- **Memory:** a forward pass of the 2.3-billion-parameter model needs about
  22 GB of GPU memory, or an Apple-silicon Mac with at least 32 GB of unified
  memory. CPU inference works with enough RAM but is slow. The free Colab
  tier is not sufficient.
- **Disk:** about 28 GB per checkpoint (one for each notebook) plus about
  2 GB of sample data, all in `prithvi-wxc/data/`.

## Download the data before the workshop

The notebooks download what they need from
[Hugging Face](https://huggingface.co/ibm-nasa-geospatial/Prithvi-WxC-1.0-2300M)
on first run, but the checkpoints are large, so fetch them beforehand. From
the repository root:

```bash
pixi run download-wxc
```

Options:

- `pixi run download-wxc --only core` downloads only what notebook 01 needs;
  `--only rollout` downloads only what notebook 02 needs.
- `pixi run download-wxc --no-weights` downloads only the sample data and
  configs (about 2 GB). Set `USE_PRETRAINED_WEIGHTS = False` in the notebooks
  to run the full pipeline with random weights. You will not get a
  meaningful forecast, but you can follow every step and compare with a
  neighbour's results later.

Logging in to Hugging Face (`pixi run hf auth login`) is optional, but it
makes large downloads faster and less likely to be rate-limited.

## References

This repository's model description and tutorials refer to the Prithvi WxC
paper: Schmude et al., [*Prithvi WxC: Foundation Model for Weather and
Climate*](https://arxiv.org/abs/2409.13598).
