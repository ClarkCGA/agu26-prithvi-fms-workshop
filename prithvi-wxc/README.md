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

## Tutorials

The hands-on notebooks demonstrate zero-shot inference and rollout
forecasting:

1. [Basic inference](notebooks/01-basic-inference.ipynb) — run zero-shot
   inference with the Prithvi WxC model.
2. [Rollout forecasting](notebooks/02-rollout-forecast.ipynb) — run a
   forecasting rollout.

The notebooks download model weights and sample data from
[Hugging Face](https://huggingface.co/Prithvi-WxC). 

## References

This repository's model description and tutorials refer to the Prithvi WxC
paper: Schmude et al., [*Prithvi WxC: Foundation Model for Weather and
Climate*](https://arxiv.org/abs/2409.13598).
