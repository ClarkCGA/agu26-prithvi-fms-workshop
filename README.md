# Prithvi Foundation Model Tutorials

This repository brings together tutorials and supporting code for Prithvi
foundation models. Each model area is organized as a separate top-level
folder so its notebooks, README, and model-specific code stay together.

## Model areas

- [Prithvi WxC](prithvi-wxc/README.md) — weather and climate model overview,
  setup instructions, and two hands-on demo notebooks for inference and
  rollout forecasting.
- `prithvi-eo/` — planned home for Earth-observation model tutorials.

## Repository layout

```text
.
├── prithvi-wxc/
│   ├── PrithviWxC/
│   ├── notebooks/
│   ├── arch_main.png
│   └── README.md
├── pyproject.toml
└── README.md
```

The root `pyproject.toml` keeps package installation metadata at the
repository root and points to the WxC package inside `prithvi-wxc/`. See the
model-area README for dependencies, setup, and tutorial-specific instructions.
