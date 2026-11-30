# Prithvi foundation-model tutorials

Hands-on Prithvi-EO lessons following the course's task → data → encoder → adaptation → deployment workflow.

| Notebook | What you will do |
|---|---|
| [01 · Fine-tune Prithvi-EO](notebooks/01_prithvi_eo_finetuning.ipynb) | Load EO imagery, instantiate pretrained 300M, compare linear probing, frozen encoder, LoRA, and full fine-tuning, evaluate and export a GeoTIFF |
| [02 · Generate embeddings](notebooks/02_prithvi_eo_embeddings.ipynb) | Visualize multispectral input, export and validate pooled embeddings, and explore local structure with a t-SNE coloured by each chip's burn fraction |

The notebooks call TerraTorch's YAML-driven CLI directly. Shared code is split
by responsibility: [`utils/utils.py`](utils/utils.py) contains small data, saved-result,
metric, and numerical helpers, while [`utils/plot.py`](utils/plot.py) contains figures.

## Run with pixi

The reproducible environment is managed with [pixi](https://pixi.sh): `pixi.toml` pins every conda-forge package (including a CUDA 12.9-built PyTorch), and `pixi install` resolves them into a hash-locked `pixi.lock` so every learner gets identical packages.

```bash
pixi install
pixi run lab
```

Open the printed Jupyter URL at `http://127.0.0.1:8888`. A GPU run needs a host NVIDIA driver compatible with CUDA 12.9; CPU-only machines can still install and run everything, but 300M training is much slower.

The public example uses the [HLS Burn Scars dataset](https://huggingface.co/datasets/ibm-nasa-geospatial/hls_burn_scars) stored at `../../_output/prithvi-eo-course/hls_burn_scars`, referenced directly from that path by the notebooks and configs.

## Use your own data

Change `DATA_SOURCE` to `custom`, set `CUSTOM_MANIFEST`, and configure `Preprocessing`. Start from the [supervised manifest](examples/supervised_manifest.jsonl) or [unlabeled manifest](examples/embedding_manifest.jsonl); both contain placeholder paths. The [data contract](docs/data_contract.md) explains bands, scaling, alignment, labels, cloud/nodata masks, and independent splits.

The lesson uses a pinned **base Prithvi-EO-2.0-300M**, six reflectance bands, and deterministic 224×224 center crops. Training defaults to one epoch on a small subset. This demonstrates execution, not converged accuracy. A larger experiment needs validation-based tuning, full coverage, appropriate augmentation, and application-specific generalization checks. TL/600M and alternative task families are linked extensions.

## Course materials

- [Instructor guide, slide mapping, and further examples](docs/course_outline.md)
- [Existing Prithvi and WxC resources](Existing%20Prithvi%20Tutorials.md)
- [Shared, inspectable implementation](prithvi_course/)
- [Validation details](docs/validation.md)

There is no editable slide deck in this checkout. The instructor guide provides links to insert into your deck.

## Development checks

```bash
pixi run test
```

Tests use reduced real Prithvi layers for fast CPU checks of gradient updates, serialization, raster handling, metrics, and embedding provenance. They do not measure pretrained accuracy. See the validation notes for notebook execution checks and limitations.

Data/model attribution: [HLS Burn Scars (CC BY 4.0)](https://huggingface.co/datasets/ibm-nasa-geospatial/hls_burn_scars), [Prithvi-EO](https://github.com/NASA-IMPACT/Prithvi-EO-2.0), [TerraTorch](https://github.com/IBM/terratorch), and [PEFT study and revised dataset splits](https://github.com/IBM/peft-geofm). Preserve these citations when reusing course material and data.
