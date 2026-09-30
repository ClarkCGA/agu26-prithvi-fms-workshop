# Instructor guide: TerraTorch configuration workflow

This course has two phases. Both use TerraTorch YAML files as the primary teaching artifact.

| Phase | Notebook | Configs | Outcome |
|---|---|---|---|
| 1. Adaptation | [Fine-tuning](../notebooks/01_prithvi_eo_finetuning.ipynb) | `finetune_*.yaml` | Compare what trains under a linear probe, frozen backbone, LoRA, and full fine-tuning |
| 2. Representation | [Embeddings](../notebooks/02_prithvi_eo_embeddings.ipynb) | `extract_embeddings.yaml` | Extract pooled Prithvi-EO vectors with TerraTorch and identify where GELOS fits |

## Learning objectives

By the end, learners should be able to:

1. Read the `trainer`, `data`, `model`, `optimizer`, and scheduler sections of a TerraTorch config.
2. Identify the TerraTorch task, model factory, Prithvi backbone, neck, decoder, and band contract.
3. Choose an adaptation strategy by changing `freeze_backbone`, the decoder, or `peft_config`.
4. Launch a repeatable run with `terratorch fit -c <config>`.
5. Configure `EmbeddingGenerationTask` and launch it with `terratorch predict -c <config>`.
6. Explain when the larger GELOS config-driven exploration workflow is the appropriate next step.

## Data layout

The configs expect the HLS Burn Scars example at:

```text
../../_output/prithvi-eo-course/hls_burn_scars/
├── data/                 # *_merged.tif and matching *.mask.tif files
└── splits/
    ├── train.txt
    ├── val.txt
    └── test.txt
```

Download the imagery from the [HLS Burn Scars dataset](https://huggingface.co/datasets/ibm-nasa-geospatial/hls_burn_scars). Use the published non-overlapping split files from [IBM's PEFT work](https://github.com/IBM/peft-geofm/tree/main/datasets_splits/burn_scars), renaming them to the filenames above if necessary. If you use another location, change all data paths in the YAML before class.

The example expects six reflectance bands in this order: `BLUE`, `GREEN`, `RED`, `NIR_NARROW`, `SWIR_1`, `SWIR_2`. Learners must verify sensor-specific band identity, scaling, nodata, alignment, and label encoding when substituting data.

## Phase 1 teaching sequence

1. Open one fine-tuning YAML and trace how TerraTorch instantiates each `class_path`.
2. Locate `prithvi_eo_v2_300`, `backbone_pretrained`, and `backbone_bands`.
3. Explain `SelectIndices` and `ReshapeTokensToImage` between the transformer and decoder.
4. Compare only the strategy-defining fields:

   | Config | Backbone | Readout/adaptation |
   |---|---|---|
   | `finetune_linear_probe.yaml` | Frozen | TerraTorch `LinearDecoder` |
   | `finetune_frozen.yaml` | Frozen | Nonlinear `FCNDecoder` and head |
   | `finetune_lora.yaml` | Original weights frozen by PEFT | LoRA adapters plus decoder/head |
   | `finetune_full.yaml` | Trainable | Decoder/head also trainable |

5. Run one strategy live; assign the others for comparison.
6. Select checkpoints with validation metrics and reserve the test split for the final chosen run.

Commands:

```bash
terratorch fit -c configs/finetune_frozen.yaml
terratorch test -c configs/finetune_frozen.yaml --ckpt_path /path/to/best.ckpt
```

The configs use different illustrative learning rates because the trainable parameter sets differ. They are starting points, not claims of optimality. Compare strategies only after applying an equal validation-tuning budget.

## Phase 2 teaching sequence

1. Open `extract_embeddings.yaml` and contrast `EmbeddingGenerationTask` with `SemanticSegmentationTask`.
2. Explain `layers: [-1]`, `has_cls: true`, and `embedding_pooling: mean`.
3. Run extraction:

   ```bash
   terratorch predict -c configs/extract_embeddings.yaml
   ```

4. Inspect `outputs/embeddings/configuration_summary.json` and `outputs/embeddings/layer_00/embeddings.parquet`.
5. Use the notebook's cosine-neighbor example to check that vector rows remain traceable to `file_id`.
6. Refer learners to [GELOS](https://github.com/ClarkCGA/gelos) for config-driven dataset integration, token extraction strategies, transformations, plots, probes, and experiment comparisons.

## Important caveats

- The default 20 epochs and crop-based example teach mechanics; they do not establish scientific performance.
- A linear probe and nonlinear frozen decoder have different head capacity, so their scores are not a controlled encoder-only ablation.
- For LoRA, `freeze_backbone` stays `false`; TerraTorch delegates backbone parameter freezing to PEFT.
- The base checkpoint does not consume time/location metadata. `_tl` models require compatible inputs and configuration.
- Center-cropped pooled embeddings describe a crop, not an entire large scene.
- GELOS has its own dataset contract and version compatibility. Treat it as the next workflow, not as an implicit importer for every artifact produced here.

## Primary references

- [TerraTorch](https://github.com/torchgeo/terratorch)
- [TerraTorch Prithvi guide](https://torchgeo.github.io/terratorch/guide/prithvi_eo/)
- [TerraTorch embedding examples](https://github.com/torchgeo/terratorch/tree/main/examples/embeddings)
- [Prithvi-EO 2.0](https://github.com/NASA-IMPACT/Prithvi-EO-2.0)
- [GELOS](https://github.com/ClarkCGA/gelos)
