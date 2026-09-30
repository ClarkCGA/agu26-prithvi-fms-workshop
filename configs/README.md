# TerraTorch course configs

Run every command from the repository root so relative data and output paths resolve consistently.

```bash
terratorch fit -c configs/finetune_linear_probe.yaml
terratorch fit -c configs/finetune_frozen.yaml
terratorch fit -c configs/finetune_lora.yaml
terratorch fit -c configs/finetune_full.yaml
terratorch predict -c configs/extract_embeddings.yaml
```

The fine-tuning configs deliberately repeat the complete workflow. This makes each file independently runnable and lets learners see that the strategy is expressed by a small set of TerraTorch fields rather than hidden Python code.

| File | TerraTorch mechanism |
|---|---|
| `finetune_linear_probe.yaml` | `freeze_backbone: true` plus `LinearDecoder` |
| `finetune_frozen.yaml` | `freeze_backbone: true` plus `FCNDecoder` |
| `finetune_lora.yaml` | `model_args.peft_config` with task-level backbone freezing disabled |
| `finetune_full.yaml` | `freeze_backbone: false` without PEFT |
| `extract_embeddings.yaml` | `EmbeddingGenerationTask` through the `predict` command |

See the [instructor guide](../docs/course_outline.md) for the expected data layout and teaching notes.
