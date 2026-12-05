# Prithvi-EO tutorials

This project demonstrates two uses of the pretrained Prithvi-EO-2.0 300M
geospatial foundation model: adapting it to pixel-level burn-scar mapping and
extracting representations from satellite imagery.

## Model and architecture

The tutorials use the base pretrained Prithvi-EO-2.0 300M Vision Transformer.
Inputs are six Harmonized Landsat and Sentinel (HLS) surface-reflectance bands
in the checkpoint's expected order: blue, green, red, narrow near-infrared,
shortwave infrared 1, and shortwave infrared 2. Each example uses a normalized
224 × 224 crop. The ViT divides it into 16 × 16 patches, producing a 14 × 14
grid of patch tokens plus a CLS token. The final encoder representation has
1024 features per token.

For segmentation, the final patch tokens are reshaped back to a feature grid
and passed through a task-specific decoder and pixel-classification head. The
notebook compares four ways to adapt the model: a linear probe, a frozen
encoder with a trained decoder, LoRA adapters, and full fine-tuning. For
embeddings, the pretrained encoder is used without a segmentation decoder;
token features can be examined individually or mean-pooled into one vector per
image.

```mermaid
flowchart LR
    A["HLS image<br/>6 bands × 224 × 224"] --> B["Normalize and split<br/>into 16 × 16 patches"]
    B --> C["Prithvi-EO-2.0 300M<br/>ViT encoder × 24"]
    C --> D["Final tokens<br/>CLS + 196 patch tokens<br/>1024 features each"]
    D --> E["Drop CLS; reshape patch tokens<br/>14 × 14 feature grid"]
    E --> F["FCN decoder<br/>128 channels, 4 convolutions"]
    F --> G["Segmentation head<br/>unburned / burn scar"]
    D --> H["CLS, patch, or mean-pooled<br/>image embeddings"]
```

In the linear-probe experiment, the encoder stays frozen and the segmentation
readout is a single 1 × 1 classifier. The frozen-encoder experiment trains the
decoder and head while keeping the pretrained encoder fixed. LoRA trains
adapter parameters alongside the decoder and head; full fine-tuning updates
the entire model.

## Run locally

Follow the [repository README](../README.md): run `pixi install`, download the
dataset with `pixi run download-eo`, and start JupyterLab with `pixi run lab`.
The notebooks find this folder from wherever Jupyter was started.

## Set up for Google Colab

The notebooks import the Python modules under `utils/` and read the YAML files
under `configs/`, so they cannot run as standalone uploads. When opened in
Colab, the first code cell of each notebook clones this repository and
installs the extra packages; outside Colab, that cell does nothing.

1. Open the [fine-tuning notebook in Colab](https://colab.research.google.com/github/ClarkCGA/agu26-prithvi-fms-workshop/blob/main/prithvi-eo/notebooks/01_prithvi_eo_finetuning.ipynb) or the [embeddings notebook in Colab](https://colab.research.google.com/github/ClarkCGA/agu26-prithvi-fms-workshop/blob/main/prithvi-eo/notebooks/02_prithvi_eo_embeddings.ipynb).
2. Choose **Runtime → Change runtime type**, then select a **T4 GPU** hardware accelerator *before* running any cell. A T4 is enough for the notebook batch sizes; an L4 or A100 makes the optional training runs faster. GPU types, quotas and session lengths [vary with Colab availability](https://research.google.com/colaboratory/faq.html#resource-limits).
3. Run the cells in order. The dataset download (about 2.65 GB, expanding to about 5.2 GB) runs inside the notebook. The pretrained model adds about 1.3 GB when it is first used, and training creates extra checkpoints.
4. Colab's local files disappear when the runtime is recycled. Copy any outputs you want to keep to Google Drive, or download them, before ending the session.

## Notebooks

### [01 · Adapt Prithvi-EO for burn-scar mapping](notebooks/01_prithvi_eo_finetuning.ipynb)

Prepare the public HLS Burn Scars dataset, see why the infrared bands matter
for burn mapping, and train a two-class segmentation model with the four
adaptation strategies above. Compare trainable parameter counts, gradients,
validation metrics, predictions and training cost. Training is optional: with
the default settings, the comparison sections show the saved reference
results in `results/`. A five-epoch run of one strategy fits in a workshop
session, and your own runs are written to `outputs/`.

### [02 · Explore Prithvi-EO embeddings](notebooks/02_prithvi_eo_embeddings.ipynb)

Visualize the multispectral input, extract mean-pooled image embeddings, and
inspect CLS-token and patch-token representations. The notebook validates the
exported features, uses t-SNE to explore how representations relate to
burned-area fractions, retrieves similar chips by cosine similarity, and tests
with a cross-validated probe whether the embeddings predict burn fraction
better than simple band averages.

## References

- [Prithvi-EO-2.0](https://github.com/NASA-IMPACT/Prithvi-EO-2.0)
- [TerraTorch](https://github.com/IBM/terratorch)
- [HLS Burn Scars dataset (CC BY 4.0)](https://huggingface.co/datasets/ibm-nasa-geospatial/hls_burn_scars)
