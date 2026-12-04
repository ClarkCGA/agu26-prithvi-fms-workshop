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

## Set up for Google Colab

If you are working through the exercises in Google Colab, follow the instructions here 
and workthrough the rest of the set up in the specific notebook. The notebooks cannot be run as standalone uploads: they import the Python
modules under `utils/` and read the YAML files under `configs/`. Instructions 
for cloning the repository is provided in the project setup section in  [01_prithvi_eo_finetuning](github/ClarkCGA/agu26-prithvi-fms-workshop/blob/add_colab_dev/prithvi-eo/notebooks/01_prithvi_eo_finetuning.ipynb). 

1. Open the [fine-tuning notebook in Colab](https://colab.research.google.com/github/ClarkCGA/agu26-prithvi-fms-workshop/blob/add_colab_dev/prithvi-eo/notebooks/01_prithvi_eo_finetuning.ipynb) or the [embeddings notebook in Colab](https://colab.research.google.com/github/ClarkCGA/agu26-prithvi-fms-workshop/blob/add_colab_dev/prithvi-eo/notebooks/02_prithvi_eo_embeddings.ipynb).
2. Select **Runtime → Change runtime type → Python 3**  and set ***Hardware accelerator → T4 GPU** before installing packages. A T4 GPU is sufficient for the notebook batch sizes; an L4 or A100 will make the optional training runs faster. GPU types, quotas, and session lengths [vary with Colab availability](https://research.google.com/colaboratory/faq.html#resource-limits).
3. Download the dataset (as part of the notebook). The archive is about 2.65 GB and expands to about 5.2 GB. The pretrained model adds another roughly 1.3 GB when it is first downloaded, and training creates additional checkpoints. Colab's local files disappear when its runtime is recycled, so copy any outputs you want to retain to Google Drive or download them before ending the session.


## Notebooks

### [01 · Adapt Prithvi-EO for burn-scar mapping](notebooks/01_prithvi_eo_finetuning.ipynb)

Prepare the public HLS Burn Scars dataset and train a two-class segmentation
model with the four adaptation strategies above. Compare trainable parameter
counts, validation metrics, predictions, and training cost; the notebook also
demonstrates exporting a georeferenced prediction.

### [02 · Explore Prithvi-EO embeddings](notebooks/02_prithvi_eo_embeddings.ipynb)

Visualize the multispectral input, extract mean-pooled image embeddings, and
inspect CLS-token and patch-token representations. The notebook validates the
exported features and uses t-SNE to explore how representations relate to
burned-area fractions.

## References

- [Prithvi-EO-2.0](https://github.com/NASA-IMPACT/Prithvi-EO-2.0)
- [TerraTorch](https://github.com/IBM/terratorch)
- [HLS Burn Scars dataset (CC BY 4.0)](https://huggingface.co/datasets/ibm-nasa-geospatial/hls_burn_scars)
