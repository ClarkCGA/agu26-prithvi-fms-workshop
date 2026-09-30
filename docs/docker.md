# Docker environment

The course image creates the same named Micromamba environment defined in `environment.yaml`. It provides Python, JupyterLab, TerraTorch 1.2.13, CUDA-enabled PyTorch, PEFT, and the geospatial dependencies used by the notebooks and YAML configs. It targets Linux/amd64 and is configured for an NVIDIA GPU.

## Create the environment without Docker

Learners who use Micromamba can reproduce the course environment directly:

```bash
micromamba create --file environment.yaml
micromamba activate prithvi-eo-course
```

With Conda, use the environment subcommand so Conda reads the `name` field from the YAML:

```bash
conda env create --file environment.yaml
conda activate prithvi-eo-course
```

Verify the environment and start JupyterLab:

```bash
python -c "from importlib.metadata import version; import torch; print(torch.__version__, torch.version.cuda, version('terratorch'))"
jupyter lab
```

The environment pins the GPU build of PyTorch 2.8 and CUDA 12.9. The machine still needs an NVIDIA driver compatible with that runtime.

## Start JupyterLab

From the repository root:

```bash
docker compose build
docker compose up -d
docker compose logs course
```

Open the token-bearing URL printed in the logs at `http://127.0.0.1:8888`.

The host needs a compatible NVIDIA driver and the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html). GPU access is part of the default Compose configuration, so no overlay file is needed.

```bash
docker compose up -d
```

Select another host GPU with `PRITHVI_GPU_DEVICE`, for example:

```bash
PRITHVI_GPU_DEVICE=1 docker compose up -d
```

Verify access:

```bash
docker compose exec course python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

## Data and outputs

Compose persists notebooks, configs, outputs, and the Hugging Face cache in named volumes. The host dataset at `../../_output/prithvi-eo-course` is mounted read-only into the container; model weights are downloaded at runtime and are not baked into the image.

The supplied configs expect this container path layout:

```text
/_output/prithvi-eo-course/hls_burn_scars/
├── data/
└── splits/
    ├── train.txt
    ├── val.txt
    └── test.txt
```

See the [instructor guide](course_outline.md) for the source dataset and split files. To use another host dataset, add a read-only bind mount in a Compose override and update the YAML paths to the corresponding container path.

The image runs as the unprivileged `mambauser` supplied by the official Micromamba image. Inputs must be readable by that user and output locations must be writable.

Stop the service without deleting volumes:

```bash
docker compose down
```

Export course artifacts when needed:

```bash
docker compose cp course:/workspace/course/outputs ./exported-outputs
docker compose cp course:/workspace/course/notebooks ./exported-notebooks
docker compose cp course:/workspace/course/configs ./exported-configs
```

## Run TerraTorch directly

The same YAML commands used in the notebooks can run without opening Jupyter:

```bash
docker compose run --rm course terratorch fit -c configs/finetune_frozen.yaml
docker compose run --rm course terratorch predict -c configs/extract_embeddings.yaml
```

## Dependency definition

`environment.yaml` is the single dependency definition for local use and Docker. The Dockerfile pins the official Micromamba base-image digest and creates that named environment without a separate pip installation step. To change dependencies, edit `environment.yaml`, recreate the environment locally to verify the solve, and rebuild the image.

The environment pins the direct course dependencies, while Micromamba resolves compatible transitive packages from conda-forge. The host GPU driver, GPU architecture, scheduling, data, and floating-point behavior remain external; reproducing the software environment does not guarantee bit-for-bit training results.
