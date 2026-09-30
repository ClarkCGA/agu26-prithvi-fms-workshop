# Official Micromamba image; digest pins the environment manager and base OS.
FROM mambaorg/micromamba:2.9.0@sha256:e0a99b0f17a759e14c2f967dc0ca2d3a3c1ca3c62955f4d20bba770eaaf0184d

LABEL org.opencontainers.image.title="Prithvi-EO course" \
      org.opencontainers.image.description="Config-driven TerraTorch course using a reproducible Micromamba environment" \
      org.opencontainers.image.version="0.1.0"

ENV ENV_NAME=prithvi-eo-course \
    CONDA_OVERRIDE_CUDA=12.9 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/home/mambauser/.cache/huggingface \
    MPLCONFIGDIR=/home/mambauser/.cache/matplotlib \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility

COPY --chown=$MAMBA_USER:$MAMBA_USER environment.yaml /tmp/environment.yaml
RUN micromamba create --yes --file /tmp/environment.yaml \
    && micromamba clean --all --yes

# Activate ENV_NAME for subsequent shell-form RUN instructions. The base
# image's entrypoint also activates it for CMD and `docker run` commands.
ARG MAMBA_DOCKERFILE_ACTIVATE=1
RUN python -c "import peft, terratorch, torch; assert torch.version.cuda == '12.9'"

USER root
RUN mkdir -p /workspace/course/data /workspace/course/outputs \
      /home/mambauser/.cache/huggingface /home/mambauser/.cache/matplotlib \
    && chown -R $MAMBA_USER:$MAMBA_USER /workspace /home/mambauser/.cache

WORKDIR /workspace/course
COPY --chown=$MAMBA_USER:$MAMBA_USER . .
USER $MAMBA_USER

EXPOSE 8888
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8888/login', timeout=3)"
CMD ["jupyter", "lab", "--ip=0.0.0.0", "--port=8888", "--no-browser", "--ServerApp.root_dir=/workspace/course"]
