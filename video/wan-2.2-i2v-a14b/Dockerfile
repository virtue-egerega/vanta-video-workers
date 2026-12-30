# syntax=docker/dockerfile:1
# Wan2.2-I2V-A14B RunPod Serverless worker.
# Small CUDA base: the PyTorch cu128 wheels bundle their own CUDA runtime/cuDNN,
# so a "runtime"/"devel" image would only duplicate several GB of libraries.
FROM nvidia/cuda:12.8.1-base-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    # Weights are downloaded here at worker start (container disk, not the image).
    HF_HOME=/models/hf \
    MODEL_CACHE_DIR=/models/hf \
    HF_HUB_DISABLE_TELEMETRY=1

# Python 3.11 from the deadsnakes PPA (Ubuntu 22.04 ships 3.10).
RUN apt-get update \
    && apt-get install -y --no-install-recommends software-properties-common ca-certificates \
    && add-apt-repository -y ppa:deadsnakes/ppa \
    && apt-get update \
    && apt-get install -y --no-install-recommends python3.11 python3.11-venv \
    && python3.11 -m venv /opt/venv \
    && apt-get purge -y software-properties-common \
    && apt-get autoremove -y \
    && rm -rf /var/lib/apt/lists/*

ENV PATH="/opt/venv/bin:${PATH}"

# PyTorch with CUDA 12.8 (supports Ampere, Ada, Hopper and Blackwell GPUs).
RUN pip install --upgrade pip \
    && pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128

COPY requirements.txt /app/requirements.txt
RUN pip install -r /app/requirements.txt

# The official Wan 2.2 code at a pinned commit. Upstream's package __init__ imports
# every pipeline (speech, animate, ...) and so their dependencies; it is emptied
# because this worker imports wan.image2video directly.
ADD https://github.com/Wan-Video/Wan2.2.git#1ea34ff48f87168174e12956e200b1d908b1c5ff /opt/wan-src
RUN mkdir /opt/wan \
    && mv /opt/wan-src/wan /opt/wan-src/LICENSE.txt /opt/wan/ \
    && rm -rf /opt/wan-src \
    && : > /opt/wan/wan/__init__.py

# No xet chunk cache: it would keep a second copy of part of the weights on disk.
ENV PYTHONPATH=/opt/wan \
    HF_XET_CHUNK_CACHE_SIZE_BYTES=0 \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

WORKDIR /app
COPY config.py errors.py validation.py image_source.py inference.py storage.py handler.py /app/

# No model weights and no secrets are baked into the image.
CMD ["python", "-u", "/app/handler.py"]
