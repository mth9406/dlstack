# Training image. Build context is env/ so data and runs never enter the image:
#   docker build -t lab:latest -f env/Dockerfile env
# The project is mounted at /workspace at run time (make shell).
#
# BASE_IMAGE provides Python, CUDA, torch, and torchvision. Pin it by digest once chosen, and check that the
# tag exists in the registry you are allowed to pull from. Blackwell GPUs (RTX 50xx, B200) need CUDA 12.8+.
ARG BASE_IMAGE=pytorch/pytorch:2.7.0-cuda12.8-cudnn9-devel
FROM ${BASE_IMAGE}

ENV PIP_NO_CACHE_DIR=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/workspace/src \
    HF_HOME=/workspace/.cache/huggingface

RUN apt-get update && apt-get install -y --no-install-recommends git make \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.in requirements-eval.in requirements*.lock /tmp/env/
RUN if [ -f /tmp/env/requirements.lock ]; then pip install -r /tmp/env/requirements.lock; \
    else pip install -r /tmp/env/requirements.in -r /tmp/env/requirements-eval.in; fi

WORKDIR /workspace
