FROM runpod/pytorch:2.8.0-py3.11-cuda12.8.1-cudnn-devel-ubuntu22.04

# ComfyUI (headless inference engine).
# The base image already ships torch 2.8.0 + torchvision built for
# CUDA 12.8, so torch lines are filtered out of ComfyUI's requirements
# to avoid replacing them with a mismatched build.
RUN apt-get update && apt-get install -y --no-install-recommends git wget \
    && rm -rf /var/lib/apt/lists/*
RUN git clone --depth 1 https://github.com/comfyanonymous/ComfyUI.git /comfyui
WORKDIR /comfyui
RUN grep -v -E '^(torch|torchvision|torchaudio)([=<>~ ]|$)' requirements.txt > /tmp/comfy-req.txt \
    && pip install --no-cache-dir -r /tmp/comfy-req.txt

COPY requirements.txt /tmp/worker-req.txt
RUN pip install --no-cache-dir -r /tmp/worker-req.txt

# The checkpoint (WAI-illustrious-SDXL) is downloaded by handler.py at
# startup because Civitai requires an API token for downloads.
RUN mkdir -p models/checkpoints

COPY handler.py /handler.py
WORKDIR /
CMD ["python", "-u", "/handler.py"]
