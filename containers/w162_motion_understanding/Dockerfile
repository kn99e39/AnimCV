# Worklog 162 research runtime: current-generation VLMs (Qwen3.5), Sapiens2 and V-JEPA 2.1 feature extraction,
# and the small spatio-temporal decoders trained on their features. Research only; weights are mounted, never baked in.
# torch 2.6.0+cu124 is the oldest release accepted by transformers 5.27 and the newest wheel set built for the
# CUDA level of the server driver (550.54.15).
FROM python:3.12-slim-bookworm

ENV DEBIAN_FRONTEND=noninteractive PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1

RUN apt-get update && apt-get install -y --no-install-recommends \
        gcc g++ git ca-certificates libgl1 libglib2.0-0 ffmpeg \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --index-url https://download.pytorch.org/whl/cu124 torch==2.6.0 torchvision==0.21.0
RUN pip install \
        transformers==5.27.1 accelerate==1.16.0 bitsandbytes==0.51.0 peft==0.22.0 timm==1.0.32 \
        einops==0.8.1 scipy opencv-python-headless==4.11.0.86 pillow numba scikit-learn pytest \
        flash-linear-attention==0.6.2 \
    && pip freeze > /opt/freeze_w162.txt
RUN python -c "import torch, transformers, bitsandbytes, timm, peft, numba, cv2, scipy; from transformers import AutoModelForImageTextToText; print(torch.__version__, transformers.__version__)"

ENTRYPOINT ["python"]
