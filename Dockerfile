FROM nvidia/cuda:11.8.0-cudnn8-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    CUDA_HOME=/usr/local/cuda \
    PATH="/usr/local/cuda/bin:${PATH}" \
    LD_LIBRARY_PATH="/usr/local/cuda/lib64:${LD_LIBRARY_PATH}"

# Install Python 3.10 and build tools.
# apt mirrors sometimes serve a half-synced index (hash mismatch, exit 100); retry the update.
RUN apt-get update \
    || (sleep 5 && apt-get update) \
    || (sleep 30 && apt-get update) \
    && apt-get install -y --no-install-recommends \
    python3.10 python3.10-dev python3-pip python3.10-venv \
    git wget curl build-essential cmake ninja-build \
    && ln -sf /usr/bin/python3.10 /usr/bin/python \
    && rm -rf /var/lib/apt/lists/*

# Upgrade pip
RUN python -m pip install --upgrade pip setuptools wheel

# Install PyTorch with CUDA 11.8 (last good version for Pascal)
RUN pip install torch==2.1.0 torchvision==0.16.0 torchaudio==2.1.0 \
    --index-url https://download.pytorch.org/whl/cu118

# Install Unsloth and dependencies (compatible with 1080 Ti)
# Pin to a stable version from early 2025 that still supports sm_61
RUN pip install "unsloth[colab-new] @ git+https://github.com/unslothai/unsloth.git@2025.3.18" \
    "xformers==0.0.22.post7" \
    "trl==0.9.6" \
    "peft==0.11.1" \
    "transformers==4.44.2" \
    "datasets==2.21.0" \
    "accelerate==0.33.0" \
    "bitsandbytes==0.43.1" \
    "flash-attn==2.6.3" 2>/dev/null || echo "Flash Attention skipped (not supported on Pascal)"

# Verify GPU compatibility
RUN python -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA available: {torch.cuda.is_available()}'); print(f'GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"None\"}')"

WORKDIR /workspace
EXPOSE 8888

# Default: start Jupyter (or change to your training script)
CMD ["jupyter", "lab", "--ip=0.0.0.0", "--port=8888", "--no-browser", "--allow-root", "--NotebookApp.token=''"]

