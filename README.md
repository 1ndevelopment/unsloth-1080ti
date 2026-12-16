# Unsloth on GTX 1080 Ti

Docker environment for running [Unsloth](https://github.com/unslothai/unsloth) fine-tuning on Pascal-generation GPUs (specifically the NVIDIA GeForce GTX 1080 Ti, compute capability `sm_61`). It pins CUDA, PyTorch, and Unsloth versions that still support Pascal instead of newer builds that require newer architectures.

## What's included

- **Base image:** `nvidia/cuda:11.8.0-cudnn8-devel-ubuntu22.04`
- **Python:** 3.10
- **PyTorch:** 2.1.0 + torchvision 0.16.0 + torchaudio 2.1.0 (CUDA 11.8 wheels)
- **Unsloth:** pinned to `2025.3.18` (`unsloth[colab-new]`)
- **Supporting libraries:** `xformers 0.0.22.post7`, `transformers 4.44.2`, `trl 0.9.6`, `peft 0.11.1`, `datasets 2.21.0`, `accelerate 0.33.0`, `bitsandbytes 0.43.1`
- **Flash Attention:** `flash-attn 2.6.3` is attempted during build; if it cannot be built for Pascal it is skipped and the image build continues
- **Jupyter Lab:** served on port `8888` with no token (for local development)

## Requirements

- An NVIDIA GPU with a driver supporting CUDA 11.8
- [Docker](https://docs.docker.com/engine/install/)
- NVIDIA Container Toolkit, with the `nvidia` runtime available to Docker

Verify the NVIDIA runtime is working:

```bash
docker run --rm --gpus all nvidia/cuda:11.8.0-base-ubuntu22.04 nvidia-smi
```

## Quick start

1. Build the image:

   ```bash
   ./build.sh
   ```

   This runs `docker build -t unsloth-1080ti:latest .`.

2. (Optional) Verify the GPU and Unsloth inside the image:

   ```bash
   ./gpu_test.sh
   ```

   This runs `work/test_gpu.py`, which prints the GPU name, VRAM, PyTorch/CUDA versions, and confirms Unsloth imports successfully.

3. Start Jupyter Lab:

   ```bash
   ./run.sh
   ```

   Then open <http://localhost:8888> in your browser. Stop it with:

   ```bash
   ./stop.sh
   ```

## Project layout

```text
.
├── build.sh             # Build the unsloth-1080ti:latest image
├── run.sh               # Start the stack with docker-compose
├── stop.sh              # Stop the stack with docker-compose
├── gpu_test.sh          # Run work/test_gpu.py in the container to verify GPU + Unsloth
├── Dockerfile           # CUDA 11.8 + Python 3.10 + Pascal-compatible Unsloth stack
├── docker-compose.yml   # GPU-enabled Jupyter Lab service
├── work/                # Mounted at /workspace (put notebooks and scripts here)
│   └── test_gpu.py
└── data/                # Mounted at /data (put datasets/models here)
```

## Volumes and ports

| Host path | Container path | Purpose |
| --- | --- | --- |
| `./work` | `/workspace` | Notebooks, training scripts, checkpoints |
| `./data` | `/data` | Datasets and downloaded models |

- Jupyter Lab is exposed at `http://localhost:8888`.
- The container runs with `NVIDIA_VISIBLE_DEVICES=all` and `NVIDIA_DRIVER_CAPABILITIES=compute,utility`, so all host GPUs are visible.

## Using Unsloth

Put your notebooks or scripts in `work/` and access them from Jupyter, or run a script directly:

```bash
docker run --gpus all -it --rm \
  -v "$(pwd)/work:/workspace" \
  -v "$(pwd)/data:/data" \
  unsloth-1080ti:latest \
  python /workspace/your_script.py
```

Minimal import check:

```python
from unsloth import FastLanguageModel

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="unsloth/llama-3-8b-bnb-4bit",
    max_seq_length=2048,
    dtype=None,
    load_in_4bit=True,
)
```

## Notes and troubleshooting

- **Pascal limitations:** The 1080 Ti does not support Flash Attention 2 or native bfloat16. Training will use fp16 and, if Flash Attention failed to build, Unsloth falls back to its standard attention. Use `dtype=torch.float16` when precision is specified explicitly.
- **4-bit training:** `bitsandbytes 0.43.1` is included for QLoRA-style 4-bit loading on Pascal.
- **Jupyter has no authentication:** The service binds to `0.0.0.0` port `8888` without a token. This is intended for local use; do not expose port 8888 to untrusted networks without adding a token or password.
- **Different GPU:** If you are not on Pascal, you can update the base image and PyTorch/Unsloth pins in `Dockerfile` to newer CUDA builds and remove the version workarounds.
- **Rebuilding after changes:** Changes to `Dockerfile` require re-running `./build.sh`; use `./stop.sh && ./run.sh` to restart with the new image.
