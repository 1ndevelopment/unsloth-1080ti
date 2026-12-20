# Unsloth on GTX 1080 Ti

Docker environment for running [Unsloth](https://github.com/unslothai/unsloth) fine-tuning and [Unsloth Studio](https://github.com/unslothai/unsloth) on Pascal-generation GPUs (specifically the NVIDIA GeForce GTX 1080 Ti, compute capability `sm_61`). It pins CUDA, PyTorch, and Unsloth versions that still support Pascal instead of newer builds that require newer architectures.

## What's included

- **Base image:** `nvidia/cuda:11.8.0-cudnn8-devel-ubuntu22.04`
- **Training stack:** Python 3.10, PyTorch 2.4.0 + torchvision 0.19.0 + torchaudio 2.4.0 (CUDA 11.8 wheels)
- **Unsloth:** pinned to `2025.3.18` (`unsloth[colab-new]`)
- **Supporting libraries:** `xformers 0.0.27.post2`, `transformers 4.47.1`, `unsloth_zoo 2025.3.17`, `trl 0.9.6`, `peft 0.11.1`, `datasets 2.21.0`, `accelerate 0.34.1`, `bitsandbytes 0.43.3`, `rich`, `numpy<2`
- **Flash Attention:** `flash-attn 2.6.3` is attempted during build; if it cannot be built for Pascal it is skipped and the image build continues
- **Unsloth Studio:** web UI on port `8000`, installed at image build time from pinned upstream commit `68673b61f0baba174620cf2a1a79f860f51da720` into an isolated `uv`-managed Python 3.12 venv under `/opt/unsloth-studio` with CUDA 11.8 PyTorch
- **Studio GGUF inference:** pinned `unslothai/llama.cpp` CUDA 12 legacy prebuilt (`b13171-mix-b01aa90`, `sm_50/52/60/61`) installed into `/opt/unsloth-studio/llama.cpp/build-cuda/bin`, with CUDA 12 runtime wheels in Studio's venv so `llama-server` uses the GTX 1080 Ti
- **Process supervision:** `supervisord` runs Studio, a one-shot Studio password helper, and JupyterLab
- **Jupyter Lab:** served on port `8888` with no token (for local development)

## Requirements

- An NVIDIA GPU with a driver supporting CUDA 11.8
- [Docker](https://docs.docker.com/engine/install/)
- NVIDIA Container Toolkit, with the `nvidia` runtime available to Docker
- Network access during image build (GitHub, PyPI, and Node.js downloads for Studio)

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

3. Start the stack:

   ```bash
   ./run.sh
   ```

   Then open:

   - Unsloth Studio: <http://localhost:8000>
   - Jupyter Lab: <http://localhost:8888>

   Stop it with:

   ```bash
   ./stop.sh
   ```

### Studio login

Studio creates the admin user `unsloth` on first start.

- To set the initial password, provide `UNSLOTH_STUDIO_PASSWORD` before the first start:

  ```bash
  UNSLOTH_STUDIO_PASSWORD='choose-a-password' ./run.sh
  ```

  The password must be at least 8 characters and contain no whitespace.

- If `UNSLOTH_STUDIO_PASSWORD` is not set, Studio generates a password and the one-shot password helper prints the credentials in the container logs:

  ```bash
  docker compose logs -f unsloth
  ```

- `UNSLOTH_STUDIO_PASSWORD` is only used for initial setup. After a password is stored, changing the environment variable does not override it.

## Project layout

```text
.
├── build.sh             # Build the unsloth-1080ti:latest image
├── run.sh               # Start the stack with docker-compose
├── stop.sh              # Stop the stack with docker-compose
├── gpu_test.sh          # Run work/test_gpu.py in the container to verify GPU + Unsloth
├── Dockerfile           # CUDA 11.8 + Python 3.10 training stack + isolated Studio install
├── docker-compose.yml   # GPU-enabled Studio + Jupyter Lab service
├── work/                # Mounted at /workspace (put notebooks and scripts here)
│   └── test_gpu.py
└── data/                # Mounted at /data (put datasets/models here)
```

## Volumes and ports

| Host path | Container path | Purpose |
| --- | --- | --- |
| `./work` | `/workspace` | Notebooks, training scripts, checkpoints |
| `./data` | `/data` | Datasets and downloaded models |
| `./data` | `/workspace/data` | Same data exposed inside Studio's `/workspace` file browser |
| Docker volume `unsloth-instance` | `/var/lib/unsloth-studio` | Studio settings, login, and runtime state |

Studio is started with `UNSLOTH_STUDIO_MODELS_DIRS=/workspace`, which registers `/workspace` as a custom model folder automatically. GGUF files in `work/` and in its `data/` subfolder (`/workspace/data`) therefore show up in Studio's model picker without adding a folder manually.

- Unsloth Studio is exposed at `http://localhost:8000`.
- Jupyter Lab is exposed at `http://localhost:8888`.
- The container runs with `NVIDIA_VISIBLE_DEVICES=all` and `NVIDIA_DRIVER_CAPABILITIES=compute,utility`, so all host GPUs are visible.
- Studio state (including auth and settings) lives in the `studio-state` Docker volume, separate from the image-installed app. It persists across container recreation, `./stop.sh`, and image rebuilds. If upgrading an existing setup, back up the old container's `/opt/unsloth-studio` state before its first recreation; Docker cannot copy data out of the removed container automatically. To deliberately erase persisted state, run `docker compose down --volumes` (this permanently deletes saved Studio state).

## Using Unsloth

Use Unsloth Studio at <http://localhost:8000> for browser-based training and chat, or use Jupyter/scripts for the existing Python 3.10 training stack.

Put your notebooks or scripts in `work/` and access them from Jupyter, or run a script directly:

```bash
docker run --gpus all -it --rm \
  -v "$(pwd)/work:/workspace" \
  -v "$(pwd)/data:/data" \
  unsloth-1080ti:latest \
  python /workspace/your_script.py
```

Passing a command overrides the default Studio/Jupyter launcher.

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
- **4-bit training:** `bitsandbytes 0.43.3` is included for QLoRA-style 4-bit loading on Pascal.
- **Studio isolation:** Studio uses its own Python 3.12 venv and newer CUDA 11.8 PyTorch/Unsloth stack, so it does not modify the Python 3.10 training environment. Studio's newer stack is less battle-tested on Pascal than the pinned training stack.
- **Studio GGUF chat:** uses the bundled CUDA 12 legacy prebuilt and should list `CUDA0: NVIDIA GeForce GTX 1080 Ti` in `docker compose exec unsloth /opt/unsloth-studio/llama.cpp/build-cuda/bin/llama-server --list-devices`. Training through the existing stack remains GPU-enabled.
- **Studio password:** The generated password is printed by the one-shot password helper in the container logs. If you recreate the container without mounting `/opt/unsloth-studio`, Studio will bootstrap a new password.
- **Jupyter has no authentication:** The service binds to `0.0.0.0` port `8888` without a token. This is intended for local use; do not expose ports `8000` or `8888` to untrusted networks without adding authentication.
- **Different GPU:** If you are not on Pascal, you can update the base image and PyTorch/Unsloth pins in `Dockerfile` to newer CUDA builds and remove the version workarounds.
- **Rebuilding after changes:** Changes to `Dockerfile` require re-running `./build.sh`; use `./stop.sh && ./run.sh` to restart with the new image.
