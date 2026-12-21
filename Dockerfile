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
    ca-certificates libcurl4-openssl-dev supervisor bubblewrap ffmpeg \
    && ln -sf /usr/bin/python3.10 /usr/bin/python \
    && rm -rf /var/lib/apt/lists/*

# Upgrade pip
RUN python -m pip install --upgrade pip setuptools wheel

# Install PyTorch with CUDA 11.8 (unsloth 2025.3.18 requires torch>=2.4.0; the
# cu118 build still covers sm_61). xformers must come from the cu118 index too:
# PyPI wheels are built for CUDA 12.
RUN pip install torch==2.4.0 torchvision==0.19.0 torchaudio==2.4.0 \
    "xformers==0.0.27.post2" \
    --index-url https://download.pytorch.org/whl/cu118

# Install Unsloth and dependencies (compatible with 1080 Ti)
# Pin to a stable version from early 2025 that still supports sm_61.
# numpy must stay <2: torch 2.4.0 was compiled against the NumPy 1.x ABI.
# transformers 4.47.1: unsloth 2025.3.18 imports CompileConfig (absent in 4.46.3).
# unsloth_zoo pinned so a future release does not drag in newer transformers.
RUN pip install "numpy<2" \
    "unsloth[colab-new]==2025.3.18" \
    "unsloth_zoo==2025.3.17" \
    "trl==0.9.6" \
    "peft==0.11.1" \
    "transformers==4.47.1" \
    "datasets==2.21.0" \
    "accelerate==0.34.1" \
    "bitsandbytes==0.43.3" \
    "rich" \
    "vllm"

# flash-attn is optional: it is not supported on Pascal (sm_61) and its build
# must not abort the core install above.
RUN pip install psutil \
    && pip install flash-attn==2.6.3 --no-build-isolation \
    || echo "Flash Attention skipped (not supported on Pascal)"

# Verify install (unsloth itself refuses to import without a GPU, so check its
# module spec/metadata here; the real import is exercised by gpu_test.py)
RUN python -c "import importlib.metadata, importlib.util, numpy, torch; assert int(numpy.__version__.split('.')[0]) < 2, numpy.__version__; assert importlib.util.find_spec('unsloth') is not None; print(f'PyTorch: {torch.__version__}'); print(f'NumPy: {numpy.__version__}'); print(f'Unsloth: {importlib.metadata.version(\"unsloth\")}'); print(f'CUDA available: {torch.cuda.is_available()}'); print(f'GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"None\"}')"

# Install Unsloth Studio (web UI) in an isolated Python 3.12 venv so the
# Python 3.10 / PyTorch 2.4 training stack above stays untouched.
ENV UNSLOTH_STUDIO_HOME=/opt/unsloth-studio \
    UNSLOTH_STUDIO_APP=/opt/unsloth-studio-app \
    UNSLOTH_STUDIO_PORT=8000 \
    JUPYTER_PORT=8888 \
    UNSLOTH_DISABLE_VENDORED_FLA=1 \
    UNSLOTH_STUDIO_MODELS_DIRS=/workspace

# Split code from data in the same layer: the app dir is replaced with every image
# build, while the home holds Studio's mutable state (studio.db, auth, chats, uploads,
# caches) and is mounted as a volume. studio_home.sh links each app entry into the home
# at every container start, so the volume never freezes the code at an old image version.
RUN set -eux \
    && mkdir -p "${UNSLOTH_STUDIO_HOME}" \
    && git init -q "${UNSLOTH_STUDIO_HOME}/src" \
    && cd "${UNSLOTH_STUDIO_HOME}/src" \
    && git remote add origin https://github.com/unslothai/unsloth \
    && git fetch -q --depth 1 origin 68673b61f0baba174620cf2a1a79f860f51da720 \
    && git checkout -q FETCH_HEAD \
    && UNSLOTH_STUDIO_HOME="${UNSLOTH_STUDIO_HOME}" \
        UNSLOTH_PYTHON=3.12 \
        UNSLOTH_TORCH_INDEX_FAMILY=cu118 \
        UNSLOTH_ZOO_REF=main \
        UNSLOTH_SKIP_AUTOSTART=1 \
        UNSLOTH_ALLOW_CPU=1 \
        bash install.sh --local \
    && cp "${UNSLOTH_STUDIO_HOME}/src/docker/studio_run.sh" /usr/local/bin/unsloth-studio-run \
    && cp "${UNSLOTH_STUDIO_HOME}/src/docker/studio_password.sh" /usr/local/bin/unsloth-studio-password \
    && cp "${UNSLOTH_STUDIO_HOME}/src/docker/studio_home.sh" /usr/local/bin/unsloth-studio-home \
    && chmod +x /usr/local/bin/unsloth-studio-run /usr/local/bin/unsloth-studio-password /usr/local/bin/unsloth-studio-home \
    && sed -i 's|exec "${STUDIO_HOME}/bin/unsloth" studio|exec /opt/unsloth-studio/bin/unsloth studio|' /usr/local/bin/unsloth-studio-run \
    && rm -rf "${UNSLOTH_STUDIO_HOME}/src/.git" \
              "${UNSLOTH_STUDIO_HOME}/src/studio/frontend/node_modules" \
              "${UNSLOTH_STUDIO_HOME}/cache/uv" \
              /root/.cache \
    && "${UNSLOTH_STUDIO_HOME}/unsloth_studio/bin/python" -c "import sys, torch, studio; print('Studio venv Python', sys.version.split()[0], 'torch', torch.__version__); assert sys.version_info[:2] == (3, 12); assert torch.version.cuda == '11.8'; assert studio.__file__.startswith('${UNSLOTH_STUDIO_HOME}/src/')" \
    && test -f "${UNSLOTH_STUDIO_HOME}/src/studio/frontend/dist/index.html" \
    && mkdir -p "${UNSLOTH_STUDIO_APP}" \
    && find "${UNSLOTH_STUDIO_HOME}" -mindepth 1 -maxdepth 1 ! -name cache -exec mv -t "${UNSLOTH_STUDIO_APP}" {} + \
    && /usr/local/bin/unsloth-studio-home

# Install JupyterLab into the Studio venv so supervisord can find the `jupyter`
# command (it is not installed by the Studio installer).
RUN /opt/unsloth-studio/unsloth_studio/bin/python -m pip install --no-cache-dir jupyter jupyterlab

# Studio's installer source-builds llama.cpp for the CPU because this image's nvcc
# is 11.8, below its 12.4 floor. Add the pinned upstream CUDA 12 "legacy" prebuilt
# (sm_50/52/60/61) beside the CPU build instead. The build-cuda sibling is picked
# automatically by Studio's GPU-capable binary discovery. Symlink the CUDA 12
# runtime beside libggml-cuda.so ($ORIGIN runpath) so llama-server also runs
# standalone without Studio's loader environment.
RUN set -eux \
    && site="${UNSLOTH_STUDIO_HOME}/unsloth_studio/lib/python3.12/site-packages" \
    && "${UNSLOTH_STUDIO_HOME}/unsloth_studio/bin/python" -m pip install --no-cache-dir --no-deps \
        nvidia-cuda-runtime-cu12==12.8.90 \
        nvidia-cublas-cu12==12.8.5.5 \
    && tmp="$(mktemp -d)" \
    && curl -fsSL --retry 3 \
        https://github.com/unslothai/llama.cpp/releases/download/b13171-mix-b01aa90/app-b13171-mix-b01aa90-linux-x64-cuda12-legacy.tar.gz \
        -o "$tmp/llama-cuda12.tar.gz" \
    && echo "3f88976737888c92fa51c8380b3f70753301fb5b2f2d92978f619b3035aeca01  $tmp/llama-cuda12.tar.gz" \
        | sha256sum -c - \
    && mkdir -p "${UNSLOTH_STUDIO_HOME}/llama.cpp/build-cuda/bin" \
    && tar -xzf "$tmp/llama-cuda12.tar.gz" -C "${UNSLOTH_STUDIO_HOME}/llama.cpp/build-cuda/bin" \
    && rm -rf "$tmp" \
    && test -x "${UNSLOTH_STUDIO_HOME}/llama.cpp/build-cuda/bin/llama-server" \
    && test -e "${site}/nvidia/cuda_runtime/lib/libcudart.so.12" \
    && test -e "${site}/nvidia/cublas/lib/libcublas.so.12" \
    && test -e "${site}/nvidia/cublas/lib/libcublasLt.so.12" \
    && ln -sfn "${site}/nvidia/cuda_runtime/lib/libcudart.so.12" \
        "${UNSLOTH_STUDIO_HOME}/llama.cpp/build-cuda/bin/libcudart.so.12" \
    && ln -sfn "${site}/nvidia/cublas/lib/libcublas.so.12" \
        "${UNSLOTH_STUDIO_HOME}/llama.cpp/build-cuda/bin/libcublas.so.12" \
    && ln -sfn "${site}/nvidia/cublas/lib/libcublasLt.so.12" \
        "${UNSLOTH_STUDIO_HOME}/llama.cpp/build-cuda/bin/libcublasLt.so.12" \
    && ldd "${UNSLOTH_STUDIO_HOME}/llama.cpp/build-cuda/bin/libggml-cuda.so" > /tmp/ggml-cuda.ldd \
    && awk '/not found/ && $1 != "libcuda.so.1" { print; bad = 1 } END { exit bad }' /tmp/ggml-cuda.ldd \
    && rm -f /tmp/ggml-cuda.ldd

RUN printf '%s\n' \
    '[unix_http_server]' \
    'file=/run/supervisor.sock' \
    'chmod=0700' \
    '' \
    '[supervisorctl]' \
    'serverurl=unix:///run/supervisor.sock' \
    '' \
    '[rpcinterface:supervisor]' \
    'supervisor.rpcinterface_factory = supervisor.rpcinterface:make_main_rpcinterface' \
    '' \
    '[supervisord]' \
    'nodaemon=true' \
    'pidfile=/run/supervisord.pid' \
    'logfile=/dev/null' \
    'logfile_maxbytes=0' \
    'loglevel=info' \
    '' \
    '[program:studio]' \
    'command=/usr/local/bin/unsloth-studio-run' \
    'directory=/workspace' \
    'autostart=true' \
    'autorestart=unexpected' \
    'exitcodes=0' \
    'startretries=3' \
    'startsecs=5' \
    'stopwaitsecs=150' \
    'killasgroup=true' \
    'environment=HOME="/root",USER="root"' \
    'stdout_logfile=/dev/stdout' \
    'stdout_logfile_maxbytes=0' \
    'stderr_logfile=/dev/stderr' \
    'stderr_logfile_maxbytes=0' \
    '' \
    '[program:studio-password]' \
    'command=/usr/local/bin/unsloth-studio-password' \
    'autostart=true' \
    'autorestart=false' \
    'startsecs=0' \
    'exitcodes=0' \
    'environment=HOME="/root",USER="root"' \
    'stdout_logfile=/dev/stdout' \
    'stdout_logfile_maxbytes=0' \
    'stderr_logfile=/dev/stderr' \
    'stderr_logfile_maxbytes=0' \
    '' \
    '[program:jupyter]' \
    'command=jupyter lab --ip=0.0.0.0 --port=8888 --no-browser --allow-root --NotebookApp.token=' \
    'directory=/workspace' \
    'autostart=true' \
    'autorestart=true' \
    'startsecs=5' \
    'environment=HOME="/root",USER="root"' \
    'stdout_logfile=/dev/stdout' \
    'stdout_logfile_maxbytes=0' \
    'stderr_logfile=/dev/stderr' \
    'stderr_logfile_maxbytes=0' \
    > /etc/supervisor/supervisord.conf \
    && printf '%s\n' \
    '#!/usr/bin/env bash' \
    'set -euo pipefail' \
    'if [[ -x /usr/local/bin/unsloth-studio-home ]]; then /usr/local/bin/unsloth-studio-home || exit 1; fi' \
    'export JUPYTER_PORT="${JUPYTER_PORT:-8888}"' \
    'export UNSLOTH_STUDIO_PORT="${UNSLOTH_STUDIO_PORT:-8000}"' \
    'export PATH="/opt/unsloth-studio/unsloth_studio/bin:${PATH}"' \
    'export UNSLOTH_STUDIO_HOME="${UNSLOTH_STUDIO_HOME:-/opt/unsloth-studio}"' \
    'mkdir -p "$UNSLOTH_STUDIO_HOME"' \
    'export UNSLOTH_JUPYTER_NOTE="no password (token disabled)"' \
    'INITIAL_FILE="${UNSLOTH_STUDIO_INITIAL_PASSWORD_FILE:-/run/unsloth/studio-initial-password}"' \
    'rm -f "$INITIAL_FILE"' \
    'if /usr/local/bin/unsloth-studio-run --stored; then' \
    '    UNSLOTH_STUDIO_PASSWORD_STATE=stored' \
    'elif [[ -n "${UNSLOTH_STUDIO_PASSWORD:-}" ]]; then' \
    '    mkdir -p "$(dirname "$INITIAL_FILE")"' \
    '    (umask 077 && printf "%s" "$UNSLOTH_STUDIO_PASSWORD" > "$INITIAL_FILE")' \
    '    UNSLOTH_STUDIO_PASSWORD_STATE=initial' \
    'else' \
    '    UNSLOTH_STUDIO_PASSWORD_STATE=generated' \
    'fi' \
    'unset UNSLOTH_STUDIO_PASSWORD' \
    'export UNSLOTH_STUDIO_PASSWORD_STATE' \
    'exec supervisord -c /etc/supervisor/supervisord.conf' \
    > /usr/local/bin/unsloth-studio-launch \
    && chmod +x /usr/local/bin/unsloth-studio-launch

WORKDIR /workspace
EXPOSE 8000 8888

# Start Unsloth Studio (:8000) and JupyterLab (:8888) under supervisord.
CMD ["/usr/local/bin/unsloth-studio-launch"]

