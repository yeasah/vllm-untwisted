# vllm-untwisted: the manager, its router and UI, on top of the plugin's serve image, which
# brings the rest of the stack -- vLLM, the plugin, exllamav3 -- in /root/.venv.
#
#   docker build -f docker/Dockerfile -t vllm-untwisted .
#   docker build -f docker/Dockerfile --build-arg BASE=yeasah/vllm-exl3-serve:<tag> ...
#
# untwisted gets a venv of its own (/opt/untwisted): the manager and the engine are kept
# apart (docs/design/platform.md, "Platform"), and the engine's venv stays first on PATH, so `vllm
# serve` and the scripts untwisted runs in the engine's environment find it.

ARG BASE=yeasah/vllm-exl3-serve:latest
ARG NODE=node:22.23.5-slim
ARG PYTHON_BUILD=python:3.12-slim

# -- the UI: typechecked, tested, built into the package --------------------------------
FROM ${NODE} AS ui
ENV PLAYWRIGHT_SKIP_BROWSER_DOWNLOAD=1
WORKDIR /src/frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY frontend/ ./
RUN mkdir -p /src/vllm_untwisted && npm run build

# -- the wheel, with the UI inside it ----------------------------------------------------
FROM ${PYTHON_BUILD} AS wheel
WORKDIR /src
COPY pyproject.toml README.md LICENSE ./
COPY vllm_untwisted/ vllm_untwisted/
COPY --from=ui /src/vllm_untwisted/ui/ vllm_untwisted/ui/
RUN pip wheel --no-cache-dir --no-deps -w /wheels . \
    && python -c "import zipfile, glob; \
names = zipfile.ZipFile(glob.glob('/wheels/*.whl')[0]).namelist(); \
assert 'vllm_untwisted/ui/index.html' in names, 'the UI is not in the wheel'"

# -- the appliance ---------------------------------------------------------------------
FROM ${BASE}
# The base's system interpreter, not the engine venv's `python` that leads PATH.
ARG UNTWISTED_PYTHON=/usr/bin/python3
COPY --from=wheel /wheels/ /tmp/wheels/
RUN ${UNTWISTED_PYTHON} -m venv /opt/untwisted \
    && /opt/untwisted/bin/pip install --no-cache-dir /tmp/wheels/*.whl \
    && ln -s /opt/untwisted/bin/untwisted /usr/local/bin/untwisted \
    && rm -rf /tmp/wheels
COPY docker/entrypoint.sh /usr/local/bin/untwisted-entrypoint

# The store; the Hugging Face cache and the compile caches are the base's (/root/.cache).
ENV UNTWISTED_STORE=/data/configs.db
VOLUME /data

# Every compiler's cache on the cache volume. Three default outside it, and without them
# every container compiles again: Triton's (~/.triton), torch inductor's (/tmp/torchinductor_*),
# and the CUDA driver's, which turns kernels shipped only as PTX into this card's code at load
# (~/.nv/ComputeCache) -- the slowest of them: a 1B model's FlashInfer autotune and CUDA graph
# capture took a minute every start, against a second warm on the host, whose driver cache
# had reached its 1 GiB default; four here.
ENV TRITON_CACHE_DIR=/root/.cache/triton \
    TORCHINDUCTOR_CACHE_DIR=/root/.cache/torchinductor \
    CUDA_CACHE_PATH=/root/.cache/nv/ComputeCache \
    CUDA_CACHE_MAXSIZE=4294967296
# untwisted keeps ambient tuning variables from engines (engine/runtime.py); these the image
# means them to have.
ENV UNTWISTED_ENGINE_ENV="VLLM_WSL2_ENABLE_PIN_MEMORY TRITON_CACHE_DIR TORCHINDUCTOR_CACHE_DIR \
CUDA_CACHE_PATH CUDA_CACHE_MAXSIZE"

# Management API and UI; the OpenAI-compatible router.
EXPOSE 8080 8020

ENTRYPOINT ["/usr/local/bin/untwisted-entrypoint"]
CMD ["serve", "--host", "0.0.0.0", "--port", "8080", \
     "--router-host", "0.0.0.0", "--router-port", "8020"]
