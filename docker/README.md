# vllm-untwisted image

The manager, its router and its UI, on top of the plugin's serve image
(`yeasah/vllm-exl3-serve`), which brings vLLM, the plugin and exllamav3 in `/root/.venv`.
untwisted runs from a venv of its own, `/opt/untwisted`.

    podman build -f docker/Dockerfile -t localhost/vllm-untwisted:dev \
        --build-arg BASE=localhost/yeasah/vllm-exl3-serve:<tag> .
    docker compose -f docker/compose.yml up       # or podman-compose

The base has to carry the plugin's installed screening tools (`vllm_exl3_plugin.tools`):
untwisted reads checkpoint facts through them, so rendering and fitting need them. 0.12 and
earlier serve configurations by hand but cannot fit; 0.13 fits (checked: a MoE fitted and
trimmed inside the container, the bandwidth probe included).

Volumes: `/data` for the store; `/root/.cache` for every cache an engine fills -- the
Hugging Face hub (usually the host's, mounted over it), vLLM's compile cache, FlashInfer's,
and three the image moves onto it from their defaults outside it: Triton's, torch
inductor's, and the CUDA driver's JIT cache. Without that volume every container compiles
everything again: a 1B model started in 143 s cold, 17 s warm, and 191 s "warm" before the
driver's cache was moved.

Ports: 8080, the management API and UI -- no authentication yet, so the compose file
publishes it on loopback only; 8020, the OpenAI-compatible router, for clients (router API
keys are not built yet either).

Running by hand with podman, as the compose file does:

    podman run --device nvidia.com/gpu=all --ipc=host --init \
        -p 127.0.0.1:8080:8080 -p 8020:8020 \
        -v untwisted-data:/data -v untwisted-cache:/root/.cache \
        -v ~/.cache/huggingface:/root/.cache/huggingface:z \
        localhost/vllm-untwisted:dev
