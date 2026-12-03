#!/bin/bash
# vllm-untwisted entrypoint: say what the stack was built from, clear stale build locks on
# the cache volume, then `untwisted` with the container's arguments.
#
# The lock sweep is the plugin's (docker/serve/entrypoint.sh in vllm-exl3-plugin, which says
# why: torch's JIT builds leave existence-based locks behind when killed, and a waiter polls
# them for ever). Here nothing holds a lock yet either -- untwisted starts every engine -- so
# every one found is stale, unless another live container shares the volume:
# EXL3_SWEEP_STALE_LOCKS=0 there.
set -u

manifest=/usr/local/share/vllm-exl3-serve/manifest.txt
[ -f "$manifest" ] && cat "$manifest" >&2
untwisted_version=$(/opt/untwisted/bin/python -c \
    'from importlib.metadata import version; print(version("vllm-untwisted"))' 2>/dev/null)
echo "vllm-untwisted ${untwisted_version:-?}" >&2

if [ "${EXL3_SWEEP_STALE_LOCKS:-1}" != "0" ]; then
    ext_dir="${TORCH_EXTENSIONS_DIR:-$HOME/.cache/torch_extensions}"
    for lock in "$ext_dir"/*/lock "$ext_dir"/*/*/lock; do
        [ -f "$lock" ] || continue
        echo "untwisted: removing stale build lock $lock (EXL3_SWEEP_STALE_LOCKS=0 keeps it)" >&2
        rm -f -- "$lock"
    done
fi

exec untwisted "$@"
