"""What a model takes besides text, and how big an image may be, in its processor's own terms.

An image costs VRAM twice: the vision tower's activations while it is encoded, which vLLM's
profiler reserves for the largest image it expects -- about 1 GiB on Qwen3.5-2B at the
processor's default (the user, 2026-12-20) -- and its tokens. The plugin chunks the tower's
MLP transients, so with a bounded image a vision tower costs next to nothing past its
weights. What bounds an image is each processor's own setting, read from vLLM and
transformers (2026-12-20):

| image processor | its limit | default | ~1 MP |
|---|---|---|---|
| Qwen2-VL's (Qwen3.5-4, Ornith) | `max_pixels` | 16.8 MP | 1,048,576 |
| HY-V4's (Hy4-flash) | `max_pixels` | 4.2 MP | 1,048,576 |
| Pixtral's (Mistral-Small-4) | `size.longest_edge`, pixels | 1,540 | 1,024 |
| Muse-Glimmer's | `max_image_tokens`, 28 px square each | 4,096 | 1,337 |
| Gemma 4's | `max_soft_tokens`: 70, 140, 280, 560 or 1,120 | 280 | 280 |
| Inkling-2's | none: padded to a 40 px grid, never resized | -- | -- |

Not `limit_mm_per_prompt`'s image width and height: those size only the profiler's dummy
image, and a larger real one is processed whole, past what was profiled.

And the profiler measures only the modality with the most tokens an item: with video or
audio allowed -- Gemma 4's 750-token audio, its 2,240-token clips -- an image's limit moves
nothing, and a clip is processed at its own defaults. So with images wanted, video and audio
are turned off where the model takes them: images are what is served, until video or audio
are features of their own.
"""

from __future__ import annotations

import math

#: The largest image served, by default: what vision on a small card was run at by hand.
IMAGE_PIXELS = 1024 * 1024
#: vLLM's processor cache, GiB: kept in the API server and in the engine core, each -- 4 by
#: default, 8 GiB of host RAM; a processed image is tens of MB at IMAGE_PIXELS, and one too
#: big for the cache is served uncached, not refused.
PROCESSOR_CACHE_GIB = 0.5
#: How many copies of that cache an engine keeps: the API server's and the engine core's.
PROCESSOR_CACHE_COPIES = 2

#: Gemma 4's soft token budgets, the only ones its processor takes.
GEMMA4_SOFT_TOKENS = (70, 140, 280, 560, 1120)


def image_limit(processor: dict | None, pixels: int = IMAGE_PIXELS) -> dict | None:
    """`mm_processor_kwargs` that hold an image to about `pixels`, in the terms its image
    processor takes -- or None: a processor this does not know, or one that cannot be held
    (Inkling-2's). From a checkpoint's facts (`facts_probe._processor`)."""
    image = (processor or {}).get("image") or {}
    kind = str(image.get("image_processor_type") or "")
    if kind.startswith(("Qwen2VLImageProcessor", "HYV4VLImageProcessor")):
        return {"max_pixels": int(pixels)}
    if kind.startswith("PixtralImageProcessor"):
        return {"size": {"longest_edge": int(math.isqrt(int(pixels)))}}
    if kind.startswith("MuseGlimmerImageProcessor"):
        side = int(image.get("patch_size") or 14) * int(image.get("merge_size") or 2)
        return {"max_image_tokens": max(int(pixels) // side ** 2, 1)}
    if kind.startswith(("Gemma4ImageProcessor", "Gemma4UnifiedImageProcessor")):
        per = (int(image.get("patch_size") or 16) * int(image.get("pooling_kernel_size") or 3)) ** 2
        fits = [t for t in GEMMA4_SOFT_TOKENS if t * per <= pixels]
        return {"max_soft_tokens": fits[-1] if fits else GEMMA4_SOFT_TOKENS[0]}
    return None


def others_off(processor: dict | None) -> dict:
    """`limit_mm_per_prompt` with what besides images the model takes turned off: out of the
    profiler's choice, and refused if asked for."""
    p = processor or {}
    return {**({"video": 0} if p.get("video") else {}), **({"audio": 0} if p.get("audio") else {})}
