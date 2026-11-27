#!/usr/bin/env python3
"""Send one Kimi-K3 chat request carrying many large images.

Purpose: reproduce the request-level "CUDA out of memory" raised by
tokenizer-side GPU image preprocessing, and check that
SGLANG_K3_IMAGE_PREPROCESS_MODE=cpu makes it go away.

Why the payload looks the way it does:
  * Every image has the same size, so `_gpu_preprocess_images` puts all of
    them in ONE resize group and ONE source-shape batch. That gives one large
    `torch.cat` plus a float32 copy for the bicubic resize, roughly
    N * 3 * W * H * (1 + 4) bytes on the serving GPU.
  * They are JPEG, so the GPU path decodes them with nvJPEG straight into
    device memory (another N * 3 * W * H bytes that stays alive).
  * Each run uses a fresh nonce, so the 256 MiB preprocess-artifact cache and
    the embedding cache never hit, even with caching enabled.

Usage:
  python3 k3_mm_oom_repro.py --url http://<router-or-prefill>:37878 --dry-run
  python3 k3_mm_oom_repro.py --url http://<router-or-prefill>:37878
"""

import argparse
import base64
import io
import json
import os
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image


def make_base(width: int, height: int) -> np.ndarray:
    """Very low-frequency gradient, computed once.

    GPU memory depends only on pixel count, not on JPEG bytes, so the content
    is chosen to compress as well as possible: the router rejects request
    bodies over ~70 MB before anything reaches sglang.
    """
    yy = np.linspace(0, 1, height, dtype=np.float32)[:, None]
    xx = np.linspace(0, 1, width, dtype=np.float32)[None, :]
    channels = [
        (64.0 + 128.0 * (xx * (c + 1) / 3 + yy * (3 - c) / 3) / 2)
        .clip(0, 255)
        .astype(np.uint8)
        for c in range(3)
    ]
    return np.stack(channels, axis=-1)


def make_jpeg(base: np.ndarray, index: int, nonce: int, quality: int) -> bytes:
    """Base image plus a random block, so bytes are unique per image and per run."""
    rng = np.random.default_rng((nonce << 16) ^ index)
    img = base.copy()
    img[:64, :64] = rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8)
    buf = io.BytesIO()
    # optimize=True builds per-image Huffman tables: same pixels, ~2.5x fewer
    # bytes on this content. Stay baseline (not progressive) so the server
    # takes the same nvJPEG GPU decode path a normal photo would.
    Image.fromarray(img).save(buf, format="JPEG", quality=quality, optimize=True)
    return buf.getvalue()


def build_payload(args, nonce: int):
    t0 = time.time()
    base = make_base(args.width, args.height)
    with ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 4)) as pool:
        jpegs = list(
            pool.map(
                lambda i: make_jpeg(base, i, nonce, args.quality),
                range(args.num_images),
            )
        )
    gen_s = time.time() - t0

    content = [
        {
            "type": "text",
            "text": f"[run {nonce}] There are {args.num_images} images. "
            "Reply with one word.",
        }
    ]
    for data in jpegs:
        b64 = base64.b64encode(data).decode("ascii")
        content.append(
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}}
        )

    payload = {
        "model": args.model,
        "messages": [{"role": "user", "content": content}],
        "max_tokens": args.max_tokens,
        "temperature": 0,
        "stream": False,
    }
    body = json.dumps(payload).encode("utf-8")
    jpeg_mb = sum(len(j) for j in jpegs) / 2**20
    return body, jpeg_mb, gen_s


def estimate_gpu_gib(args) -> float:
    # nvJPEG output (uint8, kept alive) + concatenated source batch (uint8)
    # + float32 copy for resize. A lower bound: it ignores the resize output,
    # the patchify output and the final concat.
    per_img = 3 * args.width * args.height
    return args.num_images * per_img * (1 + 1 + 4) / 2**30


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--url", default="http://127.0.0.1:37878",
                   help="Router or prefill server base URL")
    p.add_argument("--model", default="k3-cpupre")
    p.add_argument("--num-images", type=int, default=128)
    p.add_argument("--width", type=int, default=5120)
    p.add_argument("--height", type=int, default=5120)
    p.add_argument("--quality", type=int, default=75)
    p.add_argument("--max-body-mb", type=float, default=65,
                   help="Refuse to send above this size; the router drops "
                   "bodies over ~70 MB with a bare connection reset")
    p.add_argument("--max-tokens", type=int, default=8)
    p.add_argument("--timeout", type=float, default=1800)
    p.add_argument("--nonce", type=int, default=None,
                   help="Fixed seed; default is time-based so every run is a cache miss")
    p.add_argument("--dry-run", action="store_true",
                   help="Build the payload and print sizes, do not send")
    args = p.parse_args()

    nonce = args.nonce if args.nonce is not None else time.time_ns() & 0xFFFFFFFF
    body, jpeg_mb, gen_s = build_payload(args, nonce)
    print(f"nonce={nonce} images={args.num_images} size={args.width}x{args.height} "
          f"jpeg_total={jpeg_mb:.1f}MiB body={len(body)/2**20:.1f}MiB gen={gen_s:.1f}s")
    print(f"GPU-preprocess lower-bound estimate: ~{estimate_gpu_gib(args):.1f} GiB "
          "(mode=gpu / auto; mode=cpu should allocate none of this)")
    body_mb = len(body) / 2**20
    if body_mb > args.max_body_mb:
        print(f"body {body_mb:.1f}MiB exceeds --max-body-mb {args.max_body_mb}: "
              "the router would reset the connection before sglang sees it. "
              "Lower --quality, or use more, smaller images.")
        return 3
    if args.dry_run:
        return 0

    url = args.url.rstrip("/") + "/v1/chat/completions"
    req = urllib.request.Request(
        url, data=body, method="POST",
        headers={"Content-Type": "application/json"},
    )
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=args.timeout) as resp:
            status, text = resp.status, resp.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        status, text = e.code, e.read().decode("utf-8", "replace")
    except Exception as e:  # connection reset, timeout, ...
        print(f"REQUEST FAILED after {time.time()-t0:.1f}s: {type(e).__name__}: {e}")
        return 2
    elapsed = time.time() - t0

    oom = "out of memory" in text.lower()
    print(f"HTTP {status} in {elapsed:.1f}s  oom_in_body={oom}")
    if status == 200:
        try:
            data = json.loads(text)
            print("reply:", data["choices"][0]["message"]["content"][:200])
            print("usage:", data.get("usage"))
        except Exception:
            print(text[:1000])
    else:
        print(text[:2000])
    return 1 if oom else 0


if __name__ == "__main__":
    sys.exit(main())

