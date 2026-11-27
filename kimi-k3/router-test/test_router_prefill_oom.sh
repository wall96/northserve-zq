#!/usr/bin/env bash
set -euo pipefail

ROUTER_URL="${ROUTER_URL:-http://127.0.0.1:31058}"
MODEL="${MODEL:-k3-pd-abort}"
WIDTH="${WIDTH:-12000}"
HEIGHT="${HEIGHT:-12000}"
PAD_BYTES="${PAD_BYTES:-67108864}"
IMAGE_COUNT="${IMAGE_COUNT:-1}"
MAX_TOKENS="${MAX_TOKENS:-1}"
RANDOM_PAD="${RANDOM_PAD:-0}"

# Synthetic image stress input: it does not guarantee a Prefill OOM.
# Trailing PNG padding increases HTTP body size, not image token count.
# Confirm the actual failure and D request lifetime from worker logs.
payload="$(mktemp)"
headers="$(mktemp)"
body="$(mktemp)"
trap 'rm -f "$payload" "$headers" "$body"' EXIT

echo "Generating ${WIDTH}x${HEIGHT} PNG, padding=${PAD_BYTES} bytes ..."

python3 - "$payload" "$WIDTH" "$HEIGHT" "$PAD_BYTES" "$MODEL" "$IMAGE_COUNT" "$MAX_TOKENS" "$RANDOM_PAD" <<'PY'
import base64
import json
import os
import struct
import sys
import uuid
import zlib

out, w, h, pad, model, image_count, max_tokens, random_pad = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5], int(sys.argv[6]), int(sys.argv[7]), int(sys.argv[8])
if w <= 0 or h <= 0 or pad < 0 or image_count <= 0 or max_tokens <= 0:
    raise SystemExit("WIDTH/HEIGHT/IMAGE_COUNT/MAX_TOKENS must be positive; PAD_BYTES must be nonnegative.")

# Compress row by row to avoid allocating the full uncompressed image
# in the test client. This preserves the same RGB image dimensions.
pixel = os.urandom(3) if random_pad else b"\xff\xff\xff"
row = b"\x00" + (pixel * w)
compressor = zlib.compressobj(level=1)
parts = []
for _ in range(h):
    part = compressor.compress(row)
    if part:
        parts.append(part)
parts.append(compressor.flush())
compressed = b"".join(parts)

def chunk(kind, data):
    return (
        struct.pack(">I", len(data))
        + kind
        + data
        + struct.pack(">I", zlib.crc32(kind + data) & 0xffffffff)
    )

png = (
    b"\x89PNG\r\n\x1a\n"
    + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
    + chunk(b"IDAT", compressed)
    + chunk(b"IEND", b"")
)
tail = os.urandom(pad) if random_pad else (b"\x00" * pad)
blob = png + tail
data_url = "data:image/png;base64," + base64.b64encode(blob).decode("ascii")
rid = "pd-oom-test-" + uuid.uuid4().hex
content = []
for _ in range(image_count):
    content.append({"type": "image_url", "image_url": {"url": data_url}})
content.append({"type": "text", "text": "请简洁回答：这是一次 Prefill 大图片压力测试。"})
request = {
    "model": model,
    "rid": rid,
    "messages": [{
        "role": "user",
        "content": content
    }],
    "stream": True,
    "stream_options": {"include_usage": True},
    "max_tokens": max_tokens,
    "temperature": 0
}
with open(out, "w") as f:
    json.dump(request, f, separators=(",", ":"))
print("Request rid: " + rid)
PY

echo "Request size: $(du -h "$payload" | awk '{print $1}')"
echo "Target Router: $ROUTER_URL"

before="$(curl -sS --connect-timeout 10 --max-time 15 "$ROUTER_URL/metrics" \
  | awk '/sgl_router_pd_decode_abort_requests_total/{print}' || true)"

curl_rc=0
curl -sS --no-buffer --connect-timeout 10 \
  -X POST "$ROUTER_URL/v1/chat/completions" \
  -H 'content-type: application/json' \
  --data-binary @"$payload" \
  -D "$headers" \
  -o "$body" \
  -w '\nHTTP_STATUS=%{http_code}\n' || curl_rc=$?

echo '--- response headers ---'
cat "$headers"
echo '--- response body (last 4 KiB) ---'
tail -c 4096 "$body"
echo
echo "curl exit code: $curl_rc"

sleep 3

echo '--- abort metrics before ---'
echo "$before"
echo '--- abort metrics after ---'
curl -sS --connect-timeout 10 --max-time 15 "$ROUTER_URL/metrics" \
  | grep 'sgl_router_pd_decode_abort_requests_total' || true

echo 'Confirm Prefill OOM/HTTP 500 and Decode request cleanup using the rid above.'
echo 'An abort success counter means the RPC was accepted; it does not prove GPU memory release.'
exit "$curl_rc"
