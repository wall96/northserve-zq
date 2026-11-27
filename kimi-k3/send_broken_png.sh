#!/usr/bin/env bash
# Send a chat request carrying a corrupted PNG, to check it returns 400 (not 500).
#
# The PNG has a valid header, so PIL opens it; its second IDAT chunk has a
# damaged type (b"\x00IEN"), so decoding fails with
#   SyntaxError: broken PNG file (chunk b'\x00IEN')
# which is the production error. Only python3 stdlib + curl are needed.
#
# Usage:
#   bash send_broken_png.sh <base_url> <model> [case]
#   bash send_broken_png.sh http://10.51.5.79:38848 k3-cpupre
#   bash send_broken_png.sh http://10.51.5.79:38848 k3-cpupre garbage
# case: broken_png (default) | garbage   (garbage = bytes that are not an image)
#
# Expected after the fix:
#   broken_png -> 400  "Could not decode image: image is corrupted or truncated"
#   garbage    -> 400  "Could not decode image: cannot identify image file"
set -euo pipefail

URL="${1:?usage: $0 <base_url> <model> [broken_png|garbage]}"
MODEL="${2:?usage: $0 <base_url> <model> [broken_png|garbage]}"
CASE="${3:-broken_png}"
BODY="$(mktemp /tmp/broken_image_req.XXXXXX.json)"
trap 'rm -f "$BODY"' EXIT

python3 - "$MODEL" "$CASE" > "$BODY" <<'PY'
import base64, json, os, struct, sys, zlib

model, case = sys.argv[1], sys.argv[2]

def chunk(kind, payload):
    crc = zlib.crc32(kind + payload) & 0xFFFFFFFF
    return struct.pack(">I", len(payload)) + kind + payload + struct.pack(">I", crc)

def broken_png(size=64):
    # Random pixels so the compressed stream is long enough to split in two.
    raw = b"".join(b"\x00" + os.urandom(size * 3) for _ in range(size))
    pixels = zlib.compress(raw)
    half = len(pixels) // 2
    header = struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0)  # 8-bit RGB
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header)
            + chunk(b"IDAT", pixels[:half])
            + chunk(b"\x00IEN", pixels[half:])     # damaged chunk type
            + chunk(b"IEND", b""))

if case == "broken_png":
    data, mime = broken_png(), "image/png"
elif case == "garbage":
    data, mime = b"this is not an image " * 8, "image/png"
else:
    sys.exit(f"unknown case: {case}")

b64 = base64.b64encode(data).decode()
print(json.dumps({
    "model": model,
    "messages": [{"role": "user", "content": [
        {"type": "text", "text": "Describe this image."},
        {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
    ]}],
    "max_tokens": 8,
    "temperature": 0,
}))
PY

echo "case=$CASE  model=$MODEL  url=$URL/v1/chat/completions  body=$(wc -c < "$BODY") bytes"
curl -sS -m 120 -o /dev/stdout -w '\nHTTP %{http_code}\n' \
  -H "Content-Type: application/json" \
  --data-binary @"$BODY" \
  "$URL/v1/chat/completions"

