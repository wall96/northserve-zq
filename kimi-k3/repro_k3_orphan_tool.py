#!/usr/bin/env python3
"""Reproduce Kimi K3's "tool messages need a resolvable tool name" rejection.

K3's chat encoder (encoding_k3.py) raises when a role=tool message carries no
`tool`/`name` and cannot borrow one from a preceding assistant tool_call by
order. In PD mode both prefill and decode hit it; whichever answers first wins.
The old router masked a prefill rejection as
"prefill worker rejected the request"; the fixed router passes the prefill
4xx body through, so the client always sees the K3 message.

x-router-error-code tells the two paths apart:
  prefill_request_rejected -> prefill answered first (router passthrough)
  (absent)                 -> decode answered first (decode body forwarded)

Usage:
  python3 repro_k3_orphan_tool.py --url http://10.51.5.61:38848 --key sk-xxx
  python3 repro_k3_orphan_tool.py --url http://host:port/v1/chat/completions \
      --key sk-xxx --model k3-online --stream --repeat 20

Use --repeat to hit both race outcomes; on an old router some runs show the
generic message.

Only the standard library is used.
"""

import argparse
import json
import sys
import urllib.error
import urllib.request

OLD = "prefill worker rejected the request"
K3_RAW = "Kimi K3 tool messages need a resolvable tool name"


def cases(model: str, stream: bool) -> list[tuple[str, dict]]:
    base = {"model": model, "max_tokens": 16, "temperature": 0, "stream": stream}
    return [
        (
            # No assistant message at all, so there is no tool_call to match.
            "orphan tool after user",
            {
                **base,
                "messages": [
                    {"role": "user", "content": "What is the weather in Beijing?"},
                    {"role": "tool", "tool_call_id": "call_0", "content": "sunny, 25C"},
                ],
            },
        ),
        (
            # One tool_call but two unnamed tool results: the second has no
            # tool_call left to match by order.
            "more tool results than tool_calls",
            {
                **base,
                "messages": [
                    {"role": "user", "content": "What is the weather in Beijing?"},
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "call_0",
                                "type": "function",
                                "function": {
                                    "name": "get_weather",
                                    "arguments": "{\"city\": \"Beijing\"}",
                                },
                            }
                        ],
                    },
                    {"role": "tool", "tool_call_id": "call_0", "content": "sunny, 25C"},
                    {"role": "tool", "tool_call_id": "call_1", "content": "humidity 40%"},
                ],
            },
        ),
    ]


def normalize_url(url: str) -> str:
    url = url.rstrip("/")
    if url.endswith("/chat/completions"):
        return url
    if url.endswith("/v1"):
        return url + "/chat/completions"
    return url + "/v1/chat/completions"


def send(url: str, key: str, body: dict, timeout: float) -> tuple[int, dict, str]:
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, dict(resp.headers), resp.read().decode(errors="replace")
    except urllib.error.HTTPError as e:
        return e.code, dict(e.headers), e.read().decode(errors="replace")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--url", required=True, help="router base URL or full /v1/chat/completions URL")
    ap.add_argument("--key", required=True, help="API key, sent as Bearer token")
    ap.add_argument("--model", default="k3-online")
    ap.add_argument("--stream", action="store_true", help="send stream=true requests")
    ap.add_argument("--timeout", type=float, default=60)
    ap.add_argument("--repeat", type=int, default=1, help="send each case N times")
    args = ap.parse_args()

    url = normalize_url(args.url)
    print(f"POST {url}  model={args.model}  stream={args.stream}  repeat={args.repeat}\n")
    failed = 0
    for name, body in cases(args.model, args.stream) * args.repeat:
        try:
            status, headers, text = send(url, args.key, body, args.timeout)
        except Exception as e:  # network errors, timeouts
            print(f"[{name}] request failed: {e}\n")
            failed += 1
            continue
        code = headers.get("x-router-error-code") or headers.get("X-Router-Error-Code")
        print(f"[{name}] HTTP {status}  x-router-error-code={code}")
        print(f"  body: {text[:500]}")
        if OLD in text:
            verdict = "REPRODUCED (old router): prefill rejection masked by generic message"
            failed += 1
        elif K3_RAW in text and code == "prefill_request_rejected":
            verdict = "PASS: prefill 4xx body passed through by router"
        elif K3_RAW in text:
            verdict = "PASS (decode answered first): decode 4xx body forwarded"
        else:
            verdict = "UNEXPECTED: no known error text"
            failed += 1
        print(f"  => {verdict}\n")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

