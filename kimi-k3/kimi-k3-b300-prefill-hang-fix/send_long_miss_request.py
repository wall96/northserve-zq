"""Send N deliberately cache-miss, long-context requests to an OpenAI-compatible
endpoint, to reproduce the PP disagg-prefill chunked-prefill hang.

Every request starts with a fresh random prefix (uuid + timestamp), so the
radix/prefix cache can never match a previous request's tokens -> guaranteed
full-length prefill, no #cached-token shortcut. Body is random word salad
padded/trimmed to the target token length (exact if --tokenizer-path is given
and transformers is installed, approximate otherwise).

Usage:
    # hit the prefill instance directly (recommended for reproduction,
    # bypasses the router so you know exactly which P you're stressing)
    python send_long_miss_request.py --url http://10.51.1.2:30000/v1 \\
        --model k3-online --length 40000

    # through the router, 3 requests back to back
    python send_long_miss_request.py --url http://router:38999/v1 \\
        --model k3-online --length 40000 --count 3

    # exact token count using the model's own tokenizer
    python send_long_miss_request.py --url http://10.51.1.2:30000/v1 \\
        --model k3-online --length 40000 --tokenizer-path /data/Kimi-K3
"""
import argparse
import json
import random
import string
import threading
import time
import uuid

import requests

ap = argparse.ArgumentParser()
ap.add_argument("--url", required=True, help="OpenAI-compatible base URL, e.g. http://10.51.1.2:30000/v1")
ap.add_argument("--model", required=True)
ap.add_argument("--api-key", default="dummy")
ap.add_argument("--length", type=int, default=40000, help="target prompt length in tokens")
ap.add_argument("--count", type=int, default=1, help="number of requests to send")
ap.add_argument("--concurrency", type=int, default=1, help="1 = sequential; >1 fires requests in parallel")
ap.add_argument("--max-tokens", type=int, default=8, help="output tokens requested (kept small on purpose)")
ap.add_argument("--timeout", type=float, default=7200, help="per-request client timeout in seconds")
ap.add_argument("--tokenizer-path", default=None, help="local model path, for exact token counts via transformers")
ap.add_argument("--seed", type=int, default=None, help="omit for a different random prompt every run")
ap.add_argument("--endpoint", choices=["chat", "completions"], default="chat")
ap.add_argument("--stream", action="store_true", help="stream the response and report time-to-first-token")
ap.add_argument("--out", default=None, help="optional jsonl file to append timing results to")
args = ap.parse_args()

rng = random.Random(args.seed)

tokenizer = None
if args.tokenizer_path:
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_path, trust_remote_code=True)


def random_word(n=None):
    n = n or rng.randint(3, 8)
    return "".join(rng.choices(string.ascii_lowercase, k=n))


def build_prompt(target_tokens: int) -> str:
    unique_prefix = f"[reqid:{uuid.uuid4()}] [ts:{time.time_ns()}] "
    tail = "\n\nBased only on the random tokens above, reply with exactly one word: OK."

    if tokenizer is not None:
        ids = tokenizer(unique_prefix, add_special_tokens=False)["input_ids"]
        while len(ids) < target_tokens:
            chunk = " ".join(random_word() for _ in range(512))
            ids += tokenizer(" " + chunk, add_special_tokens=False)["input_ids"]
        ids = ids[:target_tokens]
        body = tokenizer.decode(ids)
        return body + tail

    # heuristic fallback: ~1.3 tokens/word for random lowercase english-like tokens
    n_words = max(1, int(target_tokens / 1.3))
    body = " ".join(random_word() for _ in range(n_words))
    return unique_prefix + body + tail


def send_one(idx: int):
    prompt = build_prompt(args.length)
    headers = {"Authorization": f"Bearer {args.api_key}"}

    if args.endpoint == "chat":
        body = {
            "model": args.model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": args.max_tokens,
            "temperature": 0.0,
            "stream": args.stream,
        }
        url = f"{args.url}/chat/completions"
    else:
        body = {
            "model": args.model,
            "prompt": prompt,
            "max_tokens": args.max_tokens,
            "temperature": 0.0,
            "stream": args.stream,
        }
        url = f"{args.url}/completions"

    t0 = time.time()
    stop_ticker = threading.Event()

    def ticker():
        while not stop_ticker.wait(10):
            print(f"[{idx}] still waiting... {time.time() - t0:.0f}s elapsed")

    tick_thread = threading.Thread(target=ticker, daemon=True)
    tick_thread.start()

    record = {"idx": idx, "target_tokens": args.length, "t0": t0}
    try:
        if args.stream:
            first_byte_t = None
            with requests.post(url, json=body, headers=headers, timeout=args.timeout, stream=True) as r:
                r.raise_for_status()
                for line in r.iter_lines():
                    if not line:
                        continue
                    if first_byte_t is None:
                        first_byte_t = time.time()
                        print(f"[{idx}] first token/byte after {first_byte_t - t0:.1f}s")
            t1 = time.time()
            record.update(ttft=first_byte_t - t0 if first_byte_t else None, elapsed=t1 - t0, ok=True)
        else:
            r = requests.post(url, json=body, headers=headers, timeout=args.timeout)
            r.raise_for_status()
            t1 = time.time()
            d = r.json()
            record.update(elapsed=t1 - t0, ok=True, response_id=d.get("id"))
        print(f"[{idx}] done in {record['elapsed']:.1f}s")
    except Exception as e:
        t1 = time.time()
        record.update(elapsed=t1 - t0, ok=False, error=str(e))
        print(f"[{idx}] FAILED after {record['elapsed']:.1f}s: {e}")
    finally:
        stop_ticker.set()

    if args.out:
        with open(args.out, "a") as f:
            f.write(json.dumps(record) + "\n")
    return record


print(f"sending {args.count} request(s), target length={args.length} tokens, "
      f"concurrency={args.concurrency}, endpoint={args.url}")

if args.concurrency <= 1:
    for i in range(args.count):
        send_one(i)
else:
    threads = [threading.Thread(target=send_one, args=(i,)) for i in range(args.count)]
    for t in threads:
        t.start()
        time.sleep(0.05)
    for t in threads:
        t.join()
