#!/usr/bin/env python3
"""Sustain N concurrent Kimi-K3 video requests to exercise the frame-weighted
GPU-preprocess admission gate under real overlap, not a one-shot pair.

An earlier version of this script fired exactly two requests released by a
shared ``threading.Barrier`` and then waited for both to finish. That only
proves anything if the two requests' GPU-preprocessing windows happen to
overlap at that one synchronized instant -- confirmed NOT reliable against a
real deployment: with small default videos, request A's whole
video-request-to-released-budget window (~1s) finished a full second before
request B's video sampling even started, so the two never actually held
frame budget at the same time despite being "launched together".

This version instead keeps ``--concurrency`` worker threads continuously
in flight for ``--duration`` seconds (or ``--requests`` total requests,
whichever stops first): each worker loops "send one request, wait for it,
send the next" with no synchronized start/stop between workers. With no
barrier forcing a shared instant, but many requests in flight continuously,
the overlap the frame-weighted gate exists to arbitrate becomes the common
case rather than a lucky coincidence -- exactly like real production
traffic. Look at the server's own request-length/GPU-preprocess debug logs
(``SGLANG_K3_VIDEO_DEBUG_LOG=true``) afterwards to see whether requests
actually piled up concurrently and, if the combined in-flight frame count
crossed the budget, whether some of them visibly waited for a slot.

The local video file(s) are encoded as Base64 ``data:video/...`` URLs before
any request is sent, so this makes no outbound network request for the
media itself -- only the encoded chat completion requests hit the server.

Examples:
  # Sustain 4 concurrent requests for 60s (the default: 2 concurrent for 30s)
  python3 run_kimi_video_concurrent_test.py \
      --base-url http://127.0.0.1:30000/v1 \
      --concurrency 4 --duration 60

  # Stop after 50 total requests instead of a time budget
  python3 run_kimi_video_concurrent_test.py \
      --base-url http://127.0.0.1:30000/v1 \
      --concurrency 6 --requests 50

  python3 run_kimi_video_concurrent_test.py \
      --base-url https://northgate.xiaobei.top/v1 \
      --model moonshotai/Kimi-K3 \
      --api-key "$KIMI_API_KEY" \
      --video-file 01_numbered_seconds.mp4 --video-file 02_ball_left_to_right.mp4

Only the Python standard library and ``requests`` are required.
"""

import argparse
import base64
import json
import mimetypes
import os
import statistics
import sys
import threading
import time
from pathlib import Path
from typing import Any, Optional

import requests


HERE = Path(__file__).parent
# The two tiny original default videos (a few seconds each) sample so few
# frames that GPU preprocessing for a request finishes in ~1s -- confirmed
# against a real deployment to be too fast for concurrent requests' windows
# to reliably overlap even when launched at the same instant.
# 14_real_street_traffic_30s.mp4 is a real 30s video that a prior
# deployment's own logs recorded sampling 128 frames from (against the
# checkpoint's sample_fps / SGLANG_K3_VIDEO_MAX_NUM_FRAMES cap) -- using it
# twice puts each request's own sampled-frame count at 128 and, once two or
# more such requests are in flight together, pushes the combined total to
# or past the default SGLANG_K3_VIDEO_MAX_INFLIGHT_FRAMES=256 budget.
DEFAULT_FILES = [
    HERE / "14_real_street_traffic_30s.mp4",
    HERE / "14_real_street_traffic_30s.mp4",
]
DEFAULT_MODEL = "moonshotai/Kimi-K3"
DEFAULT_QUESTION = (
    "请分别描述第一个和第二个视频的主要内容，并明确标注视频序号。"
)


def resolve_video_file(value: str) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = HERE / path
    path = path.resolve()
    if not path.is_file():
        raise argparse.ArgumentTypeError(f"本地视频文件不存在: {path}")
    return path


def video_data_url(path: Path) -> str:
    mime = mimetypes.guess_type(str(path))[0] or "video/mp4"
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{encoded}"


def build_payload(video_data_urls: list[str], question: str, model: str) -> dict[str, Any]:
    return {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": "你是 Kimi。请如实描述视频内容，看不清或不存在的内容要明确说明，不要猜测。",
            },
            {
                "role": "user",
                "content": [
                    *[
                        {
                            "type": "video_url",
                            "video_url": {"url": video_url},
                        }
                        for video_url in video_data_urls
                    ],
                    {"type": "text", "text": question},
                ],
            },
        ],
        "temperature": 0.2,
    }


def send_one_request(
    seq: int,
    worker_id: int,
    payload: dict[str, Any],
    endpoint: str,
    headers: dict[str, str],
    timeout: float,
) -> dict[str, Any]:
    """Issue one HTTP request and record its outcome. Blocking; no retries."""
    started_at = time.monotonic()
    wall_started_at = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    try:
        response = requests.post(endpoint, headers=headers, json=payload, timeout=timeout)
    except requests.RequestException as exc:
        elapsed = time.monotonic() - started_at
        return {
            "seq": seq,
            "worker": worker_id,
            "started_at": wall_started_at,
            "status_code": 0,
            "latency_s": round(elapsed, 2),
            "error": f"请求失败: {exc}",
        }

    elapsed = time.monotonic() - started_at
    try:
        body: Optional[dict[str, Any]] = response.json()
    except ValueError:
        body = None

    result: dict[str, Any] = {
        "seq": seq,
        "worker": worker_id,
        "started_at": wall_started_at,
        "status_code": response.status_code,
        "latency_s": round(elapsed, 2),
    }
    if response.status_code != 200:
        if body is not None:
            result["response"] = body
        else:
            result["response_text"] = response.text[:2000]
    elif body is not None:
        try:
            result["answer_preview"] = body["choices"][0]["message"]["content"][:200]
        except (KeyError, IndexError, TypeError):
            result["response"] = body
    return result


def worker_loop(
    worker_id: int,
    payload_template: dict[str, Any],
    question: str,
    model: str,
    endpoint: str,
    headers: dict[str, str],
    timeout: float,
    deadline: Optional[float],
    seq_counter: "list[int]",
    seq_lock: threading.Lock,
    max_requests: Optional[int],
    stop_event: threading.Event,
    results: list,
    results_lock: threading.Lock,
):
    """Repeatedly send one request, wait for it, send the next -- no shared
    start gate between workers. With ``--concurrency`` workers all doing
    this independently and continuously, the server sees a sustained level
    of concurrent in-flight video requests instead of one synchronized burst.
    """
    while not stop_event.is_set():
        if deadline is not None and time.monotonic() >= deadline:
            break
        with seq_lock:
            if max_requests is not None and seq_counter[0] >= max_requests:
                break
            seq_counter[0] += 1
            seq = seq_counter[0]

        payload = build_payload(
            payload_template["video_data_urls"],
            f"[worker={worker_id} seq={seq}] {question}",
            model,
        )
        result = send_one_request(seq, worker_id, payload, endpoint, headers, timeout)
        with results_lock:
            results.append(result)
        status = result.get("status_code", 0)
        marker = "OK " if status == 200 else "ERR"
        print(
            f"  [{marker}] worker={worker_id} seq={seq} "
            f"status={status} latency={result.get('latency_s', '?')}s"
        )


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "持续维持 N 个并发的 Kimi-K3 视频请求（而非一次性发两个），"
            "用于验证按帧数排队的 GPU 预处理准入逻辑在真实重叠场景下的行为。"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--base-url",
        required=True,
        help="OpenAI 兼容服务地址，例如 https://host/v1",
    )
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument(
        "--api-key",
        default=os.environ.get("KIMI_API_KEY"),
        help="API key；未提供时读取 KIMI_API_KEY",
    )
    parser.add_argument(
        "--video-file",
        dest="video_files",
        action="append",
        type=resolve_video_file,
        help="本地视频文件；必须重复传 2 次（每个请求都携带这 2 个视频）。"
             "不传则使用脚本目录中默认的两份 14_real_street_traffic_30s.mp4",
    )
    parser.add_argument("--question", default=DEFAULT_QUESTION)
    parser.add_argument(
        "--concurrency",
        type=int,
        default=2,
        help="持续维持的并发请求数（默认 2）；不是一次性发送数量，"
             "是任意时刻大致同时在跑的请求数",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=30.0,
        help="持续发送的总时长（秒），默认 30；与 --requests 二选一，"
             "同时指定时先到者停止",
    )
    parser.add_argument(
        "--requests",
        type=int,
        default=None,
        help="发送的请求总数上限；不设则只受 --duration 限制",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=900,
        help="每个请求等待响应的最长时间（秒），默认 900",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).with_name("concurrent_video_test_result.json"),
        help="保存 JSON 结果的路径",
    )
    parser.add_argument("--no-output", action="store_true", help="不保存 JSON 结果")
    args = parser.parse_args()

    video_files = args.video_files or DEFAULT_FILES
    if len(video_files) != 2:
        parser.error("必须提供恰好 2 个 --video-file；每个并发请求都包含这两个视频")
    if args.concurrency <= 0:
        parser.error("--concurrency 必须为正整数")
    if args.duration <= 0:
        parser.error("--duration 必须为正数")
    if args.requests is not None and args.requests <= 0:
        parser.error("--requests 必须为正整数")
    if args.timeout <= 0:
        parser.error("--timeout 必须为正数")

    headers = {"Content-Type": "application/json"}
    if args.api_key:
        headers["Authorization"] = f"Bearer {args.api_key}"

    print("正在将本地视频编码为 Base64 data URL ...")
    video_data_urls = [video_data_url(path) for path in video_files]
    endpoint = f"{args.base_url.rstrip('/')}/chat/completions"
    payload_template = {"video_data_urls": video_data_urls}

    print(f"持续并发数: {args.concurrency}  时长上限: {args.duration}s"
          + (f"  请求数上限: {args.requests}" if args.requests else ""))
    print("每个请求携带以下 2 个本地视频：")
    for index, path in enumerate(video_files, 1):
        print(f"  video {index}: {path} ({path.stat().st_size} bytes)")
    print(f"endpoint: {endpoint}")
    print(f"{args.concurrency} 个 worker 线程将各自持续发请求"
          "（发完一个立即发下一个，互相不同步），而不是一次性发送后等待。\n")

    results: list = []
    results_lock = threading.Lock()
    seq_counter = [0]
    seq_lock = threading.Lock()
    stop_event = threading.Event()

    overall_started = time.monotonic()
    deadline = overall_started + args.duration

    threads = [
        threading.Thread(
            target=worker_loop,
            args=(
                worker_id,
                payload_template,
                args.question,
                args.model,
                endpoint,
                headers,
                args.timeout,
                deadline,
                seq_counter,
                seq_lock,
                args.requests,
                stop_event,
                results,
                results_lock,
            ),
            name=f"kimi-video-worker-{worker_id}",
        )
        for worker_id in range(1, args.concurrency + 1)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    overall_elapsed = time.monotonic() - overall_started

    results.sort(key=lambda r: r["seq"])
    total = len(results)
    errors = [r for r in results if r.get("status_code") != 200]
    latencies = [r["latency_s"] for r in results if r.get("status_code") == 200]

    print(f"\n持续 {overall_elapsed:.1f}s，共发送 {total} 个请求，"
          f"成功 {total - len(errors)}，失败 {len(errors)}")
    if latencies:
        print(
            f"成功请求延迟: min={min(latencies):.1f}s "
            f"p50={statistics.median(latencies):.1f}s "
            f"max={max(latencies):.1f}s"
        )
    if errors:
        print("失败请求详情:")
        for r in errors[:10]:
            detail = r.get("error") or json.dumps(
                r.get("response") or r.get("response_text", ""), ensure_ascii=False
            )
            print(f"  seq={r['seq']} worker={r['worker']} status={r.get('status_code')} {detail[:300]}")
        if len(errors) > 10:
            print(f"  ... 还有 {len(errors) - 10} 个失败请求，见 JSON 结果文件")

    print(
        "\n去 prefill/decode 侧日志核对是否真的出现了并发重叠："
        "grep 'Kimi-K3 video GPU-preprocess' <日志文件> —— "
        "如果多条请求的 waiting/acquired 时间戳交叠、或看到 waiting 之后"
        "隔了一段时间才 acquired（真正排队等待），说明这次确实触发了"
        "并发场景；如果每条请求都是 waiting 后立刻 acquired 且彼此时间戳"
        "不重叠，说明并发数/视频大小还需要再加大。"
    )

    output = {
        "base_url": args.base_url,
        "endpoint": endpoint,
        "model": args.model,
        "video_files": [str(path) for path in video_files],
        "video_sizes_bytes": [path.stat().st_size for path in video_files],
        "concurrency": args.concurrency,
        "duration_limit_s": args.duration,
        "requests_limit": args.requests,
        "overall_elapsed_s": round(overall_elapsed, 1),
        "total_requests": total,
        "error_count": len(errors),
        "results": results,
    }
    if not args.no_output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n")
        print(f"结果已保存到: {args.output}")

    return 0 if not errors else 1


if __name__ == "__main__":
    sys.exit(main())

