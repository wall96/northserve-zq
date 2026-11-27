#!/usr/bin/env python3
"""Test Kimi-K3 with one or two public video URLs.

The existing ``run_kimi_video_test.py`` embeds local files as Base64 data URLs.
This script deliberately sends ordinary HTTP(S) URLs unchanged, so the
deployment itself must download and decode the videos.

Examples:
  # Use the two verified public defaults.
  python3 run_kimi_video_url_test.py \
      --base-url https://northgate.xiaobei.top/v1 \
      --model moonshotai/Kimi-K3 \
      --api-key "$KIMI_API_KEY"

  # Test one URL of your own.
  python3 run_kimi_video_url_test.py \
      --base-url http://127.0.0.1:30000/v1 \
      --video-url https://example.com/video.mp4

Only the Python standard library and ``requests`` are required.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Optional, Tuple
from urllib.parse import urlparse

import requests


DEFAULT_URLS = [
    "https://interactive-examples.mdn.mozilla.net/media/cc0-videos/flower.mp4",
    "https://test-videos.co.uk/vids/bigbuckbunny/mp4/h264/360/Big_Buck_Bunny_360_10s_1MB.mp4",
]
DEFAULT_MODEL = "moonshotai/Kimi-K3"
DEFAULT_QUESTION_ONE = "请描述这个视频的主要内容，尽量说明画面中的主体和动作。"
DEFAULT_QUESTION_TWO = (
    "请分别描述第一个和第二个视频的主要内容，并明确标注视频序号。"
)


def _validate_video_url(url: str) -> str:
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise argparse.ArgumentTypeError(
            f"视频 URL 必须是可直接下载的 http(s) URL: {url!r}"
        )
    return url


def build_payload(video_urls: list[str], question: str, model: str) -> dict:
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
                        for video_url in video_urls
                    ],
                    {"type": "text", "text": question},
                ],
            },
        ],
        "temperature": 0.2,
    }


def run_request(
    payload: dict, base_url: str, api_key: Optional[str], timeout: float
) -> Tuple[int, Optional[dict], str, float]:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    endpoint = f"{base_url.rstrip('/')}/chat/completions"
    started = time.monotonic()
    try:
        response = requests.post(
            endpoint,
            headers=headers,
            json=payload,
            timeout=timeout,
        )
    except requests.RequestException as exc:
        elapsed = time.monotonic() - started
        return 0, None, f"请求失败: {exc}", elapsed

    elapsed = time.monotonic() - started
    try:
        body = response.json()
    except ValueError:
        body = None
    return response.status_code, body, response.text[:2000], elapsed


def main() -> int:
    parser = argparse.ArgumentParser(
        description="用 1-2 个公网视频 URL 测试 Kimi-K3 的 video_url 输入。"
    )
    parser.add_argument("--base-url", required=True, help="OpenAI 兼容服务地址，例如 https://host/v1")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument(
        "--api-key",
        default=os.environ.get("KIMI_API_KEY"),
        help="API key；未提供时读取 KIMI_API_KEY",
    )
    parser.add_argument(
        "--video-url",
        dest="video_urls",
        action="append",
        type=_validate_video_url,
        help="可直接下载的公网视频 URL；可重复传 1-2 次。不传则使用两个已验证的默认 URL",
    )
    parser.add_argument("--question", help="发给模型的问题")
    parser.add_argument(
        "--timeout",
        type=float,
        default=900,
        help="等待 chat completion 的超时时间（秒），默认 900",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).with_name("url_test_result.json"),
        help="保存 JSON 结果的路径，默认是脚本旁的 url_test_result.json",
    )
    parser.add_argument("--no-output", action="store_true", help="不保存 JSON 结果")
    args = parser.parse_args()

    video_urls = args.video_urls or DEFAULT_URLS
    if not 1 <= len(video_urls) <= 2:
        parser.error("最多只能传 2 个 --video-url（Kimi-K3 当前只保留最新两个视频）")
    if args.timeout <= 0:
        parser.error("--timeout 必须为正数")

    question = args.question or (
        DEFAULT_QUESTION_ONE if len(video_urls) == 1 else DEFAULT_QUESTION_TWO
    )
    payload = build_payload(video_urls, question, args.model)

    print(f"发送 {len(video_urls)} 个公网 video_url，model={args.model}")
    for index, video_url in enumerate(video_urls, 1):
        print(f"  video {index}: {video_url}")
    print("服务端将直接下载这些 URL；本脚本不会先下载或转成 Base64。")
    print("等待响应 ...", end="", flush=True)

    status, body, raw_body, elapsed = run_request(
        payload, args.base_url, args.api_key, args.timeout
    )
    print(f" {elapsed:.1f}s")

    result = {
        "model": args.model,
        "base_url": args.base_url,
        "video_urls": video_urls,
        "question": question,
        "status_code": status,
        "latency_s": round(elapsed, 1),
    }
    if body is not None:
        result["response"] = body
    else:
        result["error"] = raw_body

    if status == 200 and body is not None:
        try:
            answer = body["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError):
            print("响应是 200，但不是预期的 chat completion JSON：")
            print(json.dumps(body, ensure_ascii=False, indent=2)[:4000])
            success = False
        else:
            print("响应成功，模型回答：\n")
            print(answer)
            success = True
    elif status:
        print(f"服务端返回 HTTP {status}：")
        print(raw_body)
        success = False
    else:
        print(raw_body)
        success = False

    if args.output and not args.no_output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
        print(f"\n结果已保存到: {args.output}")

    return 0 if success else 1


if __name__ == "__main__":
    sys.exit(main())
