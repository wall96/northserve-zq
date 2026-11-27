#!/usr/bin/env python3
"""回放一条保存下来的 chat/completions 请求（用于复现 video_url 400 报错）。

默认读取同目录下的 video_error 文件（一份完整的请求体 JSON），
POST 到指定 router 的 /v1/chat/completions。

用法:
  python3 replay_video_request.py
  python3 replay_video_request.py --base-url http://10.51.6.17:38848
  python3 replay_video_request.py --input /path/to/other_request.json --no-stream
  python3 replay_video_request.py --dump-video /tmp/extracted.mp4   # 顺便把请求里的视频落盘，方便本地播放器/ffprobe 检查完整性
  python3 replay_video_request.py --video-file ./02_ball_left_to_right.mp4 --question "方块朝哪个方向移动？" --no-stream
      # 直接拿本地任意 mp4 现场组请求（不读 --input 文件），方便批量试不同视频对比是否都报错

仅依赖 requests: pip install requests
"""
import argparse
import base64
import json
import sys
import time
from pathlib import Path
from typing import Optional

import requests

HERE = Path(__file__).parent
DEFAULT_INPUT = HERE / "video_error"
DEFAULT_BASE_URL = "http://10.51.6.17:38848"


def extract_video_b64(payload: dict) -> Optional[str]:
    """从请求体里找到第一个 video_url 的 data URI，返回 base64 部分（不含 data: 前缀）。"""
    for msg in payload.get("messages", []):
        content = msg.get("content")
        if not isinstance(content, list):
            continue
        for part in content:
            if part.get("type") == "video_url":
                url = part.get("video_url", {}).get("url", "")
                if url.startswith("data:") and "," in url:
                    return url.split(",", 1)[1]
    return None


def build_payload_from_video_file(video_path: Path, question: str, model: str) -> dict:
    """从本地视频文件现场组一条 chat/completions 请求体，结构对齐 video_error。"""
    import mimetypes

    mime = mimetypes.guess_type(str(video_path))[0] or "video/mp4"
    data = base64.b64encode(video_path.read_bytes()).decode()
    return {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "video_url",
                        "video_url": {"url": f"data:{mime};base64,{data}"},
                    },
                    {
                        "type": "text",
                        "text": (
                            f"Question: {question}\n"
                            "Watch the video and answer the question concisely in "
                            "a few words. Do NOT explain or add reasoning; output "
                            "the short answer only."
                        ),
                    },
                ],
            }
        ],
        "stream": True,
        "stream_options": {"include_usage": True},
        "max_completion_tokens": 2048,
        "top_p": 0.95,
        "n": 1,
        "frequency_penalty": 0,
        "presence_penalty": 0,
        "chat_template_kwargs": {"enable_thinking": False, "thinking": True},
    }


def dump_video(payload: dict, out_path: Path) -> None:
    b64 = extract_video_b64(payload)
    if b64 is None:
        print(f"[dump-video] 请求体里没找到 data:video 的 video_url，跳过")
        return
    try:
        raw = base64.b64decode(b64, validate=True)
    except Exception as e:
        print(f"[dump-video] base64 解码失败: {e}")
        return
    out_path.write_bytes(raw)
    print(f"[dump-video] 已写入 {out_path} ({len(raw)} bytes)。"
          f" 可用 `ffprobe {out_path}` 或本地播放器检查是否是完整可播放的视频。")


def send_stream(url: str, payload: dict, headers: dict, timeout: float) -> None:
    t0 = time.time()
    with requests.post(url, headers=headers, json=payload, stream=True, timeout=timeout) as r:
        elapsed = round(time.time() - t0, 2)
        print(f"HTTP {r.status_code}  (elapsed {elapsed}s)")
        if r.status_code != 200:
            print("---- error body ----")
            print(r.text)
            return

        content_parts = []
        for line in r.iter_lines(decode_unicode=True):
            if not line:
                continue
            if line.startswith("data:"):
                data = line[len("data:"):].strip()
                if data == "[DONE]":
                    break
                try:
                    chunk = json.loads(data)
                except json.JSONDecodeError:
                    print(f"[warn] 无法解析的 SSE chunk: {data[:200]}")
                    continue
                for choice in chunk.get("choices", []):
                    delta = choice.get("delta", {})
                    piece = delta.get("content")
                    if piece:
                        content_parts.append(piece)
                        print(piece, end="", flush=True)
                if chunk.get("usage"):
                    print(f"\n[usage] {chunk['usage']}")
        print()
        print(f"---- 完整回答 ----\n{''.join(content_parts)}")


def send_non_stream(url: str, payload: dict, headers: dict, timeout: float) -> None:
    payload = {**payload, "stream": False}
    t0 = time.time()
    r = requests.post(url, headers=headers, json=payload, timeout=timeout)
    elapsed = round(time.time() - t0, 2)
    print(f"HTTP {r.status_code}  (elapsed {elapsed}s)")
    print("---- response body ----")
    try:
        print(json.dumps(r.json(), ensure_ascii=False, indent=2))
    except json.JSONDecodeError:
        print(r.text)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", default=str(DEFAULT_INPUT),
                     help=f"请求体 JSON 文件路径 (默认: {DEFAULT_INPUT})")
    ap.add_argument("--base-url", default=DEFAULT_BASE_URL,
                     help=f"router 地址 (默认: {DEFAULT_BASE_URL})")
    ap.add_argument("--path", default="/v1/chat/completions",
                     help="接口路径 (默认: /v1/chat/completions)")
    ap.add_argument("--api-key", default=None, help="鉴权 token，不设则不带 Authorization 头")
    ap.add_argument("--timeout", type=float, default=300.0, help="请求超时秒数")
    ap.add_argument("--no-stream", action="store_true",
                     help="强制走非流式（覆盖请求体里的 stream 字段），方便直接看完整 JSON 报错")
    ap.add_argument("--dump-video", default=None,
                     help="把请求体里的 video_url base64 解码后落盘到这个路径，用于本地校验视频是否完整可播放")
    ap.add_argument("--video-file", default=None,
                     help="本地视频文件路径。设置后忽略 --input，现场组一条请求体发送")
    ap.add_argument("--question", default="视频里发生了什么？",
                     help="配合 --video-file 使用的问题文本")
    ap.add_argument("--model", default="moonshotai/Kimi-K3",
                     help="配合 --video-file 使用的 model 字段")
    args = ap.parse_args()

    if args.video_file:
        video_path = Path(args.video_file)
        if not video_path.exists():
            print(f"找不到视频文件: {video_path}", file=sys.stderr)
            sys.exit(1)
        payload = build_payload_from_video_file(video_path, args.question, args.model)
    else:
        input_path = Path(args.input)
        if not input_path.exists():
            print(f"找不到输入文件: {input_path}", file=sys.stderr)
            sys.exit(1)
        payload = json.loads(input_path.read_text())

    if args.dump_video:
        dump_video(payload, Path(args.dump_video))

    url = args.base_url.rstrip("/") + args.path
    headers = {"Content-Type": "application/json"}
    if args.api_key:
        headers["Authorization"] = f"Bearer {args.api_key}"

    print(f"POST {url}")
    print(f"model={payload.get('model')}  stream={payload.get('stream')}  "
          f"messages={len(payload.get('messages', []))}")

    is_stream = payload.get("stream", False) and not args.no_stream
    try:
        if is_stream:
            send_stream(url, payload, headers, args.timeout)
        else:
            send_non_stream(url, payload, headers, args.timeout)
    except requests.exceptions.RequestException as e:
        print(f"请求失败: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
