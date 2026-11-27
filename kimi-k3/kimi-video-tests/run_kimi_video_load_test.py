#!/usr/bin/env python3
"""Open-loop load test for Kimi-K3 video chat completions.

Compared with ``run_kimi_video_test.py``, this script is intended for load
tests rather than hand-judging answers.  It supports:

* an arbitrary service URL (``/v1`` or ``/v1/chat/completions`` are both OK);
* an arrival rate in requests/second;
* an optional maximum number of HTTP requests in flight;
* an exact total request count;
* a local/remote video pool, with round-robin or random selection per request;
* an approximate input-token target.

The video part itself is not a token string.  Its visual-token count is
calculated by the server from the video's sampled frames, resolution, and the
model's media processor.  The OpenAI-compatible request format has no portable
client-side field for overriding that count.  ``--video-token-count`` therefore
pads the question until its rough text-token estimate reaches the target and
records the target in the output.  This makes the total request's text-side input budget
repeatable, but it does not override the server's actual visual-token count.
Use the server's Kimi-K3 video request logs when the visual-token count itself
matters.

Examples:

  # Rotate through three videos: 20 requests at 2 requests/s, at most 4 in flight.
  python3 run_kimi_video_load_test.py \
      --url http://127.0.0.1:30000/v1 \
      --video-file 12_real_cat_laser.mp4 \
      --video-file 13_real_basketball_dunks.mp4 \
      --video-file 14_real_street_traffic_30s.mp4 \
      --arrival-rate 2 --max-inflight 4 --requests 20

  # A fixed-rate run with a text-side input budget of about 8K tokens.
  python3 run_kimi_video_load_test.py \
      --url https://example.com/v1/chat/completions \
      --video-dir ./my-videos --video-selection random \
      --arrival-rate 1 --arrival-distribution fixed \
      --video-token-count 8192 --requests 10

  # Generate one unique synthetic video for every request (no repeats).
  python3 run_kimi_video_load_test.py \
      --url http://127.0.0.1:30000/v1 \
      --unique-videos --requests 100 --arrival-rate 5 --max-inflight 16

Normal requests only require the Python standard library and ``requests``.
Automatic video generation additionally requires an ``ffmpeg`` executable;
``imageio-ffmpeg`` is used as a fallback when it is installed.
"""

from __future__ import annotations

import argparse
import base64
import json
import mimetypes
import os
import random
import re
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Optional
from urllib.parse import urlparse

import requests


HERE = Path(__file__).resolve().parent
TEST_CASES_FILE = HERE / "test_cases.json"
VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"}
DEFAULT_MODEL = "kimi-k3"
DEFAULT_QUESTION = "请描述这个视频的主要内容，并说明其中是否有明显的动作或事件。"
SYSTEM_PROMPT = "你是 Kimi。请如实描述视频内容，看不清或不存在的内容要明确说明，不要猜测。"


def resolve_video_file(value: str) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = HERE / path
    path = path.resolve()
    if not path.is_file():
        raise argparse.ArgumentTypeError(f"本地视频文件不存在: {path}")
    return path


def resolve_video_dir(value: str) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = Path.cwd() / path
    path = path.resolve()
    if not path.is_dir():
        raise argparse.ArgumentTypeError(f"视频目录不存在: {path}")
    return path


def videos_from_directory(path: Path) -> list[Path]:
    videos = sorted(
        item.resolve()
        for item in path.rglob("*")
        if item.is_file() and item.suffix.lower() in VIDEO_EXTENSIONS
    )
    if not videos:
        raise ValueError(f"视频目录中没有找到支持的文件: {path}")
    return videos


def default_video_files() -> list[Path]:
    """Use the unique local videos referenced by the original test cases."""
    names: list[str] = []
    try:
        cases = json.loads(TEST_CASES_FILE.read_text())
        for case in cases:
            if "video" in case:
                names.append(case["video"])
            names.extend(case.get("videos", []))
            names.extend(
                turn["video"] for turn in case.get("turns", []) if "video" in turn
            )
    except (OSError, ValueError, TypeError, KeyError):
        return videos_from_directory(HERE)

    unique: list[Path] = []
    seen: set[Path] = set()
    for name in names:
        path = (HERE / name).resolve()
        if path.is_file() and path not in seen:
            unique.append(path)
            seen.add(path)
    return unique or videos_from_directory(HERE)


def ffmpeg_executable() -> str:
    executable = shutil.which("ffmpeg")
    if executable:
        return executable
    try:
        import imageio_ffmpeg  # Optional dependency, used only for generation.

        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError as exc:
        raise RuntimeError(
            "自动生成视频需要 ffmpeg；请安装 ffmpeg，或执行 "
            "pip install imageio-ffmpeg"
        ) from exc


def generate_unique_videos(
    count: int,
    directory: Path,
    duration: float,
    width: int,
    height: int,
    fps: int,
) -> list[Path]:
    """Generate ``count`` visually distinct short MP4 files and cache them."""
    if count <= 0:
        raise ValueError("生成视频数量必须为正整数")
    if duration <= 0 or width <= 0 or height <= 0 or fps <= 0:
        raise ValueError("生成视频的时长、尺寸和帧率必须为正数")
    directory.mkdir(parents=True, exist_ok=True)
    ffmpeg = ffmpeg_executable()
    output_paths: list[Path] = []
    for video_index in range(count):
        duration_ms = round(duration * 1000)
        path = directory / (
            f"generated_video_{video_index + 1:06d}_"
            f"{width}x{height}_{fps}fps_{duration_ms}ms.mp4"
        )
        if not path.is_file():
            identity = video_index + 1
            background = (
                (identity * 53) % 192,
                (identity * 97) % 192,
                (identity * 151) % 192,
            )
            foreground = tuple(255 - value for value in background)
            background_hex = "".join(f"{value:02x}" for value in background)
            foreground_hex = "".join(f"{value:02x}" for value in foreground)
            start_x = (identity * 17) % max(1, width // 3)
            box_y = 24 + (identity * 13) % max(1, height - 64)
            speed = 20 + identity % 41
            filters = [
                (
                    f"drawbox=x='{start_x}+t*{speed}':y={box_y}:"
                    f"w=36:h=36:color=0x{foreground_hex}:t=fill"
                )
            ]
            # A visible binary ID makes the generated clips semantically
            # distinct, rather than merely producing different file bytes.
            for bit in range(min(24, max(1, width // 10))):
                color = "white" if identity & (1 << bit) else "black"
                filters.append(
                    f"drawbox=x={4 + bit * 10}:y=4:w=8:h=12:color={color}:t=fill"
                )
            command = [
                ffmpeg,
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "lavfi",
                "-i",
                (
                    f"color=c=0x{background_hex}:s={width}x{height}:"
                    f"r={fps}:d={duration}"
                ),
                "-vf",
                ",".join(filters),
                "-an",
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-pix_fmt",
                "yuv420p",
                str(path),
            ]
            try:
                process = subprocess.run(
                    command,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                    check=False,
                )
            except OSError as exc:
                raise RuntimeError(f"生成视频失败: {path}: {exc}") from exc
            if process.returncode != 0:
                stderr = process.stderr.decode("utf-8", "replace")
                raise RuntimeError(f"生成视频失败: {path}: {stderr[:500]}")
        output_paths.append(path.resolve())
    return output_paths


def validate_video_url(value: str) -> str:
    parsed = urlparse(value)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise argparse.ArgumentTypeError(
            f"视频 URL 必须是可直接下载的 http(s) URL: {value!r}"
        )
    return value


def make_endpoint(url: str) -> str:
    """Accept a base URL or a complete chat-completions URL."""
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError(f"服务 URL 必须是 http(s) URL: {url!r}")
    clean = url.rstrip("/")
    if parsed.path.rstrip("/").endswith("/chat/completions"):
        return clean
    return f"{clean}/chat/completions"


def video_data_url(path: Path) -> str:
    mime = mimetypes.guess_type(str(path))[0] or "video/mp4"
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{encoded}"


def rough_token_count(text: str) -> int:
    """Cheap tokenizer-independent estimate used only for padding.

    ASCII words, CJK characters, and punctuation are counted as one unit.
    Different model tokenizers will produce a different exact number; the
    estimate is deliberately documented as approximate.
    """
    units = re.findall(r"[A-Za-z0-9_]+|[\u3400-\u9fff]|[^\w\s]", text)
    return max(1, len(units)) if text else 0


def add_token_padding(question: str, target: Optional[int]) -> tuple[str, Optional[int]]:
    if target is None:
        return question, None
    current = rough_token_count(question)
    padding_tokens = max(0, target - current)
    if not padding_tokens:
        return question, current
    # ``x`` is generally close to one tokenizer unit.  Keep it in one text
    # content part so the payload remains compatible with OpenAI clients.
    padding = " ".join("x" for _ in range(padding_tokens))
    padded = f"{question}\n\n[load-test padding]\n{padding}"
    return padded, current + padding_tokens


def build_payload(
    video_values: list[str],
    question: str,
    model: str,
    max_output_tokens: Optional[int],
) -> dict[str, Any]:
    content = [
        {"type": "video_url", "video_url": {"url": value}}
        for value in video_values
    ]
    content.append({"type": "text", "text": question})
    payload: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": content},
        ],
        "temperature": 1.0,
    }
    if max_output_tokens is not None:
        payload["max_tokens"] = max_output_tokens
    return payload


def select_pool_indices(
    request_index: int,
    pool_size: int,
    videos_per_request: int,
    selection: str,
    rng: random.Random,
) -> list[int]:
    if selection == "random":
        return rng.sample(range(pool_size), videos_per_request)
    start = request_index * videos_per_request
    return [(start + offset) % pool_size for offset in range(videos_per_request)]


def send_one_request(
    seq: int,
    payload: dict[str, Any],
    endpoint: str,
    headers: dict[str, str],
    timeout: float,
    scheduled_at: float,
    started_at: float,
    estimated_input_tokens: Optional[int],
    media_labels: list[str],
) -> dict[str, Any]:
    request_started = time.monotonic()
    result: dict[str, Any] = {
        "seq": seq,
        "scheduled_at_offset_s": round(scheduled_at, 4),
        "started_at_offset_s": round(started_at, 4),
        "queue_wait_s": round(max(0.0, started_at - scheduled_at), 4),
        "estimated_input_tokens": estimated_input_tokens,
        "media": media_labels,
    }
    try:
        response = requests.post(endpoint, headers=headers, json=payload, timeout=timeout)
    except requests.RequestException as exc:
        result.update(
            {
                "status_code": 0,
                "latency_s": round(time.monotonic() - request_started, 4),
                "error": f"请求失败: {exc}",
            }
        )
        return result
    except Exception as exc:  # Keep one malformed result from stopping the run.
        result.update(
            {
                "status_code": 0,
                "latency_s": round(time.monotonic() - request_started, 4),
                "error": f"客户端异常: {exc}",
            }
        )
        return result

    result["status_code"] = response.status_code
    result["latency_s"] = round(time.monotonic() - request_started, 4)
    try:
        body = response.json()
    except ValueError:
        body = None

    if body is not None:
        if isinstance(body, dict) and body.get("usage") is not None:
            result["usage"] = body["usage"]
        if 200 <= response.status_code < 300:
            try:
                answer = body["choices"][0]["message"]["content"]
                result["answer_preview"] = str(answer)[:200]
            except (KeyError, IndexError, TypeError):
                result["response"] = body
        else:
            result["response"] = body
    elif not 200 <= response.status_code < 300:
        result["response_text"] = response.text[:2000]
    return result


def percentile(values: list[float], percent: float) -> Optional[float]:
    if not values:
        return None
    if len(values) == 1:
        return values[0]
    ordered = sorted(values)
    position = (len(ordered) - 1) * percent / 100
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * fraction


def wait_until(deadline: float) -> None:
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return
        time.sleep(min(remaining, 0.25))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="按到达率发送 Kimi-K3 视频请求，并统计延迟/排队/错误。",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--url",
        "--base-url",
        dest="url",
        required=True,
        help="服务地址，例如 http://host:30000/v1 或完整的 /chat/completions URL",
    )
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument(
        "--api-key",
        default=os.environ.get("KIMI_API_KEY"),
        help="API key；未提供时读取 KIMI_API_KEY",
    )
    media = parser.add_mutually_exclusive_group()
    media.add_argument(
        "--video-file",
        dest="video_files",
        action="append",
        type=resolve_video_file,
        help="加入本地视频池，可重复传任意多个；每个请求会从池中选择视频",
    )
    media.add_argument(
        "--video-url",
        dest="video_urls",
        action="append",
        type=validate_video_url,
        help="加入远程视频池，可重复传任意多个",
    )
    media.add_argument(
        "--video-dir",
        type=resolve_video_dir,
        help="递归扫描目录中的视频作为请求池",
    )
    media.add_argument(
        "--generate-videos",
        type=int,
        metavar="N",
        help="自动生成 N 个不同的短视频作为请求池（需要 ffmpeg）",
    )
    parser.add_argument(
        "--unique-videos",
        action="store_true",
        help="自动生成恰好满足本次请求的不同视频数（requests × videos-per-request）",
    )
    parser.add_argument(
        "--generated-video-dir",
        type=Path,
        default=HERE / "generated_load_videos",
        help="自动生成视频的缓存目录",
    )
    parser.add_argument(
        "--generated-video-duration",
        type=float,
        default=2.0,
        help="自动生成视频的时长（秒），默认 2",
    )
    parser.add_argument(
        "--generated-video-size",
        default="320x180",
        help="自动生成视频的尺寸，默认 320x180",
    )
    parser.add_argument(
        "--generated-video-fps",
        type=int,
        default=8,
        help="自动生成视频的帧率，默认 8",
    )
    parser.add_argument(
        "--videos-per-request",
        type=int,
        default=1,
        help="每个请求携带的视频数，支持 1 或 2，默认 1",
    )
    parser.add_argument(
        "--video-selection",
        choices=("round-robin", "random"),
        default="round-robin",
        help="每个请求选择视频的方式，默认 round-robin（轮询）",
    )
    parser.add_argument(
        "--seed",
        type=int,
        help="随机种子；影响 random 视频选择和 poisson 到达间隔",
    )
    parser.add_argument("--question", default=DEFAULT_QUESTION)
    parser.add_argument(
        "--arrival-rate",
        "--request-rate",
        type=float,
        default=1.0,
        help="请求到达率（请求/秒），默认 1；请求数相同的情况下越大，测试越快",
    )
    parser.add_argument(
        "--arrival-distribution",
        choices=("poisson", "fixed"),
        default="poisson",
        help="到达间隔分布：poisson 为随机到达，fixed 为固定间隔；默认 poisson",
    )
    parser.add_argument(
        "--max-inflight",
        "--concurrency",
        "--inflight",
        "--max-concurrency",
        dest="max_inflight",
        type=int,
        help="可选的最大在飞 HTTP 请求数；不指定则不设置并发上限",
    )
    parser.add_argument(
        "--requests",
        "--total-requests",
        "--num-requests",
        type=int,
        default=10,
        help="总请求数，默认 10",
    )
    parser.add_argument(
        "--video-token-count",
        "--approx-input-tokens",
        dest="approx_input_tokens",
        type=int,
        help=(
            "视频请求的大致输入 token 目标；通过问题文本 padding 近似，"
            "不能直接改变服务端视觉 token 数"
        ),
    )
    parser.add_argument(
        "--max-output-tokens",
        type=int,
        help="可选的生成 token 上限，对应 OpenAI chat completions 的 max_tokens",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=900.0,
        help="单个请求超时时间（秒），默认 900",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=HERE / "video_load_test_result.json",
        help="JSON 结果路径，默认是脚本旁的 video_load_test_result.json",
    )
    parser.add_argument("--no-output", action="store_true", help="不保存 JSON 结果")
    args = parser.parse_args()

    if args.arrival_rate <= 0:
        parser.error("--arrival-rate 必须为正数")
    if args.max_inflight is not None and args.max_inflight <= 0:
        parser.error("--max-inflight 必须为正整数")
    if args.requests <= 0:
        parser.error("--requests 必须为正整数")
    if args.videos_per_request not in {1, 2}:
        parser.error("--videos-per-request 只支持 1 或 2")
    if args.unique_videos and any(
        (
            args.video_files,
            args.video_urls,
            args.video_dir,
            args.generate_videos,
        )
    ):
        parser.error("--unique-videos 不能和其他视频来源参数同时使用")
    if args.generate_videos is not None and args.generate_videos <= 0:
        parser.error("--generate-videos 必须为正整数")
    try:
        size_parts = args.generated_video_size.lower().split("x")
        if len(size_parts) != 2:
            raise ValueError
        args.generated_width, args.generated_height = (
            int(size_parts[0]),
            int(size_parts[1]),
        )
    except ValueError:
        parser.error("--generated-video-size 格式必须是 WIDTHxHEIGHT")
    if (
        args.generated_width < 64
        or args.generated_height < 64
        or args.generated_width % 2
        or args.generated_height % 2
    ):
        parser.error("--generated-video-size 的宽高必须是大于等于 64 的偶数")
    if args.generated_video_duration <= 0:
        parser.error("--generated-video-duration 必须为正数")
    if args.generated_video_fps <= 0:
        parser.error("--generated-video-fps 必须为正整数")
    if args.approx_input_tokens is not None and args.approx_input_tokens <= 0:
        parser.error("--video-token-count 必须为正整数")
    if args.max_output_tokens is not None and args.max_output_tokens <= 0:
        parser.error("--max-output-tokens 必须为正整数")
    if args.timeout <= 0:
        parser.error("--timeout 必须为正数")
    return args


def main() -> int:
    args = parse_args()
    try:
        endpoint = make_endpoint(args.url)
    except (ValueError, RuntimeError) as exc:
        print(f"参数错误: {exc}", file=sys.stderr)
        return 2

    rng = random.Random(args.seed)
    video_selection = "round-robin" if args.unique_videos else args.video_selection
    local_video_files: Optional[list[Path]] = None
    try:
        if args.video_urls:
            media_pool = list(args.video_urls)
            media_values = list(args.video_urls)
        else:
            if args.unique_videos or args.generate_videos is not None:
                generated_count = (
                    args.requests * args.videos_per_request
                    if args.unique_videos
                    else args.generate_videos
                )
                generated_dir = args.generated_video_dir.expanduser()
                if not generated_dir.is_absolute():
                    generated_dir = (Path.cwd() / generated_dir).resolve()
                print(
                    f"正在准备 {generated_count} 个不同的合成视频 "
                    f"({args.generated_width}x{args.generated_height}, "
                    f"{args.generated_video_duration:g}s, "
                    f"{args.generated_video_fps}fps) ...",
                    flush=True,
                )
                local_video_files = generate_unique_videos(
                    generated_count,
                    generated_dir,
                    args.generated_video_duration,
                    args.generated_width,
                    args.generated_height,
                    args.generated_video_fps,
                )
            elif args.video_dir:
                local_video_files = videos_from_directory(args.video_dir)
            elif args.video_files:
                local_video_files = list(args.video_files)
            else:
                local_video_files = default_video_files()
            media_pool = [str(path) for path in local_video_files]
            media_values = [""] * len(local_video_files)
    except (ValueError, RuntimeError) as exc:
        print(f"参数错误: {exc}", file=sys.stderr)
        return 2

    if len(media_pool) < args.videos_per_request:
        print(
            f"参数错误: 视频池只有 {len(media_pool)} 个视频，"
            f"无法为每个请求选择 {args.videos_per_request} 个不同视频",
            file=sys.stderr,
        )
        return 2

    request_media_indices = [
        select_pool_indices(
            request_index,
            len(media_pool),
            args.videos_per_request,
            video_selection,
            rng,
        )
        for request_index in range(args.requests)
    ]
    if local_video_files is not None:
        selected_indices = sorted(
            {index for indices in request_media_indices for index in indices}
        )
        print(
            f"正在将本轮会用到的 {len(selected_indices)} 个本地视频编码为 "
            "Base64 data URL ...",
            flush=True,
        )
        for index in selected_indices:
            media_values[index] = video_data_url(local_video_files[index])

    question, estimated_input_tokens = add_token_padding(
        args.question, args.approx_input_tokens
    )
    headers = {"Content-Type": "application/json"}
    if args.api_key:
        headers["Authorization"] = f"Bearer {args.api_key}"

    print(
        f"endpoint={endpoint}\n"
        f"model={args.model}  requests={args.requests}  "
        f"arrival_rate={args.arrival_rate:g}/s ({args.arrival_distribution})  "
        f"max_inflight={args.max_inflight or 'unlimited'}"
    )
    print(
        f"video_pool={len(media_pool)}  selection={video_selection}  "
        f"videos_per_request={args.videos_per_request}"
    )
    for index, label in enumerate(media_pool, 1):
        print(f"  [{index}] {label}")
    if args.approx_input_tokens is not None:
        print(
            f"estimated text input tokens={estimated_input_tokens} "
            f"(target={args.approx_input_tokens}; visual tokens remain server-controlled)"
        )
    print("开始发送 ...", flush=True)

    run_started = time.monotonic()
    futures: list[Future[dict[str, Any]]] = []
    results: list[dict[str, Any]] = []
    print_lock = threading.Lock()
    worker_count = args.max_inflight or args.requests

    # A ThreadPoolExecutor queues arrivals when max_inflight is reached.  The
    # scheduled and actual start offsets in every result make that queueing
    # visible instead of silently changing the configured arrival pattern.
    with ThreadPoolExecutor(
        max_workers=worker_count, thread_name_prefix="video-load"
    ) as executor:
        next_arrival = run_started
        for seq in range(1, args.requests + 1):
            wait_until(next_arrival)
            submitted_at = time.monotonic()
            scheduled_offset = submitted_at - run_started
            selected_indices = request_media_indices[seq - 1]
            request_labels = [media_pool[index] for index in selected_indices]
            request_payload = build_payload(
                [media_values[index] for index in selected_indices],
                question,
                args.model,
                args.max_output_tokens,
            )

            def run_request(
                sequence: int = seq,
                schedule_offset: float = scheduled_offset,
                payload: dict[str, Any] = request_payload,
                labels: list[str] = request_labels,
            ) -> dict[str, Any]:
                started_offset = time.monotonic() - run_started
                return send_one_request(
                    sequence,
                    payload,
                    endpoint,
                    headers,
                    args.timeout,
                    schedule_offset,
                    started_offset,
                    estimated_input_tokens,
                    labels,
                )

            futures.append(executor.submit(run_request))
            if seq == args.requests:
                break
            if args.arrival_distribution == "fixed":
                interval = 1.0 / args.arrival_rate
            else:
                interval = rng.expovariate(args.arrival_rate)
            next_arrival += interval

        for completed, future in enumerate(as_completed(futures), 1):
            try:
                result = future.result()
            except Exception as exc:  # Defensive: task already catches HTTP errors.
                result = {"seq": completed, "status_code": 0, "error": str(exc)}
            results.append(result)
            status = result.get("status_code", 0)
            marker = "OK" if 200 <= status < 300 else "ERR"
            media_names = ",".join(
                label.rsplit("/", 1)[-1] for label in result.get("media", [])
            )
            with print_lock:
                print(
                    f"[{marker}] seq={result.get('seq', '?')} "
                    f"video={media_names or '?'} "
                    f"status={status} wait={result.get('queue_wait_s', '?')}s "
                    f"latency={result.get('latency_s', '?')}s",
                    flush=True,
                )

    elapsed = time.monotonic() - run_started
    results.sort(key=lambda item: item.get("seq", 0))
    successes = [
        item for item in results if 200 <= item.get("status_code", 0) < 300
    ]
    errors = [
        item for item in results if not 200 <= item.get("status_code", 0) < 300
    ]
    latencies = [float(item["latency_s"]) for item in successes if "latency_s" in item]
    waits = [float(item["queue_wait_s"]) for item in results if "queue_wait_s" in item]

    print(
        f"\n完成: {len(results)} 个请求, 成功 {len(successes)}, "
        f"失败 {len(errors)}, wall={elapsed:.2f}s, "
        f"achieved={len(results) / elapsed:.2f}/s"
    )
    if latencies:
        print(
            "成功请求 latency: "
            f"p50={percentile(latencies, 50):.3f}s "
            f"p95={percentile(latencies, 95):.3f}s "
            f"p99={percentile(latencies, 99):.3f}s "
            f"max={max(latencies):.3f}s"
        )
    if waits and max(waits) > 0:
        print(
            "在飞上限导致的排队: "
            f"p50={percentile(waits, 50):.3f}s "
            f"p95={percentile(waits, 95):.3f}s "
            f"max={max(waits):.3f}s"
        )
    if errors:
        print("失败请求（前 10 条）:")
        for item in errors[:10]:
            detail = item.get("error") or json.dumps(
                item.get("response") or item.get("response_text", ""),
                ensure_ascii=False,
            )
            print(f"  seq={item.get('seq', '?')} status={item.get('status_code', 0)} {detail[:300]}")

    output = {
        "url": args.url,
        "endpoint": endpoint,
        "model": args.model,
        "media_pool": media_pool,
        "video_selection": video_selection,
        "videos_per_request": args.videos_per_request,
        "seed": args.seed,
        "arrival_rate_per_s": args.arrival_rate,
        "arrival_distribution": args.arrival_distribution,
        "max_inflight": args.max_inflight,
        "requests_target": args.requests,
        "approx_input_tokens_target": args.approx_input_tokens,
        "estimated_text_input_tokens": estimated_input_tokens,
        "max_output_tokens": args.max_output_tokens,
        "timeout_s": args.timeout,
        "wall_time_s": round(elapsed, 4),
        "total_requests": len(results),
        "success_count": len(successes),
        "error_count": len(errors),
        "latency_s": {
            "p50": percentile(latencies, 50),
            "p95": percentile(latencies, 95),
            "p99": percentile(latencies, 99),
            "max": max(latencies) if latencies else None,
        },
        "queue_wait_s": {
            "p50": percentile(waits, 50),
            "p95": percentile(waits, 95),
            "max": max(waits) if waits else None,
        },
        "results": results,
    }
    if not args.no_output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n")
        print(f"结果已保存到: {args.output}")

    return 0 if not errors else 1


if __name__ == "__main__":
    sys.exit(main())

