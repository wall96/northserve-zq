#!/usr/bin/env python3
"""Kimi-K3 视频抽帧解码是否阻塞事件循环 —— 并发探测脚本。

## 要验证的问题

`multimodal/processors/kimi_k3.py::_process_mm_data_uncached` 里，对一条
请求的每个视频依次调用 `_split_k3_video()` 做抽帧+解码
（`VideoDecoderWrapper.get_frames_as_tensor`/`get_frames_at`），这段 for
循环内部没有任何 `await`。sglang 是单线程 asyncio 事件循环，一个协程只有
在 `await` 点才会让出控制权 —— 这段 for 循环全程不让出，所以：

  谁的协程先抢到这段代码，就会连续、不可打断地解码完自己请求里的
  所有视频，期间同一进程里其他并发请求的 tokenize 协程完全没法推进，
  即使它们自己的视频已经用 io_executor 并发加载好了。

只有等这个循环跑完、进入 `_video_gpu_preprocess_slot` 信号量的
`async with`（这是个真正的 await 点）之后，其他请求才有机会继续跑自己的
解码循环。GPU 预处理阶段本身受 `SGLANG_K3_VIDEO_MAX_CONCURRENT_PREPROCESS`
（默认 2）限流，是真并发；解码阶段没有任何限流或让出点。

## 怎么验证

发两类请求，对比 TTFT（首个 token 到达时间）：

  A. **基线**：单独发一个"重"视频请求（多视频、长视频），记录它自己的
     TTFT，作为它单独跑时解码耗时的参照。
  B. **并发**：几乎同时发出 [重请求, 轻请求]（轻请求只用一个很短的视频），
     用两个线程各自发起流式请求，分别记录各自的 TTFT。

如果解码阶段真的会阻塞事件循环：并发场景下，轻请求的 TTFT 应该显著变差
（远高于它单独跑时的 TTFT，甚至逼近重请求自己的解码耗时量级）——因为轻
请求的协程要等重请求把解码循环跑完才能繼續。如果解码阶段是并发/让出的
（比如以后这个问题被修复，解码被挪到线程池执行），轻请求的 TTFT 应该
几乎不受重请求影响，只会被 GPU 预处理阶段的信号量稍微排队。

这个脚本只测 TTFT、不等生成完成 —— 用流式 SSE，拿到第一个非空 delta 后
立刻断开连接，这样测的时间基本就是"排队 + tokenize/mm处理 + prefill 首
token"，解码阻塞造成的延迟会直接体现在这里，不会被生成阶段的长尾稀释。

## 用法

    export KIMI_API_KEY=sk-...   # 私有化无鉴权可不设
    python3 run_kimi_video_decode_blocking_test.py --base-url http://your-host:port/v1

    # 用更重的组合（多个长视频）加大对比信号：
    python3 run_kimi_video_decode_blocking_test.py --base-url ... \
        --heavy-videos 28_duration_5min.mp4,29_duration_10min.mp4 \
        --light-video 07_black_screen.mp4 \
        --repeat 3

仅依赖 requests: pip install requests
"""
import argparse
import base64
import json
import mimetypes
import os
import threading
import time
from pathlib import Path

import requests

HERE = Path(__file__).parent
SYSTEM_PROMPT = (
    "你是 Kimi。请如实描述视频内容，看不清或不存在的内容要明确说明，不要猜测。"
)


def video_data_url(path: Path) -> str:
    mime = mimetypes.guess_type(str(path))[0] or "video/mp4"
    data = base64.b64encode(path.read_bytes()).decode()
    return f"data:{mime};base64,{data}"


def build_messages(video_paths: list, question: str) -> list:
    content = [
        {"type": "video_url", "video_url": {"url": video_data_url(HERE / v)}}
        for v in video_paths
    ]
    content.append({"type": "text", "text": question})
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": content},
    ]


def streaming_ttft(
    label: str,
    video_paths: list,
    question: str,
    model: str,
    base_url: str,
    headers: dict,
    results: dict,
    start_barrier: threading.Barrier = None,
    tag: str = None,
):
    """发一个流式请求，测到首个非空 delta 的耗时，然后立刻断开。"""
    messages = build_messages(video_paths, question)
    payload = {
        "model": model,
        "messages": messages,
        "temperature": 0.2,
        "stream": True,
        "max_tokens": 512,
        # K3 默认 reasoning_effort=max，thinking 阶段会先吐一大段
        # reasoning_content，且长度不可控 -- 调小到 low 是为了让 TTFT
        # 测的主要是"排队 + 解码 + prefill"而不是"thinking 想多久"，
        # 减少无关噪声。
        "reasoning_effort": "low",
    }
    if tag:
        # 部署方可能忽略未知字段，无妨；如果服务端支持自定义 rid，
        # 方便你去 server log 里 grep 对上号。
        payload["rid"] = tag

    if start_barrier is not None:
        # 让重/轻两个请求尽量同一时刻真正打到网络上，缩小客户端调度误差。
        start_barrier.wait()

    t_sent = time.time()
    entry = {
        "label": label,
        "videos": video_paths,
        "t_sent": t_sent,
        "ttft_s": None,
        "error": None,
        "raw_lines_seen": 0,
        # 调试用：如果这次又拿不到 ttft，把服务端实际返回的前几条 SSE
        # 帧原样存下来，不用靠猜——不管命中没命中都记，成本很低。
        "first_raw_lines": [],
    }
    try:
        with requests.post(
            f"{base_url.rstrip('/')}/chat/completions",
            headers=headers,
            json=payload,
            stream=True,
            timeout=900,
        ) as r:
            if r.status_code != 200:
                entry["error"] = f"HTTP {r.status_code}: {r.text[:300]}"
                results[label] = entry
                return
            for raw_line in r.iter_lines(decode_unicode=True):
                if not raw_line or not raw_line.startswith("data: "):
                    continue
                entry["raw_lines_seen"] += 1
                if len(entry["first_raw_lines"]) < 5:
                    entry["first_raw_lines"].append(raw_line[:500])
                payload_str = raw_line[len("data: "):]
                if payload_str.strip() == "[DONE]":
                    break
                try:
                    chunk = json.loads(payload_str)
                except json.JSONDecodeError:
                    continue
                choices = chunk.get("choices") or []
                if not choices:
                    continue
                delta = choices[0].get("delta") or {}
                # K3 默认开启 thinking：流式的第一批 token 通常先出现在
                # reasoning_content 里，正式回答的 content 要等 thinking
                # 结束才会出现。只看 content 会在思考阶段被完全卡住，
                # 量出来的不是 TTFT 而是「排队+解码+prefill+完整思考」，
                # 且思考长度不受控，两者都要接受为"首个 token"信号。
                text = delta.get("content") or delta.get("reasoning_content")
                if text:
                    entry["ttft_s"] = round(time.time() - t_sent, 3)
                    break
    except Exception as e:
        entry["error"] = str(e)
    finally:
        # 主动关闭连接，不必等生成完成 —— 这次探测只关心 TTFT。
        results[label] = entry


def run_baseline(name, videos, question, model, base_url, headers):
    print(f"\n[基线] {name}: 单独发送，videos={videos}")
    results = {}
    streaming_ttft(name, videos, question, model, base_url, headers, results)
    r = results[name]
    if r["error"]:
        print(f"  ERROR: {r['error'][:200]}")
    else:
        print(f"  TTFT = {r['ttft_s']}s")
        if r["ttft_s"] is None:
            print(f"  未拿到 ttft，收到 {r['raw_lines_seen']} 条 SSE 帧，前几条原样如下：")
            for line in r["first_raw_lines"]:
                print(f"    {line}")
    return r


def run_concurrent_pair(heavy_videos, light_video, question, model, base_url, headers, run_idx):
    print(f"\n[并发轮次 {run_idx}] 同时发出: 重请求({heavy_videos}) + 轻请求([{light_video}])")
    results = {}
    barrier = threading.Barrier(2)
    threads = [
        threading.Thread(
            target=streaming_ttft,
            args=("heavy", heavy_videos, question, model, base_url, headers, results, barrier, f"heavy-{run_idx}"),
        ),
        threading.Thread(
            target=streaming_ttft,
            args=("light", [light_video], question, model, base_url, headers, results, barrier, f"light-{run_idx}"),
        ),
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    for label in ("heavy", "light"):
        r = results[label]
        if r["error"]:
            print(f"  [{label}] ERROR: {r['error'][:200]}")
        else:
            print(f"  [{label}] TTFT = {r['ttft_s']}s")
            if r["ttft_s"] is None:
                print(f"  [{label}] 未拿到 ttft，收到 {r['raw_lines_seen']} 条 SSE 帧，前几条原样如下：")
                for line in r["first_raw_lines"]:
                    print(f"    {line}")
    return results


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-url", required=True, help="私有化部署端点，如 http://host:port/v1")
    ap.add_argument("--model", default="kimi-k3")
    ap.add_argument("--api-key", help="默认读环境变量 KIMI_API_KEY；不设则不带鉴权头")
    ap.add_argument(
        "--heavy-videos",
        default="14_real_street_traffic_30s.mp4,15_real_cooking_long_with_audio_small.mp4",
        help="逗号分隔，重请求里携带的视频文件名（相对本脚本所在目录），"
             "解码耗时越长，对比信号越明显",
    )
    ap.add_argument(
        "--light-video",
        default="07_black_screen.mp4",
        help="轻请求携带的单个短视频文件名",
    )
    ap.add_argument("--repeat", type=int, default=3, help="并发轮次重复次数，取多次观察是否稳定复现")
    ap.add_argument(
        "--question",
        default="用一句话描述这段视频。",
        help="问题文本，故意简短以减少生成阶段本身占用的时间",
    )
    args = ap.parse_args()

    api_key = args.api_key or os.environ.get("KIMI_API_KEY")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    heavy_videos = [v.strip() for v in args.heavy_videos.split(",") if v.strip()]
    for v in heavy_videos + [args.light_video]:
        if not (HERE / v).exists():
            raise SystemExit(f"视频文件不存在: {HERE / v}")

    print("=" * 70)
    print("Kimi-K3 视频解码阻塞探测")
    print(f"endpoint={args.base_url}  model={args.model}")
    print(f"heavy_videos={heavy_videos}")
    print(f"light_video={args.light_video}")
    print("=" * 70)

    # 1. 基线：重请求单独跑，记录它自己的 TTFT（近似其解码+prefill耗时）。
    baseline_heavy = run_baseline("heavy_alone", heavy_videos, args.question, args.model, args.base_url, headers)
    time.sleep(2)

    # 2. 基线：轻请求单独跑，记录它自己的 TTFT（几乎不含解码耗时）。
    baseline_light = run_baseline("light_alone", [args.light_video], args.question, args.model, args.base_url, headers)
    time.sleep(2)

    # 3. 并发场景：重、轻请求几乎同时发出，重复几轮看轻请求的 TTFT 是否被拖慢。
    concurrent_runs = []
    for i in range(1, args.repeat + 1):
        res = run_concurrent_pair(
            heavy_videos, args.light_video, args.question, args.model, args.base_url, headers, i
        )
        concurrent_runs.append(res)
        time.sleep(2)

    # 汇总判断
    print("\n" + "=" * 70)
    print("汇总")
    print("=" * 70)
    light_alone_ttft = baseline_light.get("ttft_s")
    heavy_alone_ttft = baseline_heavy.get("ttft_s")
    print(f"light 单独跑 TTFT: {light_alone_ttft}s")
    print(f"heavy 单独跑 TTFT: {heavy_alone_ttft}s")

    light_concurrent_ttfts = [
        r["light"]["ttft_s"] for r in concurrent_runs if not r["light"]["error"] and r["light"]["ttft_s"] is not None
    ]
    if light_concurrent_ttfts and light_alone_ttft:
        avg_concurrent = sum(light_concurrent_ttfts) / len(light_concurrent_ttfts)
        print(f"light 与 heavy 并发时的 TTFT: {light_concurrent_ttfts} (均值 {round(avg_concurrent, 3)}s)")
        ratio = avg_concurrent / light_alone_ttft if light_alone_ttft > 0 else float("inf")
        print(f"放大倍数（并发TTFT / 单独TTFT）: {round(ratio, 2)}x")
        if ratio > 2:
            print(
                "\n>>> 信号明显：light 请求在 heavy 请求存在时 TTFT 显著变差，"
                "与「解码阶段无 await、独占事件循环」的假设一致。"
            )
            print(
                "    建议去 prefill 侧日志用下面的命令核对：\n"
                "    grep 'Kimi-K3 video request' <prefill日志> | grep -E 'heavy-|light-'\n"
                "    重请求应在轻请求的两条 rid 日志之间连续输出完（时间戳紧邻，"
                "中间不该插入轻请求自己的日志行）。"
            )
        else:
            print(
                "\n>>> 未见明显放大：这次没有复现「解码阻塞事件循环」的信号，"
                "可能是视频不够重（解码耗时太短，不足以撑出可观测的窗口），"
                "试试加大 --heavy-videos 里的视频时长/数量，或增大 --repeat。"
            )
    else:
        print("并发轮次里 light 请求全部出错或未拿到 TTFT，无法计算放大倍数，请检查上面的 ERROR 输出。")

    out = HERE / "results_decode_blocking.json"
    out.write_text(
        json.dumps(
            {
                "baseline_heavy": baseline_heavy,
                "baseline_light": baseline_light,
                "concurrent_runs": concurrent_runs,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    print(f"\n详细结果已写入: {out}")


if __name__ == "__main__":
    main()
