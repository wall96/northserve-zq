#!/usr/bin/env python3
"""Kimi K3 低原始帧率视频采样测试脚本（独立于 run_kimi_video_test.py）。

专门测试"原始视频帧率低于 sample_fps 采样目标（默认 8fps）"这一种场景：
用例 F1 是一个真实的 4fps、5秒、20帧的视频（22_low_fps_4fps.mp4，用 ffmpeg
生成，每帧一个饱和色背景 + 对应帧号数字，方便肉眼确认帧率变化）。

按 `_split_k3_video` 里 `sample_fps = min(sample_fps, avg_fps)` 的逻辑，
这种场景下采样帧率会自动降到跟原始帧率一致，理论上应该完整保留全部帧，
不会因为"采样目标帧率高于原始帧率"而报错或丢帧——这个脚本就是用真实请求
去验证这一点。

用例定义在 test_low_fps_cases.json，跟 run_kimi_video_test.py 用的
test_cases.json 是两份独立文件，互不影响。

用法:
  export KIMI_API_KEY=sk-...   # 私有化无鉴权可不设
  python3 run_kimi_low_fps_test.py --base-url http://your-host:port/v1

仅依赖 requests: pip install requests
"""
import argparse
import base64
import json
import mimetypes
import os
import time
from pathlib import Path

import requests

HERE = Path(__file__).parent
SYSTEM_PROMPT = "你是 Kimi。请如实描述视频内容，看不清或不存在的内容要明确说明，不要猜测。"


def video_data_url(path: Path) -> str:
    mime = mimetypes.guess_type(str(path))[0] or "video/mp4"
    data = base64.b64encode(path.read_bytes()).decode()
    return f"data:{mime};base64,{data}"


def user_content(videos: list, question: str) -> list:
    parts = [{"type": "video_url", "video_url": {"url": video_data_url(HERE / v)}}
             for v in videos]
    parts.append({"type": "text", "text": question})
    return parts


def chat(messages: list, model: str, base_url: str, headers: dict) -> dict:
    payload = {"model": model, "messages": messages, "temperature": 0.2}
    t0 = time.time()
    r = requests.post(f"{base_url.rstrip('/')}/chat/completions",
                      headers=headers, json=payload, timeout=900)
    elapsed = round(time.time() - t0, 1)
    if r.status_code != 200:
        return {"error": f"HTTP {r.status_code}: {r.text[:500]}", "latency_s": elapsed}
    body = r.json()
    return {"answer": body["choices"][0]["message"]["content"],
            "latency_s": elapsed, "usage": body.get("usage", {})}


def run_case(case: dict, model: str, base_url: str, headers: dict) -> dict:
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    videos = case["videos"] if "videos" in case else [case["video"]]
    messages.append({"role": "user", "content": user_content(videos, case["question"])})
    return chat(messages, model, base_url, headers)


def case_label(case: dict) -> str:
    return f"id={case.get('id','?')} {case.get('video','?')}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", required=True, help="私有化部署端点，如 http://host:port/v1")
    ap.add_argument("--model", default="kimi-k3")
    ap.add_argument("--api-key", help="默认读环境变量 KIMI_API_KEY；不设则不带鉴权头")
    args = ap.parse_args()

    api_key = args.api_key or os.environ.get("KIMI_API_KEY")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    cases = json.loads((HERE / "test_low_fps_cases.json").read_text())
    print(f"共 {len(cases)} 条低帧率采样用例, model={args.model}, endpoint={args.base_url}\n")

    results = []
    for i, case in enumerate(cases, 1):
        print(f"[{i}/{len(cases)}] {case_label(case)} ({case['category']}) ... ",
              end="", flush=True)
        try:
            res = run_case(case, args.model, args.base_url, headers)
        except Exception as e:
            res = {"error": str(e)}
        results.append({**case, **res})
        if "error" in res:
            print(f"ERROR: {res['error'][:120]}")
        else:
            print(f"ok ({res['latency_s']}s)")
        time.sleep(1)

    out = HERE / "results_low_fps.json"
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2))

    # Markdown 报告
    lines = ["# Kimi 低原始帧率采样测试报告",
             f"- model: `{args.model}`  endpoint: `{args.base_url}`",
             f"- 时间: {time.strftime('%Y-%m-%d %H:%M')}",
             "- 验证点：原始帧率 4fps < sample_fps 默认值 8fps，采样应自动降级到 4fps，"
             "全部 20 帧（数字 0~19）应被完整保留，不丢帧、不报错。", ""]
    for r in results:
        lines += [f"## {case_label(r)}  ({r['category']})"]
        lines += [f"**问题**: {r.get('question', '')}", "", f"**真值**: {r.get('ground_truth', '')}", ""]
        if "error" in r:
            lines += [f"**结果**: ERROR — `{r['error']}`", ""]
        else:
            lines += [f"**Kimi 回答** ({r.get('latency_s', '?')}s):", "",
                      "> " + r.get("answer", "").replace("\n", "\n> "), ""]
        lines += ["- [ ] 判定: 通过 / 失败", "", "---", ""]
    (HERE / "report_low_fps.md").write_text("\n".join(lines))

    errs = sum(1 for r in results if "error" in r)
    print(f"\n完成: {len(results) - errs} 成功, {errs} 失败")
    print(f"输出: {out}\n      {HERE / 'report_low_fps.md'}")


if __name__ == "__main__":
    main()
