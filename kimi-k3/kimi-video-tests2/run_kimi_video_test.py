#!/usr/bin/env python3
"""Kimi K3 (私有化部署) 视频输入能力测试脚本。

读取 test_cases.json，支持三种用例格式:
  1. 单视频:   {"video": "x.mp4", "question": "...", ...}
  2. 同轮多视频: {"videos": ["a.mp4","b.mp4"], "question": "...", ...}
  3. 多轮会话:  {"turns": [{"video": "a.mp4", "question": "..."},
                           {"video": "b.mp4", "question": "..."},
                           {"question": "..."}], ...}   # turn 可无视频
视频以 base64 data URL 放入 video_url 内容块。

用法:
  export KIMI_API_KEY=sk-...   # 私有化无鉴权可不设
  python3 run_kimi_video_test.py --base-url http://your-host:port/v1
  python3 run_kimi_video_test.py --base-url ... --only 01,16,18

仅依赖 requests: pip install requests
"""
import argparse
import base64
import json
import mimetypes
import os
import sys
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
    payload = {"model": model, "messages": messages}
    # kimi-k3 的 temperature 固定为 1.0，传其他值会报错；仅对非 k3 模型显式设低温
    if not model.startswith("kimi-k3"):
        payload["temperature"] = 0.2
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

    if "turns" in case:  # 多轮会话
        turn_results = []
        for t in case["turns"]:
            videos = [t["video"]] if "video" in t else []
            messages.append({"role": "user", "content": user_content(videos, t["question"])})
            res = chat(messages, model, base_url, headers)
            if "error" in res:
                turn_results.append({"question": t["question"], **res})
                return {"turns_result": turn_results, "error": res["error"]}
            messages.append({"role": "assistant", "content": res["answer"]})
            turn_results.append({"question": t["question"], **res})
        return {"turns_result": turn_results}

    videos = case["videos"] if "videos" in case else [case["video"]]
    messages.append({"role": "user", "content": user_content(videos, case["question"])})
    return chat(messages, model, base_url, headers)


def case_label(case: dict) -> str:
    if "turns" in case:
        vids = [t.get("video", "-") for t in case["turns"]]
        return f"id={case.get('id','?')} turns[{' -> '.join(vids)}]"
    if "videos" in case:
        return f"id={case.get('id','?')} multi[{', '.join(case['videos'])}]"
    return case["video"]


def matches(case: dict, prefixes: tuple) -> bool:
    if case.get("id", "").startswith(prefixes):
        return True
    v = case.get("video", "")
    return v.startswith(prefixes)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", required=True, help="私有化部署端点，如 http://host:port/v1")
    ap.add_argument("--model", default="kimi-k3")
    ap.add_argument("--only", help="逗号分隔的编号前缀（视频编号或用例id），如 01,16,18")
    ap.add_argument("--api-key", help="默认读环境变量 KIMI_API_KEY；不设则不带鉴权头")
    args = ap.parse_args()

    api_key = args.api_key or os.environ.get("KIMI_API_KEY")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    cases = json.loads((HERE / "test_cases.json").read_text())
    if args.only:
        prefixes = tuple(p.strip() for p in args.only.split(","))
        cases = [c for c in cases if matches(c, prefixes)]
    print(f"共 {len(cases)} 条用例, model={args.model}, endpoint={args.base_url}\n")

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
        elif "turns_result" in res:
            lat = sum(t.get("latency_s") or 0 for t in res["turns_result"])
            print(f"ok ({len(res['turns_result'])} turns, {round(lat,1)}s)")
        else:
            print(f"ok ({res['latency_s']}s)")
        time.sleep(1)

    out = HERE / "results.json"
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2))

    # Markdown 报告
    lines = ["# Kimi 视频测试报告", f"- model: `{args.model}`  endpoint: `{args.base_url}`",
             f"- 时间: {time.strftime('%Y-%m-%d %H:%M')}", ""]
    for r in results:
        lines += [f"## {case_label(r)}  ({r['category']})"]
        if "turns_result" in r:
            for j, t in enumerate(r["turns_result"], 1):
                lines += [f"### 第 {j} 轮", f"**问题**: {t['question']}", ""]
                if "error" in t:
                    lines += [f"**结果**: ERROR — `{t['error']}`", ""]
                else:
                    lines += [f"**回答** ({t['latency_s']}s):", "",
                              "> " + t["answer"].replace("\n", "\n> "), ""]
            lines += [f"**真值**: {r['ground_truth']}", ""]
        else:
            lines += [f"**问题**: {r['question']}", "", f"**真值**: {r['ground_truth']}", ""]
            if "error" in r:
                lines += [f"**结果**: ERROR — `{r['error']}`", ""]
            else:
                lines += [f"**Kimi 回答** ({r['latency_s']}s):", "",
                          "> " + r["answer"].replace("\n", "\n> "), ""]
        lines += ["- [ ] 判定: 通过 / 失败", "", "---", ""]
    (HERE / "report.md").write_text("\n".join(lines))

    # 时长/token 对照表：判断抽帧策略与时长上限的关键数据
    dur_rows = [r for r in results if str(r.get("id", "")).startswith(("26", "27", "28", "29", "30"))]
    if dur_rows:
        lines += ["## 时长 vs token 用量对照", "",
                  "| 用例 | 时长档 | prompt_tokens | 延迟(s) | 结果 |", "|---|---|---|---|---|"]
        for r in dur_rows:
            label = r["category"].split("/")[-1]
            pt = (r.get("usage") or {}).get("prompt_tokens", "-")
            status = "ERROR" if "error" in r else "ok"
            lines += [f"| {r.get('id')} | {label} | {pt} | {r.get('latency_s','-')} | {status} |"]
        lines += ["", "解读：prompt_tokens 随时长线性增长 = 固定 fps 抽帧；"
                  "增长到某档后持平 = 有最大帧数上限（有效时长被截断）。", "", "---", ""]
        (HERE / "report.md").write_text("\n".join(lines))

    errs = sum(1 for r in results if "error" in r)
    print(f"\n完成: {len(results) - errs} 成功, {errs} 失败")
    print(f"输出: {out}\n      {HERE / 'report.md'}")


if __name__ == "__main__":
    main()
