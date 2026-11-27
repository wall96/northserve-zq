#!/usr/bin/env python3
"""Kimi K3 视频数量上限截断测试脚本（独立于 run_kimi_video_test.py）。

专门测试"一条请求里的视频数量超过服务端上限（当前是 2）"这两种场景：
  L1 同轮一次性发 3 个视频
  L2 跨轮累积到 3 个视频（第1、2轮各1个 + 第3轮再来1个）
用例定义在 test_video_limit_cases.json，跟 run_kimi_video_test.py 用的
test_cases.json 是两份独立文件，互不影响。

这两条用例的判断标准跟正常用例是反的：模型"说不出/看不到最早那个超限视频的
内容"才算通过（证明截断生效），完整说出了反而是失败——具体判断标准写在
每条用例的 ground_truth 里。

用法:
  export KIMI_API_KEY=sk-...   # 私有化无鉴权可不设
  python3 run_kimi_video_limit_test.py --base-url http://your-host:port/v1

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

    if "turns" in case:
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

    cases = json.loads((HERE / "test_video_limit_cases.json").read_text())
    print(f"共 {len(cases)} 条超限截断用例, model={args.model}, endpoint={args.base_url}\n")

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

    out = HERE / "results_video_limit.json"
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2))

    # Markdown 报告
    # 注意：用 case 本身是否有 "turns" 字段来判断分支，而不是看结果字典里
    # 有没有 turns_result —— run_case 遇到网络层异常（如连接失败）时会被
    # 外层 try/except 兜成一个只有 error 字段的裸字典，turns 类型用例这种
    # 情况下结果里不会有 turns_result，用 .get() 兜底避免 KeyError。
    lines = ["# Kimi 视频数量上限截断测试报告",
             f"- model: `{args.model}`  endpoint: `{args.base_url}`",
             f"- 时间: {time.strftime('%Y-%m-%d %H:%M')}",
             "- 判断标准与常规用例相反：模型说不出/看不到被截断掉的那个视频，才是通过。", ""]
    for r in results:
        lines += [f"## {case_label(r)}  ({r['category']})"]
        if "turns" in r:
            if "turns_result" in r:
                for j, t in enumerate(r["turns_result"], 1):
                    lines += [f"### 第 {j} 轮", f"**问题**: {t.get('question', '(未知)')}", ""]
                    if "error" in t:
                        lines += [f"**结果**: ERROR — `{t['error']}`", ""]
                    else:
                        lines += [f"**回答** ({t.get('latency_s', '?')}s):", "",
                                  "> " + t.get("answer", "").replace("\n", "\n> "), ""]
            elif "error" in r:
                lines += [f"**结果**: ERROR（整轮请求异常，未拿到任何单轮结果）— `{r['error']}`", ""]
            lines += [f"**真值**: {r.get('ground_truth', '')}", ""]
        else:
            lines += [f"**问题**: {r.get('question', '')}", "", f"**真值**: {r.get('ground_truth', '')}", ""]
            if "error" in r:
                lines += [f"**结果**: ERROR — `{r['error']}`", ""]
            else:
                lines += [f"**Kimi 回答** ({r.get('latency_s', '?')}s):", "",
                          "> " + r.get("answer", "").replace("\n", "\n> "), ""]
        lines += ["- [ ] 判定: 通过 / 失败", "", "---", ""]
    (HERE / "report_video_limit.md").write_text("\n".join(lines))

    errs = sum(1 for r in results if "error" in r)
    print(f"\n完成: {len(results) - errs} 成功, {errs} 失败")
    print(f"输出: {out}\n      {HERE / 'report_video_limit.md'}")


if __name__ == "__main__":
    main()
