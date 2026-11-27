#!/usr/bin/env python3
"""
把一个 P(prefill)/D(decode) 实例从某个 router(SMG) 中删除。

用法:
    python3 router_remove_worker.py <router_ip> <worker_ip> <P|D>

示例:
    python3 router_remove_worker.py 10.51.5.76 10.51.12.19 P
    python3 router_remove_worker.py 10.51.5.76 10.51.2.25 D

说明(依据飞书文档 3.2 节 API 语义 与 6.5 节安全缩容流程):
    1. 先按 url + worker_type 在 GET /workers 中查到该 worker 的内部 id
    2. DELETE /workers/{id} 返回 202 只表示摘除任务已排队，脚本会轮询 GET /workers
       直到该 worker 从列表中消失才算摘除成功
    3. 本脚本只摘除 router 侧的注册，不会释放/删除底层 Pod 或 Job，
       缩容后请按文档 6.6 节做 smoke 检查，确认 worker 侧 active 请求归零后再回收资源
    router 固定用 38848 端口，P/D worker 固定用 30000 端口。
"""

import json
import sys
import time
import urllib.error
import urllib.request

REQUEST_TIMEOUT = 10
POLL_INTERVAL_SECONDS = 2
POLL_TIMEOUT_SECONDS = 300

ROUTER_PORT = 38848
WORKER_PORT = 37878

ROLE_MAP = {"P": "prefill", "D": "decode"}


def http_json(method, url, body=None):
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(url, data=data, method=method)
    if data is not None:
        req.add_header("Content-Type", "application/json")
    with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT) as resp:
        raw = resp.read()
        return resp.status, (json.loads(raw) if raw else {})


def get_workers(router_url):
    _, body = http_json("GET", f"{router_url}/workers")
    return body.get("workers", [])


def find_worker(workers, worker_url, worker_type):
    matches = [w for w in workers if w.get("url") == worker_url and w.get("worker_type") == worker_type]
    return matches


def main():
    if len(sys.argv) != 4:
        print(__doc__)
        sys.exit(2)

    router_url = f"http://{sys.argv[1]}:{ROUTER_PORT}"
    worker_url = f"http://{sys.argv[2]}:{WORKER_PORT}"
    role = sys.argv[3].upper()

    if role not in ROLE_MAP:
        print(f"角色必须是 P 或 D，收到: {sys.argv[3]}")
        sys.exit(2)
    worker_type = ROLE_MAP[role]

    matches = find_worker(get_workers(router_url), worker_url, worker_type)
    if not matches:
        print(f"{worker_url}({worker_type}) 不在 {router_url} 的注册列表中，无需删除。")
        sys.exit(0)
    if len(matches) > 1:
        print(f"{router_url} 中存在重复注册: {matches}，请人工确认后再删除。")
        sys.exit(1)

    worker_id = matches[0]["id"]
    try:
        status, _ = http_json("DELETE", f"{router_url}/workers/{worker_id}")
    except urllib.error.URLError as e:
        print(f"删除请求失败: {e}")
        sys.exit(1)
    print(f"DELETE /workers/{worker_id} 已提交 (status={status})，等待 router 完成摘除...")

    deadline = time.monotonic() + POLL_TIMEOUT_SECONDS
    while time.monotonic() < deadline:
        if not find_worker(get_workers(router_url), worker_url, worker_type):
            print(f"摘除成功: {worker_url}({worker_type}) 已从 {router_url} 消失")
            sys.exit(0)
        time.sleep(POLL_INTERVAL_SECONDS)

    print(f"等待超时({POLL_TIMEOUT_SECONDS}s): {worker_url}({worker_type}) 仍未从 {router_url} 消失")
    sys.exit(1)


if __name__ == "__main__":
    main()

