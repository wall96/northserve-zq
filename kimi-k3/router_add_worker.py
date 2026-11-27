#!/usr/bin/env python3
"""
把一个 P(prefill)/D(decode) 实例加入到某个 router(SMG)。

用法:
    python3 router_add_worker.py <router_ip> <worker_ip> <P|D> [bootstrap_port]

示例:
    python3 router_add_worker.py 10.51.5.76 10.51.12.19 P 8998
    python3 router_add_worker.py 10.51.5.76 10.51.2.25 D

说明(依据飞书文档 3.2 节 API 语义):
    POST /workers 返回 202 只表示注册任务已排队，脚本会轮询 GET /workers
    直到该 worker 出现且 is_healthy=true 才算注册成功。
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
    return next(
        (w for w in workers if w.get("url") == worker_url and w.get("worker_type") == worker_type),
        None,
    )


def main():
    if len(sys.argv) not in (4, 5):
        print(__doc__)
        sys.exit(2)

    router_url = f"http://{sys.argv[1]}:{ROUTER_PORT}"
    worker_url = f"http://{sys.argv[2]}:{WORKER_PORT}"
    role = sys.argv[3].upper()
    bootstrap_port = int(sys.argv[4]) if len(sys.argv) == 5 else None

    if role not in ROLE_MAP:
        print(f"角色必须是 P 或 D，收到: {sys.argv[3]}")
        sys.exit(2)
    worker_type = ROLE_MAP[role]

    existing = find_worker(get_workers(router_url), worker_url, worker_type)
    if existing is not None:
        print(f"{worker_url}({worker_type}) 已经在 {router_url} 中注册，跳过。当前状态: {existing}")
        sys.exit(0)

    payload = {"url": worker_url, "worker_type": worker_type}
    if worker_type == "prefill" and bootstrap_port is not None:
        payload["bootstrap_port"] = bootstrap_port

    try:
        status, _ = http_json("POST", f"{router_url}/workers", payload)
    except urllib.error.URLError as e:
        print(f"注册请求失败: {e}")
        sys.exit(1)
    print(f"POST /workers 已提交 (status={status})，等待 router 完成注册...")

    deadline = time.monotonic() + POLL_TIMEOUT_SECONDS
    while time.monotonic() < deadline:
        worker = find_worker(get_workers(router_url), worker_url, worker_type)
        if worker is not None and worker.get("is_healthy"):
            print(f"注册成功: {worker}")
            sys.exit(0)
        time.sleep(POLL_INTERVAL_SECONDS)

    print(f"等待超时({POLL_TIMEOUT_SECONDS}s): {worker_url}({worker_type}) 未在 {router_url} 变为 healthy")
    sys.exit(1)


if __name__ == "__main__":
    main()

