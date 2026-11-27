#!/usr/bin/env python3
"""
在一台有 K8s 权限(配好 kubeconfig / 在集群内有 sglang-router 那个 SA 权限)的 CPU 机器上跑,
不需要登录到每台 GPU 机器。用 `kubectl` 去查两类对象,然后直接调 router HTTP API 补注册:

    1. P/D worker:按 label 选择器(默认 model=k3-online,sglang-role in (prefill,decode))
       在 --namespace 下列出真实存在的 pod,读它的 status.podIP(P/D pod 是 hostNetwork,
       podIP 就是那台 GPU 机器的节点 IP)和 sglang-role label(prefill/decode 谁是谁会变,
       每次都以 k8s 上的 label 为准,不写死)。可选用 --pd-ips 传入你已知的机器白名单
       (默认 10.51.1.1~10.51.1.8)做一层保险过滤,不在白名单里的 pod 只告警不处理。

    2. router:按 label 选择器(默认 app=k3-online-minilb)在 --namespace 下列出当前的
       router pod,取 status.podIP(router 也是 hostNetwork,IP 会随重建/漂移变化,所以
       每轮都重新查,不缓存)。

    对每个 (ip, role) 都健康(GET http://ip:30000/health 200)的 worker,依次尝试注册到
    查到的每一个 router 副本(GET /workers 看有没有 + 没有就 POST /workers 再轮询到
    is_healthy=true)。

根因背景(为什么 router 自带的 K8s service-discovery 不会自动把重启的 worker 加回去):
    sgl-model-gateway/src/service_discovery.rs 里,SD 用一个进程内存的 tracked_pods 集合
    对 Pod 事件去重,这个集合是在把 AddWorker 任务"提交进队列"那一刻就记账,而不是等任务
    真正执行成功才记账(job_queue.rs 的 submit() 只把任务塞进 channel 就返回,不等执行结果)。
    如果那次注册因为模型加载超过 --worker-startup-timeout-secs 而失败,SD 既不会重试,也不会
    把这条记账擦掉。P/D pod 是 hostNetwork,容器原地重启后 Pod 的 name/ip/status/is_ready
    会和崩溃前完全一样,在 SD 眼里就是"处理过的重复事件",永远不会再触发 AddWorker。
    这个脚本直接绕开 SD,靠现查 k8s + 探活 + 调 API 来补这个洞。

依赖: 只需要能在 PATH 里跑通 `kubectl get pods -n <namespace> ...`,不需要装 python k8s 库。

用法:
    python3 k8s_heal_join.py [--namespace qiji]
                              [--pd-selector "model=k3-online,sglang-role in (prefill,decode)"]
                              [--router-selector app=k3-online-minilb]
                              [--pd-ips 10.51.1.1,10.51.1.2,...,10.51.1.8]
                              [--loop SECONDS] [--kubeconfig PATH] [--context NAME]

示例:
    # 一次性巡检 + 补注册
    python3 k8s_heal_join.py

    # 常驻:每 30s 巡检一次(建议部署成这台 CPU 机器上的 systemd service)
    python3 k8s_heal_join.py --loop 30
"""

import argparse
import ipaddress
import json
import subprocess
import sys
import time
import urllib.error
import urllib.request

ROUTER_PORT = 38848
WORKER_PORT = 37878
LOCAL_HEALTH_TIMEOUT = 5
REQUEST_TIMEOUT = 10
POLL_INTERVAL_SECONDS = 2
POLL_TIMEOUT_SECONDS = 300

DEFAULT_NAMESPACE = "qiji"
DEFAULT_PD_SELECTOR = "model=k3-online,sglang-role in (prefill,decode)"
DEFAULT_ROUTER_SELECTOR = "app=k3-online-minilb"
DEFAULT_PD_IPS = [f"10.51.1.{i}" for i in range(1, 9)]
BOOTSTRAP_PORT_ANNOTATION = "sglang.ai/bootstrap-port"


def kubectl_get_pods(namespace, selector, kubeconfig=None, context=None):
    cmd = ["kubectl", "get", "pods", "-n", namespace, "-l", selector, "-o", "json"]
    if kubeconfig:
        cmd += ["--kubeconfig", kubeconfig]
    if context:
        cmd += ["--context", context]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=20)
    except FileNotFoundError:
        print("找不到 kubectl 命令,请确认这台机器已安装并配置好 kubeconfig")
        sys.exit(2)
    except subprocess.TimeoutExpired:
        print(f"kubectl 查询超时: {' '.join(cmd)}")
        return []
    if proc.returncode != 0:
        print(f"kubectl 查询失败 ({' '.join(cmd)}): {proc.stderr.strip()}")
        return []
    try:
        return json.loads(proc.stdout).get("items", [])
    except json.JSONDecodeError as e:
        print(f"解析 kubectl 输出失败: {e}")
        return []


def pod_is_ready_running(pod):
    status = pod.get("status", {})
    if status.get("phase") != "Running":
        return False
    if pod.get("metadata", {}).get("deletionTimestamp"):
        return False
    for cond in status.get("conditions", []):
        if cond.get("type") == "Ready":
            return cond.get("status") == "True"
    return False


def discover_pd_workers(namespace, selector, pd_ips_whitelist, kubeconfig, context):
    """返回 [(ip, role, bootstrap_port), ...],role 取自 sglang-role label,现查不写死。"""
    pods = kubectl_get_pods(namespace, selector, kubeconfig, context)
    workers = []
    for pod in pods:
        meta = pod.get("metadata", {})
        labels = meta.get("labels", {})
        role = labels.get("sglang-role")
        ip = pod.get("status", {}).get("podIP")
        name = meta.get("name", "?")
        if not ip or role not in ("prefill", "decode"):
            continue
        if not pod_is_ready_running(pod):
            print(f"  [跳过] pod={name} ip={ip} role={role} 在 k8s 里还没 Ready/Running")
            continue
        if pd_ips_whitelist and ip not in pd_ips_whitelist:
            print(f"  [告警] pod={name} ip={ip} role={role} 不在已知的 8 台机器白名单里,跳过")
            continue
        bootstrap_port = None
        ann = meta.get("annotations", {}) or {}
        if role == "prefill" and BOOTSTRAP_PORT_ANNOTATION in ann:
            try:
                bootstrap_port = int(ann[BOOTSTRAP_PORT_ANNOTATION])
            except ValueError:
                pass
        workers.append((ip, role, bootstrap_port))
    return workers


def discover_router_ips(namespace, selector, kubeconfig, context):
    pods = kubectl_get_pods(namespace, selector, kubeconfig, context)
    ips = []
    for pod in pods:
        if not pod_is_ready_running(pod):
            continue
        ip = pod.get("status", {}).get("podIP")
        if ip:
            ips.append(ip)
    return ips


def http_json(method, url, body=None, timeout=REQUEST_TIMEOUT):
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(url, data=data, method=method)
    if data is not None:
        req.add_header("Content-Type", "application/json")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read()
        return resp.status, (json.loads(raw) if raw else {})


def worker_healthy(worker_ip):
    url = f"http://{worker_ip}:{WORKER_PORT}/health"
    try:
        with urllib.request.urlopen(url, timeout=LOCAL_HEALTH_TIMEOUT) as resp:
            return 200 <= resp.status < 300
    except Exception as e:
        print(f"  健康检查失败 ({url}): {e}")
        return False


def get_workers(router_url):
    _, body = http_json("GET", f"{router_url}/workers")
    return body.get("workers", [])


def find_worker(workers, worker_url, worker_type):
    return next(
        (w for w in workers if w.get("url") == worker_url and w.get("worker_type") == worker_type),
        None,
    )


def join_router(router_ip, worker_url, worker_type, bootstrap_port):
    router_url = f"http://{router_ip}:{ROUTER_PORT}"
    try:
        existing = find_worker(get_workers(router_url), worker_url, worker_type)
    except (urllib.error.URLError, OSError) as e:
        print(f"    [router {router_ip}] 查询 /workers 失败: {e}")
        return False

    if existing is not None:
        if existing.get("is_healthy"):
            print(f"    [router {router_ip}] 已注册且健康,跳过")
            return True
        print(f"    [router {router_ip}] 已注册但当前 unhealthy,交给 router 自身健康检查自愈")
        return False

    payload = {"url": worker_url, "worker_type": worker_type}
    if worker_type == "prefill" and bootstrap_port is not None:
        payload["bootstrap_port"] = bootstrap_port

    try:
        status, _ = http_json("POST", f"{router_url}/workers", payload)
    except (urllib.error.URLError, OSError) as e:
        print(f"    [router {router_ip}] 注册请求失败: {e}")
        return False
    print(f"    [router {router_ip}] POST /workers 已提交 (status={status}),等待变为 healthy...")

    deadline = time.monotonic() + POLL_TIMEOUT_SECONDS
    while time.monotonic() < deadline:
        try:
            worker = find_worker(get_workers(router_url), worker_url, worker_type)
        except (urllib.error.URLError, OSError):
            worker = None
        if worker is not None and worker.get("is_healthy"):
            print(f"    [router {router_ip}] 注册成功")
            return True
        time.sleep(POLL_INTERVAL_SECONDS)

    print(f"    [router {router_ip}] 等待超时({POLL_TIMEOUT_SECONDS}s),仍未 healthy")
    return False


def run_once(args, pd_ips_whitelist):
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] 巡检开始 (namespace={args.namespace})")

    router_ips = discover_router_ips(
        args.namespace, args.router_selector, args.kubeconfig, args.context
    )
    if not router_ips:
        print("  没查到任何 Ready 的 router pod,本轮跳过")
        return
    print(f"  当前 router 副本 IP: {router_ips}")

    workers = discover_pd_workers(
        args.namespace, args.pd_selector, pd_ips_whitelist, args.kubeconfig, args.context
    )
    if not workers:
        print("  没查到任何 Ready 的 P/D pod")
        return

    for ip, role, bootstrap_port in workers:
        worker_url = f"http://{ip}:{WORKER_PORT}"
        print(f"  检测 {worker_url} (role={role}, bootstrap_port={bootstrap_port})")
        if not worker_healthy(ip):
            print("    本机 sglang server 未就绪,跳过")
            continue
        for router_ip in router_ips:
            join_router(router_ip, worker_url, role, bootstrap_port)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--namespace", default=DEFAULT_NAMESPACE)
    parser.add_argument("--pd-selector", default=DEFAULT_PD_SELECTOR)
    parser.add_argument("--router-selector", default=DEFAULT_ROUTER_SELECTOR)
    parser.add_argument(
        "--pd-ips", default=",".join(DEFAULT_PD_IPS),
        help="已知会跑推理的机器白名单,逗号分隔;传空字符串关闭白名单过滤",
    )
    parser.add_argument("--kubeconfig", default=None)
    parser.add_argument("--context", default=None)
    parser.add_argument(
        "--loop", type=int, default=None, metavar="SECONDS",
        help="常驻模式:每隔 SECONDS 秒巡检一次;不传则只跑一次",
    )
    args = parser.parse_args()

    pd_ips_whitelist = set()
    if args.pd_ips.strip():
        for ip in args.pd_ips.split(","):
            ip = ip.strip()
            if not ip:
                continue
            try:
                ipaddress.ip_address(ip)
            except ValueError:
                print(f"忽略无效 IP: {ip}")
                continue
            pd_ips_whitelist.add(ip)

    if args.loop:
        while True:
            try:
                run_once(args, pd_ips_whitelist)
            except Exception as e:
                print(f"本轮巡检异常: {e}")
            time.sleep(args.loop)
    else:
        run_once(args, pd_ips_whitelist)


if __name__ == "__main__":
    main()

