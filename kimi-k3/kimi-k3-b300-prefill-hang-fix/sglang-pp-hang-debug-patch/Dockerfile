# syntax=docker/dockerfile:1.6
#
# Kimi-K3 PD-disagg-prefill (pp_size=8): diagnostic-only instrumentation for
# the PP ring send/recv hang seen in production (3P/5D, node-b300-002/003/008).
#
# WHAT this image adds (see 0001-pp-hang-debug.patch):
#   - environ.py: two new opt-in env vars, SGLANG_DEBUG_PP_HANG (default off)
#     and SGLANG_DEBUG_PP_HANG_DIR.
#   - scheduler_pp_mixin.py: per-rank, per-channel send/recv logging in
#     event_loop_pp_disagg_prefill, gated behind a bool cached once in
#     init_pp_loop_state. Zero overhead when the env var is unset -- every
#     call site is `if self._pp_dbg_enabled: ...`, no GPU tensor is touched,
#     nothing is logged between a stream wait_event/synchronize and its
#     paired send/recv.
#
# This is NOT a behavioral fix. It only adds logging so a real repro
# (kimi-K3/send_long_miss_request.py against one P replica) can be diffed
# across the 8 PP ranks to find where the bmbs/tmbs send/recv gate first
# diverges between neighbors. See
# /Users/wall/.claude/plans/frolicking-sauteeing-bunny.md for the full design
# and kimi-K3/*挂死* for the incident writeups this is investigating.
#
# BASE_IMAGE: point this at whatever image your Kimi-K3 P/D replicas
# currently run (check the deployment job spec / NorthServe scene yaml for
# the `image:` field actually in use -- this repo doesn't have a committed
# Kimi-K3 base image reference the way qwen3.5/BP-SGLang-579f84b does for
# v0.5.12, so it must be supplied at build time).
#
# Build:
#   docker build --build-arg BASE_IMAGE=<your-current-k3-image> \
#     -f Dockerfile -t harbor.local.clusters/bp/lmsysorg/sglang:<tag>-pp-hang-debug1 .
#   docker push harbor.local.clusters/bp/lmsysorg/sglang:<tag>-pp-hang-debug1
#
# Run: same as today, plus set on the P replicas only:
#   SGLANG_DEBUG_PP_HANG=1
# Then reproduce with kimi-K3/send_long_miss_request.py and collect
# /tmp/sglang_pp_hang_debug/*.log from each P pod while it's still hung
# (lines are flushed immediately, no need to wait for/trigger the watchdog).
#
# Rollback: 0001 leaves scheduler_pp_mixin.py.orig and environ.py.orig in the
# image; the patch is purely additive (no existing line removed) so leaving
# SGLANG_DEBUG_PP_HANG unset is functionally identical to the unpatched image.

ARG BASE_IMAGE
FROM ${BASE_IMAGE}

WORKDIR /sgl-workspace/sglang
COPY 0001-pp-hang-debug.patch /tmp/0001.patch

RUN set -eux; \
    cd /sgl-workspace/sglang; \
    ENV_PY=python/sglang/srt/environ.py; \
    PP=python/sglang/srt/managers/scheduler_pp_mixin.py; \
    patch -p1 --dry-run --forward -F 3 < /tmp/0001.patch; \
    patch -p1 --forward -F 3 --backup --suffix=.orig < /tmp/0001.patch; \
    grep -q "SGLANG_DEBUG_PP_HANG"  $ENV_PY; \
    grep -q "_pp_dbg_enabled"       $PP; \
    rm -f /tmp/0001.patch; \
    python3 -c "import py_compile; py_compile.compile('$ENV_PY', doraise=True); py_compile.compile('$PP', doraise=True)"; \
    echo "==> OK"

LABEL bp.sglang.patch="pp-hang-debug@2026-08-10" \
      bp.sglang.fixes="Kimi-K3 PD-disagg-prefill PP ring send/recv hang: diagnostic instrumentation only, no behavior change"
