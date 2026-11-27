# syntax=docker/dockerfile:1.6
#
# Kimi-K3 PD-disagg-prefill: PP HiCache prefetch readiness consensus fix.
#
# Upstream: https://github.com/sgl-project/sglang/pull/34287
#   "Fix PP HiCache prefetch readiness consensus" (wanghangyu/fix-pp-hicache-prefetch-consensus)
#   Status at the time this image was built: OPEN, NOT MERGED. CI on that PR
#   shows a failure, but it's the "Block draft PR" gate step (the PR is marked
#   draft, so sglang's CI policy skips the real test jobs entirely) -- not a
#   failing test. See 0001-pp-hicache-prefetch-consensus.patch's own new unit
#   test (test/registered/unit/managers/test_pp_hicache_prefetch_consensus.py)
#   plus a from-scratch reimplementation of its 4 scenarios run standalone
#   (no sglang import, to sidestep the heavy dependency chain) -- both pass.
#   Treat this as "logic verified offline, not yet CI-verified upstream."
#
# WHAT this fixes:
#   Each PP stage independently called check_prefetch_progress() (HiCache
#   local storage-prefetch readiness) before admitting a request into
#   waiting_queue. A request could pass the existing bootstrap-rid ring
#   consensus (every stage agrees KV bootstrap finished) but then get admitted
#   on some stages and not others, because HiCache-prefetch readiness was
#   checked OUTSIDE that consensus, independently, per stage. Stages could
#   then pick different logical batches for the same iteration -> PP proxy
#   tensor send/recv desyncs -> ring deadlock (SIGQUIT -> py-spy dump ->
#   kill_process_tree), with no exception, exactly like node-b300-002/003/004.
#
#   The fix folds check_prefetch_progress() into the SAME per-stage ring
#   consensus already used for bootstrap, via a new
#   _pp_filter_hicache_ready_rids() helper called from
#   _pp_pd_get_bootstrapped_ids(). A request only surfaces to waiting_queue
#   once every PP stage's local HiCache prefetch is ready, no new blocking
#   collective added.
#
# WHAT this does NOT fix:
#   The separate RuntimeError crash in set_mla_kv_buffer.py (both incidents:
#   node-b300-008 "shape [...] is invalid for input of size [...]" on
#   cache_k_nope, and the newest repro "view size is not compatible ...
#   Use .reshape() instead" on cache_k_rope, both inside
#   forward_normal_chunked_kv_prepare). That's a different code path
#   (model_executor / mem_cache, not scheduler_pp_mixin) and needs its own
#   fix -- this image does not touch it.
#
# Build:
#   docker build -f Dockerfile -t harbor.local.clusters/bp/lmsysorg/sglang:kimi-k3-0805-pp-hicache-consensus1 .
#   docker push  harbor.local.clusters/bp/lmsysorg/sglang:kimi-k3-0805-pp-hicache-consensus1
#
# Rollback: patch --backup leaves scheduler_pp_mixin.py.orig in the image.
# The change is behavioral (not just diagnostic, unlike the pp-hang-debug-patch
# image) -- if anything looks off after rollout, redeploy the previous tag
# rather than trying to toggle it off at runtime (there's no env var gate,
# matching upstream's own PR -- it's not written as opt-in).

ARG BASE_IMAGE=harbor.local.clusters/bp/lmsysorg/sglang:kimi-k3-0805
FROM ${BASE_IMAGE}

WORKDIR /sgl-workspace/sglang
COPY 0001-pp-hicache-prefetch-consensus.patch /tmp/0001.patch

RUN set -eux; \
    cd /sgl-workspace/sglang; \
    PP=python/sglang/srt/managers/scheduler_pp_mixin.py; \
    patch -p1 --dry-run --forward -F 3 < /tmp/0001.patch; \
    patch -p1 --forward -F 3 --backup --suffix=.orig < /tmp/0001.patch; \
    grep -q "_pp_filter_hicache_ready_rids" $PP; \
    rm -f /tmp/0001.patch; \
    python3 -c "import py_compile; py_compile.compile('$PP', doraise=True)"; \
    echo "==> OK"

LABEL bp.sglang.patch="pp-hicache-prefetch-consensus@2026-08-11" \
      bp.sglang.fixes="Kimi-K3 PD-disagg-prefill PP ring desync via unsynced HiCache prefetch readiness (upstream sglang PR #34287, unmerged)"
