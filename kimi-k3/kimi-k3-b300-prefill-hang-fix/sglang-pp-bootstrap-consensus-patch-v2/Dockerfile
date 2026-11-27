# syntax=docker/dockerfile:1.6
#
# Kimi-K3 PD-disagg-prefill: PP bootstrap decision ordering + HiCache prefetch
# consensus fix, backported from china-qijizhifeng/BP-SGLang (private fork).
#
# This SUPERSEDES sglang-pp-hicache-consensus-patch/ (the PR #34287-only
# backport) -- that patch's entire change (_pp_filter_hicache_ready_rids) is
# included verbatim here, plus a second, larger fix for a related but
# distinct race: AbortReq arriving at different PP ranks at different times
# relative to an in-flight bootstrap consensus decision. Apply ONE of the two
# patch folders, not both -- they touch overlapping regions of
# scheduler_pp_mixin.py and will conflict if stacked.
#
# Source: https://github.com/china-qijizhifeng/BP-SGLang (private repo, not
# accessible from this environment -- diff extracted from a source tree the
# user downloaded, by diffing 4 changed files against a pristine copy of
# sglang commit 1033cae8d57e262c462beb67f01b8cd4170ff9de). No PR number / CI
# status available for this one, unlike PR #34287.
#
# WHAT this fixes (two related bugs in the PP bootstrap-rid ring consensus):
#
#   1. HiCache prefetch readiness (same as PR #34287): each PP stage used to
#      call check_prefetch_progress() independently, outside the existing
#      bootstrap-rid ring consensus. A request could be admitted on some
#      stages and skipped on others -> different logical batches per stage
#      -> PP proxy-tensor send/recv desync -> silent ring deadlock.
#
#   2. Bootstrap-decision vs. AbortReq ordering (new in this fork): a KV
#      failure or AbortReq can land on each PP rank at an arbitrary wall-clock
#      time relative to the ring's good/bad consensus for that same request.
#      If a rank unilaterally deleted the request from its local bootstrap
#      queue on the abort signal, that deletion could race an in-flight good
#      decision already committed on other ranks -> the ranks' waiting
#      queues (and therefore their micro-batch streams) diverge -> the same
#      silent ring deadlock via a different trigger.
#
#      Fix: PP0 becomes the single sequencer. Every good/bad reduction is
#      frozen into an immutable, sequence-numbered PPBootstrapDecision before
#      it's applied anywhere; every rank applies decisions strictly in order
#      and never re-derives or vetoes one locally. AbortReq carries a new
#      pp_bootstrap_abort_after_sequence field so a rank that hasn't caught
#      up to the decision an abort is ordered after defers the abort instead
#      of racing it.
#
# WHAT this does NOT fix:
#   The separate RuntimeError crash in set_mla_kv_buffer.py
#   (forward_normal_chunked_kv_prepare -> _set_mla_kv_buffer -> .view() on
#   cache_k_nope/cache_k_rope). Different file, different bug, still open.
#
# Verification done (see this folder's README for detail): patch applies
# cleanly + py_compiles against a pristine copy of commit 1033cae8; the
# fork's own test file (test_pp_abort_consensus.py, not shipped in this
# patch since it can't be collected without the full torch/transformers
# stack) was reimplemented standalone against the extracted patched logic --
# all 25 scenarios across its 3 test classes pass. NOT verified against the
# literal kimi-k3-0805 image contents or on real PP hardware.
#
# Build:
#   docker build -f Dockerfile -t harbor.local.clusters/bp/lmsysorg/sglang:kimi-k3-0805-pp-bootstrap-fix1 .
#   docker push  harbor.local.clusters/bp/lmsysorg/sglang:kimi-k3-0805-pp-bootstrap-fix1
#
# Rollback: patch --backup leaves .orig files in the image. Behavioral change
# (no env var gate, matches how the fork wrote it) -- if anything looks off,
# redeploy the previous tag rather than trying to disable it at runtime.

ARG BASE_IMAGE=harbor.local.clusters/bp/lmsysorg/sglang:kimi-k3-0805
FROM ${BASE_IMAGE}

WORKDIR /sgl-workspace/sglang
COPY 0001-pp-bootstrap-abort-ordering.patch /tmp/0001.patch

RUN set -eux; \
    cd /sgl-workspace/sglang; \
    PREFILL=python/sglang/srt/disaggregation/prefill.py; \
    IOSTRUCT=python/sglang/srt/managers/io_struct.py; \
    SCHED=python/sglang/srt/managers/scheduler.py; \
    PP=python/sglang/srt/managers/scheduler_pp_mixin.py; \
    patch -p1 --dry-run --forward -F 3 < /tmp/0001.patch; \
    patch -p1 --forward -F 3 --backup --suffix=.orig < /tmp/0001.patch; \
    grep -q "PPBootstrapDecision"              $PP; \
    grep -q "_pp_filter_hicache_ready_rids"     $PP; \
    grep -q "_pp_order_or_defer_abort_request"  $PP; \
    grep -q "pp_bootstrap_abort_after_sequence" $IOSTRUCT; \
    grep -q "_pp_order_or_defer_abort_request"  $SCHED; \
    grep -q "_pp_record_pending_bootstrap_failure" $PREFILL; \
    rm -f /tmp/0001.patch; \
    python3 -c "import py_compile; [py_compile.compile(f, doraise=True) for f in ('$PREFILL', '$IOSTRUCT', '$SCHED', '$PP')]"; \
    echo "==> OK"

LABEL bp.sglang.patch="pp-bootstrap-abort-ordering@2026-08-12" \
      bp.sglang.fixes="Kimi-K3 PD-disagg-prefill PP ring desync via HiCache prefetch readiness AND bootstrap-decision/AbortReq ordering races (backport from china-qijizhifeng/BP-SGLang, supersedes sglang-pp-hicache-consensus-patch)"
