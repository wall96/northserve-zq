# kimi-k3-b300-prefill-hang-fix

Investigation into a PP disagg-prefill ring send/recv hang on Kimi-K3 (B300,
pp_size=8, 3P/5D). Several independent incidents (node-b300-002/003/004) hung
up to ~90 minutes with no exception and no cache flush -- just one (sometimes
short, sometimes long) request left the whole 8-rank PP ring permanently
blocked on `point_to_point_pyobj` send/recv, only caught by SGLang's 1h
scheduler watchdog. Two other incidents (node-b300-008, and a later repro
under concurrent load) hit the same ring-deadlock *symptom* via a different
root cause: a real `RuntimeError` in `set_mla_kv_buffer.py` (`.view()` on
`cache_k_nope`/`cache_k_rope` failing inside
`forward_normal_chunked_kv_prepare`) killed one PP rank outright, and the
ring deadlock is just the downstream cascade of that crash.

`point_to_point_pyobj` matches send and recv purely by call-site order (no
tag/sequence number) -- so a *silent* hang (no exception) is always a
call-count or gate-state mismatch between two adjacent PP ranks; a hang
*preceded by* a traceback is a crash cascading into the same ring-deadlock
shape, which is a separate bug class.

## What's here

- **`sglang-pp-hang-debug-patch/`** — a diagnostic-only patch (no behavior
  change) against SGLang commit `1033cae8d57e262c462beb67f01b8cd4170ff9de`
  that adds per-PP-rank, per-send/recv-channel logging to
  `event_loop_pp_disagg_prefill`, gated behind a new `SGLANG_DEBUG_PP_HANG`
  env var (off by default, zero overhead when unset). See its own README for
  the Dockerfile build/deploy steps and the exact `grep`/`diff` commands to
  run on the resulting per-rank logs.
- **`sglang-pp-hicache-consensus-patch/`** — superseded, kept for reference.
  A *behavioral* fix backporting
  [upstream sglang PR #34287](https://github.com/sgl-project/sglang/pull/34287)
  (open/unmerged at the time of this backport) onto
  `harbor.local.clusters/bp/lmsysorg/sglang:kimi-k3-0805`. Fixes one half of
  the silent ring-desync family (node-b300-002/003/004): HiCache local
  prefetch readiness was checked independently per PP stage, outside the
  existing bootstrap-rid ring consensus, so stages could admit different
  logical batches and desync PP proxy tensors. See `sglang-pp-bootstrap-consensus-patch-v2/`
  instead — it includes this entire fix plus a second one.
- **`sglang-pp-bootstrap-consensus-patch-v2/`** — the current recommended
  fix, backported from `china-qijizhifeng/BP-SGLang` (private fork). Includes
  everything in `sglang-pp-hicache-consensus-patch/` verbatim, plus a fix for
  a related race: an `AbortReq` or local KV failure landing on a PP rank at
  an arbitrary time relative to that request's in-flight bootstrap-ring
  consensus could desync ranks' `waiting_queue`s the same way the HiCache bug
  did. Fix shape: PP0 sequences every bootstrap good/bad reduction into an
  immutable, sequence-numbered decision; every rank applies decisions
  strictly in order and defers any abort that arrives ahead of the decision
  it's ordered after. Does **not** fix the `set_mla_kv_buffer.py`
  crash-then-deadlock family. See its README for verification detail (offline
  logic checks against a standalone reimplementation of the fork's own 25
  test scenarios — all pass; not yet verified against the literal
  `kimi-k3-0805` image or on real PP hardware).
- **`send_long_miss_request.py`** — sends one long, deliberately cache-miss
  request (fresh random prefix every call, so it can never hit the radix
  cache) to an OpenAI-compatible endpoint, at a configurable token length.
  Used to reproduce the hang against a single P replica without needing real
  traffic.

## Status

Two independent bugs identified, one behavioral fix drafted (unverified on
real hardware/PP), one still open:

1. **PP bootstrap-ring consensus** (silent hang family: HiCache prefetch
   readiness + bootstrap-decision/AbortReq ordering) — fix drafted in
   `sglang-pp-bootstrap-consensus-patch-v2/`, needs an A/B repro run before
   trusting in prod.
2. **`set_mla_kv_buffer.py` `.view()` crash** (crash-then-deadlock family,
   node-b300-008 and a later repro under load) — root cause not yet fixed;
   next step is a diagnostic-only patch logging tensor shape/stride/
   contiguity right before the crash site to pin down why
   `cache_k_nope`/`cache_k_rope` end up non-contiguous or wrongly sized in
   `forward_normal_chunked_kv_prepare`.

Production incident logs (raw csv, internal IPs/request content) are
intentionally **not** included in this repo.

