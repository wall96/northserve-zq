# Kimi-K3 PD-disagg-prefill — PP HiCache prefetch readiness consensus fix

> **Superseded by `../sglang-pp-bootstrap-consensus-patch-v2/`.** That patch
> includes this entire change verbatim plus a second fix for a related
> bootstrap-decision/AbortReq ordering race. Kept here for history/reference
> — don't apply both, they touch overlapping regions of
> `scheduler_pp_mixin.py`.

Behavioral fix (not a diagnostic patch like `sglang-pp-hang-debug-patch/`).
Backports [sglang PR #34287](https://github.com/sgl-project/sglang/pull/34287)
("Fix PP HiCache prefetch readiness consensus") onto
`harbor.local.clusters/bp/lmsysorg/sglang:kimi-k3-0805`.

## Confidence level — read before rolling out

- The upstream PR is **open, unmerged**, branch `wanghangyu/fix-pp-hicache-prefetch-consensus`.
- Its CI shows a red X, but the failing step is `Block draft PR` (the PR is
  marked draft, so sglang's CI policy skips every real test job — they all
  show `skipped`, not `failure`). **The fix itself was never actually run by
  upstream CI.**
- I verified offline instead:
  - `patch --dry-run` + real apply + `py_compile` against a pristine copy of
    commit `1033cae8d57e262c462beb67f01b8cd4170ff9de` (the commit our K3 image
    code is on) — applies cleanly, compiles.
  - Re-implemented the PR's own 4 unit-test scenarios
    (`test_pp_hicache_prefetch_consensus.py`) in a standalone harness that
    doesn't import the `sglang` package (the real test module can't be
    collected without the full torch/transformers/orjson stack) — all 4 pass
    against the patched logic.
- **Not verified**: this patch was not test-applied against the literal
  `kimi-k3-0805` image tag's actual file contents (no access to pull that
  private image from here). The Dockerfile's `patch --dry-run` step is the
  safety net — if `kimi-k3-0805`'s `scheduler_pp_mixin.py` has diverged from
  commit `1033cae8` in this region, the **build fails loudly** instead of
  silently mis-patching.
- **Not verified on real hardware**: no distributed PP repro was run with this
  patch. Treat this as "logic verified offline, ready to A/B test" — plan to
  run it through the same `send_long_miss_request.py` reproduction before
  trusting it in prod.

## What it fixes

Root cause (from the PR description, matches our own py-spy findings on
node-b300-002/003/004): each PP stage independently called
`check_prefetch_progress()` (HiCache local storage-prefetch readiness) before
admitting a request into `waiting_queue`. A request could pass the existing
bootstrap-rid ring consensus (every stage agrees KV bootstrap finished) but
then get admitted into the running batch on some stages and skipped on
others, because HiCache-prefetch readiness was checked **outside** that
consensus. Stages picking different logical batches for the same iteration is
exactly the PP proxy-tensor send/recv desync we saw in the py-spy dumps (PP0
stuck sending, PP1 stuck waiting to receive, PP2-7 cascading) — no exception,
just a permanent ring stall until the 1h watchdog.

The fix (`_pp_filter_hicache_ready_rids`, called from
`_pp_pd_get_bootstrapped_ids`) folds the HiCache-readiness check into the
*same* per-stage ring consensus already used for bootstrap, so a request only
surfaces to `waiting_queue` once every PP stage's local HiCache prefetch is
ready — no new blocking collective, same protocol shape as before.

## What it does **not** fix

The separate `RuntimeError` crash in `set_mla_kv_buffer.py` (`.view()` on
`cache_k_nope`/`cache_k_rope` failing — a raw size mismatch in the
node-b300-008 incident, a non-contiguous-view error in the newest repro),
both inside `forward_normal_chunked_kv_prepare`. That's model-executor /
mem_cache code, unrelated to the scheduler-side bootstrap consensus this PR
touches. If a PP7-style crash-then-deadlock happens again after rolling this
out, that's the still-open bug — see the crash traceback analysis from the
latest repro for where to look next.

## Build

```bash
docker build -f Dockerfile \
  -t harbor.local.clusters/bp/lmsysorg/sglang:kimi-k3-0805-pp-hicache-consensus1 .
docker push harbor.local.clusters/bp/lmsysorg/sglang:kimi-k3-0805-pp-hicache-consensus1
```

`BASE_IMAGE` defaults to `harbor.local.clusters/bp/lmsysorg/sglang:kimi-k3-0805`
(pass `--build-arg BASE_IMAGE=...` to override).

## Deploy & verify

No env var gate on this one (matches how upstream wrote it — it's not opt-in).
Roll out to prefill replicas, then re-run the same reproduction:

```bash
python send_long_miss_request.py --url http://<P-replica>:30000/v1 \
    --model k3-online --length 40000
```

If it still hangs the same way, grab py-spy / `cur_batch_for_debug` again and
check whether the stack shapes match the *old* HiCache-consensus signature
(PP0 stuck send on the bootstrap-consensus channel, PP1 stuck on proxy-tensor
recv) or something new (which would point at the `set_mla_kv_buffer.py` bug
or a third cause). Worth combining with `sglang-pp-hang-debug-patch/` in the
same image for that next round — the two patches touch disjoint regions of
`scheduler_pp_mixin.py` and apply cleanly together (checked).

## Rollback

Behavioral change, not diagnostic-only — if something looks off after
rollout, redeploy the previous `kimi-k3-0805` tag rather than trying to
disable it at runtime. `patch --backup` leaves
`scheduler_pp_mixin.py.orig` in the image for reference.
