# Kimi-K3 PD-disagg-prefill — PP bootstrap decision ordering + HiCache consensus fix (v2)

Behavioral fix, backported from `china-qijizhifeng/BP-SGLang` (private repo —
not accessible from here; this patch was extracted by diffing 4 files in a
source tree the user downloaded against a pristine copy of sglang commit
`1033cae8d57e262c462beb67f01b8cd4170ff9de`, since no `.git` history was
available in the download).

**This supersedes `sglang-pp-hicache-consensus-patch/`** (the PR #34287-only
backport). That patch's entire change is included here verbatim, plus a
second, larger fix. Apply one or the other, not both — they touch
overlapping regions of `scheduler_pp_mixin.py`.

## What changed — 4 files

- `python/sglang/srt/managers/scheduler_pp_mixin.py` (the bulk of it)
- `python/sglang/srt/managers/io_struct.py` — one new field on `AbortReq`
- `python/sglang/srt/managers/scheduler.py` — `abort_request` gains a
  PP-ordering check up front
- `python/sglang/srt/disaggregation/prefill.py` — `pop_bootstrapped`'s local
  KV-poll handling is more careful about what it's allowed to decide alone

## Two bugs fixed, both in the PP bootstrap-rid ring consensus

**1. HiCache prefetch readiness** (identical to PR #34287): each PP stage
called `check_prefetch_progress()` independently, outside the existing
bootstrap-rid ring consensus. A request could be admitted on some stages and
skipped on others in the same iteration → different logical batches per
stage → PP proxy-tensor send/recv desync → silent ring deadlock (the
node-b300-002/003/004 family).

**2. Bootstrap-decision vs. AbortReq ordering** (new in this fork, not in
PR #34287): a KV failure or an `AbortReq` can reach each PP rank at an
arbitrary wall-clock time relative to that same request's good/bad ring
consensus. If a rank unilaterally deleted the request from its local
bootstrap queue right when it observed the failure/abort, that deletion
could race an already-in-flight (or already-committed-elsewhere) good
decision — ranks' `waiting_queue`s, and therefore their micro-batch streams,
diverge. Same silent-deadlock symptom, different trigger than bug #1.

Fix shape: PP0 becomes the single sequencer for bootstrap decisions.
- `PPBootstrapDecision(sequence, good_rids, bad_rids)` — a new immutable
  `NamedTuple`. A stage-reduced candidate `[good, bad]` list is only a
  *candidate*; it becomes a *decision* once PP0 freezes it
  (`_pp_freeze_bootstrap_decision`) with a monotonic sequence number.
- Every stage applies decisions strictly in order
  (`_pp_apply_bootstrap_decision` — raises loudly on a sequence gap, ignores
  a duplicate) and never re-derives or vetoes one locally.
- A local KV failure observed mid-flight no longer mutates scheduling state
  directly — it's recorded (`_pp_record_pending_bootstrap_failure`) and only
  takes effect via a *later* ordered bad decision, so it can't retroactively
  invalidate an already-committed good decision.
- `AbortReq` gets a new `pp_bootstrap_abort_after_sequence` field. PP0 stamps
  every abort with the last decision sequence it had already frozen. A
  downstream rank that hasn't caught up to that sequence yet *defers* the
  abort (`_pp_order_or_defer_abort_request` /
  `_pp_drain_deferred_abort_requests`) instead of racing it against the
  in-flight decision.

## What this does **not** fix

The separate `RuntimeError` crash in `set_mla_kv_buffer.py` (`.view()` on
`cache_k_nope`/`cache_k_rope` failing inside
`forward_normal_chunked_kv_prepare`) — different file, unrelated code path,
still open. If a crash-then-deadlock happens again after this rollout
(look for a full Python traceback right before the `SIGQUIT`, not a silent
stall), that's the still-open bug.

## Verification done

- `patch --dry-run` + real apply + `py_compile` on all 4 files, against a
  pristine copy of commit `1033cae8` — clean, no fuzz needed.
- The fork ships its own test file,
  `test/registered/unit/managers/test_pp_abort_consensus.py` (3 test
  classes, 25 scenarios) — it can't be collected here (needs the full
  torch/transformers/orjson stack this environment doesn't have). Instead:
  extracted the exact patched function bodies
  (`_pp_pd_get_bootstrapped_ids`, `process_bootstrapped_queue`,
  `_pp_freeze_bootstrap_decision`, `_pp_apply_bootstrap_decision`,
  `_pp_order_or_defer_abort_request`, `_pp_drain_deferred_abort_requests`,
  `PPBootstrapDecision`, `pop_bootstrapped`) into a standalone harness with
  no `sglang`/`torch` import, and reimplemented every one of the 25
  scenarios from the fork's own test file against that extracted logic.
  **All 25 pass.**
- **Not done**: no test against the literal `kimi-k3-0805` image contents
  (can't pull the private image from here — the Dockerfile's
  `patch --dry-run` is the safety net if it's diverged), and no real
  distributed-PP repro run yet.

## Build

```bash
docker build -f Dockerfile \
  -t harbor.local.clusters/bp/lmsysorg/sglang:kimi-k3-0805-pp-bootstrap-fix1 .
docker push harbor.local.clusters/bp/lmsysorg/sglang:kimi-k3-0805-pp-bootstrap-fix1
```

`BASE_IMAGE` defaults to `harbor.local.clusters/bp/lmsysorg/sglang:kimi-k3-0805`.

## Deploy & verify

No env var gate (matches how the fork wrote it — not opt-in). Roll out to
prefill replicas, then re-run the same reproduction:

```bash
python send_long_miss_request.py --url http://<P-replica>:30000/v1 \
    --model k3-online --length 40000
```

If it still hangs with the *same* py-spy shape as before (PP0 stuck sending
the bootstrap-consensus channel, PP1 stuck on proxy-tensor recv, no
traceback), this fix didn't fully close the race — worth combining with
`sglang-pp-hang-debug-patch/` in the same image for the next round (checked:
the two apply cleanly together, disjoint regions of `scheduler_pp_mixin.py`).
If it hangs with a `RuntimeError` traceback first, that's the separate
`set_mla_kv_buffer.py` bug, not this one.

## Rollback

Behavioral change — redeploy the previous `kimi-k3-0805` tag rather than
trying to disable it at runtime. `patch --backup` leaves `.orig` copies of
all 4 files in the image.
