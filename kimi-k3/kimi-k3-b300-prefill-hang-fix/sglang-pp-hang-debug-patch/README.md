# Kimi-K3 PD-disagg-prefill — PP ring send/recv hang debug instrumentation

Diagnostic-only patch. No behavior change when `SGLANG_DEBUG_PP_HANG` is unset
(default). Built to investigate the incidents in `kimi-K3/*挂死*`:

- `node-b300-008`: cache-flush race, a real `RuntimeError` killed PP1, ring
  deadlocked waiting on the dead rank.
- `node-b300-002` / `node-b300-003`: no cache flush, low traffic, one long
  (tens-of-thousands-token) chunked-prefill request, silent deadlock — no
  exception, only the 1h watchdog eventually caught it.

py-spy from both node-002/003 incidents shows the classic PP send/recv
mismatch: some ranks stuck in `gloo SendWork::wait` (`_pp_commit_comm_work`),
others in `RecvWork::wait` (`_pp_recv_proxy_tensors` /
`_pp_recv_pyobj_from_prev_stage`). `point_to_point_pyobj` matches send/recv
purely by call-site order (no tag) — so this is a call-count or gate-state
mismatch between adjacent ranks, not a real crash. Full analysis in the plan
file referenced in the Dockerfile.

## What's in the patch

- `python/sglang/srt/environ.py`: `SGLANG_DEBUG_PP_HANG` (bool, default off),
  `SGLANG_DEBUG_PP_HANG_DIR` (str, default `/tmp/sglang_pp_hang_debug`).
- `python/sglang/srt/managers/scheduler_pp_mixin.py`: resolves the flag once
  in `init_pp_loop_state` into a cached bool; 18 logging call sites across
  `event_loop_pp_disagg_prefill` and its helpers, covering every send/recv
  channel (req, bootstrap, transfer, consensus-bootstrapped, release, proxy
  tensors, output) plus chunked-prefill continuation state (`self.chunked_req`).

## Build

```bash
docker build \
  --build-arg BASE_IMAGE=<image your K3 P/D pods currently run> \
  -f Dockerfile -t harbor.local.clusters/bp/lmsysorg/sglang:<tag>-pp-hang-debug1 .
docker push harbor.local.clusters/bp/lmsysorg/sglang:<tag>-pp-hang-debug1
```

Find `<image your K3 P/D pods currently run>` from the live job/deployment
spec (same place the incident pod names like
`job-f86e4ba46ced-20260809212244-master-0` came from), or the NorthServe scene
yaml for this deployment. This repo has no committed Kimi-K3 base-image
reference (unlike `qwen3.5/`'s pinned `v0.5.12`), so it has to come from you.

## Deploy & reproduce

Roll this image out **to the prefill replicas only** (decode doesn't need
it), with one added env var:

```yaml
env:
  - name: SGLANG_DEBUG_PP_HANG
    value: "1"
```

Then fire `kimi-K3/send_long_miss_request.py` at one P replica. Logs land at
`/tmp/sglang_pp_hang_debug/pp_hang.pp<N>.tp<M>.pid<P>.log` inside that pod,
one file per PP rank, line-buffered (flushed immediately — safe to `tar`/copy
out while the process is still hung, no need to wait for the watchdog):

```bash
kubectl cp <p-pod>:/tmp/sglang_pp_hang_debug ./pp_hang_logs
```

## First things to check once you have the logs

```bash
# where did each rank's log stream actually stop
tail -20 pp_hang_logs/pp_hang.pp*.tp0.*.log

# per-rank, per-event call counts -- a rank whose count for one event
# differs from its ring neighbors is the divergence point
for f in pp_hang_logs/pp_hang.pp*.tp0.*.log; do
  for ev in REQ_RECV BOOT_SRC XFER_SRC SEND_BLOCK CBOOT_SEND CBOOT_RECV \
            CREL_SEND CREL_RECV PROXY_RECV OUTPUT_SEND OUTPUT_RECV; do
    echo "$f $ev $(grep -c " $ev " "$f")"
  done
done | sort -k2,2 -k1,1

# diff the CBOOT_RECV/CREL_RECV gate decisions between two adjacent ranks
grep ' CBOOT_RECV ' pp_hang_logs/pp_hang.pp0.tp0.*.log | cut -d' ' -f2- > /tmp/r0.txt
grep ' CBOOT_RECV ' pp_hang_logs/pp_hang.pp1.tp0.*.log | cut -d' ' -f2- > /tmp/r1.txt
diff /tmp/r0.txt /tmp/r1.txt
```

Send the resulting log tarball back for the next step (locating the exact
divergence, then designing the actual fix -- not done in this patch).

## Rollback

Purely additive patch (no existing line removed/changed), `.orig` backups are
left in the image by `patch --backup`. Leaving `SGLANG_DEBUG_PP_HANG` unset is
functionally identical to the unpatched image -- no separate rollback image
should be needed, just don't set the env var (or redeploy the previous tag).
