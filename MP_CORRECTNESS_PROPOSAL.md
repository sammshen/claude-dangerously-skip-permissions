# MP Correctness: lm_eval doc_id 114 Failure Proposal

## Problem

The `k3-multiprocess-test` CI pipeline fails ~30% of the time at the lm_eval step. The test runs GSM8K (300 items, 50 concurrent) twice against a vLLM instance backed by LMCache MP and compares the sorted JSONL sample outputs byte-for-byte. In failing builds, exactly one sample — **doc_id 114** — differs between the cache-population run and the cache-hit run.

The model produces a correct, concise answer on the first run, but on the second run (with cached KV) it generates divergent text after giving the correct answer, causing the `flexible-extract` filter to pick up a wrong number from the rambling tail.

## Root Cause

The underlying bug is the **APC block overwrite race condition**: during LMCache retrieve, the server writes cached KV data to GPU blocks on its own CUDA stream while vLLM concurrently reads from the same APC-shared blocks on its compute stream. This was fixed in:

- **vLLM**: [vllm-project/vllm#35831](https://github.com/vllm-project/vllm/pull/35831) (merged March 7) — computes `skip_first_n_tokens` from APC overlap in `GetRetrieveMetadata`
- **LMCache**: [LMCache/LMCache#2671](https://github.com/LMCache/LMCache/pull/2671) (commit `38dddf92`, merged to `dev` March 5) — honors `skip_first_n_tokens` in `server.py:retrieve()` to skip writing APC-overlapping chunks

## Why CI Is Still Failing

The fix is on `dev` and works — `dev`-branch builds consistently pass. But **PR builds from forks still fail** because:

1. Buildkite checks out the **PR head commit** (the fork's branch), not a merge with `dev`
2. Fork authors who branched before March 5 — or haven't rebased since — don't have the LMCache-side fix
3. CI runs `uv pip install -e .` which installs LMCache from the fork's checkout, without `skip_first_n_tokens` support
4. The vLLM nightly wheel passes `skip_first_n_tokens` through `LoadStoreOp`, but the fork's LMCache code has a default of `0` and the server's `retrieve()` method doesn't have the skip logic at all — so the fix is dead

**Evidence**: Build #765 (failed, fork `deng451e:compatible_matrix`) has zero occurrences of `skip_first_n_tokens` in its logs. All `dev`-branch builds (#314–#395) since March 5 pass.

## Proposed Fix: Buildkite Merge-Before-Test

Configure the Buildkite pipeline to test the **merge of the PR branch with `dev`** rather than the raw PR head commit. This ensures every PR build inherits the fix (and all other `dev`-branch improvements) regardless of fork rebase state.

### Implementation

In `.buildkite/k3_tests/multiprocess/run.sh` (or `setup-env.sh`), add a pre-checkout merge step:

```bash
# Merge PR branch with dev before testing, so PRs inherit fixes
# that are on dev but not yet in the fork's branch.
if [[ "${BUILDKITE_PULL_REQUEST:-false}" != "false" ]]; then
    BASE="${BUILDKITE_PULL_REQUEST_BASE_BRANCH:-dev}"
    echo "--- :git: Merging with ${BASE} for testing"
    git fetch origin "${BASE}"
    git merge --no-edit "origin/${BASE}" || {
        echo "ERROR: PR branch conflicts with ${BASE}, cannot test"
        exit 1
    }
    # Reinstall LMCache from the merged tree
    uv pip install -e . --no-build-isolation
fi
```

Alternatively, configure the Buildkite GitHub integration to use GitHub's merge ref (`refs/pull/N/merge`) which is already maintained by GitHub for every PR.

### Tradeoffs

| Approach | Pros | Cons |
|----------|------|------|
| Merge in CI script | Simple, explicit, logged | Adds ~10s; merge conflicts fail the build |
| GitHub merge ref | Zero extra work; matches what GitHub tests | Requires Buildkite agent-stack config change; less visible |
| Require rebase before CI | No CI changes needed | Friction for contributors; doesn't prevent drift |

## Latent Issue: Second Race Window

Even with the current fix fully deployed, there is a **second race condition** that `skip_first_n_tokens` does not address:

1. Request A arrives. LMCache retrieves N chunks, writing to GPU blocks on LMCache's high-priority CUDA stream.
2. vLLM registers those blocks in APC at allocation time — **before the retrieve finishes writing**.
3. Request B arrives with the same prefix. vLLM's APC matches those blocks and schedules attention to read them on vLLM's compute stream.
4. Request B reads **partially-written data** because the retrieve is still in-flight on a different stream.

`skip_first_n_tokens` only protects against APC overlap that existed at the time the retrieve was **scheduled**. It does not protect against new APC sharing that forms after the retrieve is submitted but before it completes on the GPU.

### Why this hasn't manifested yet

With the current workload (300 GSM8K items, 50 concurrent), the retrieve completes fast enough that the timing window rarely opens. But with higher concurrency, longer prefixes, or slower GPU-to-CPU transfers, this race could resurface.

### Proposed mitigation

vLLM should not register blocks in APC until `get_finished()` reports the retrieve as complete. This is a vLLM-side change — the LMCache connector's `get_finished()` already returns the correct completion status. The APC registration needs to be deferred from allocation time to post-completion.

## Summary

| Item | Action | Owner |
|------|--------|-------|
| PR builds missing fix | Merge PR with `dev` in CI before testing | LMCache CI |
| Second race window | Defer APC registration until retrieve completion | vLLM connector |
| CI comparison fragility | Consider comparing `filtered_resps` instead of raw JSONL (lower priority — fix addresses root cause) | LMCache CI |
