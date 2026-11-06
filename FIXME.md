# FIXME — correctness issues to address

**Prepared:** 2026-10-07  
**Purpose:** bounded repair handoff for Astra. This is a code-correction request, not approval to expand the project into Stage E or change its architecture.

## Current status

The existing suite passed **154 tests** during the review on 2026-10-07. That verifies the currently covered paths, but the suite missed the concrete edge cases below. No files were changed as part of that review. The fixes should be small, covered by regression tests, and preserve the current interfaces unless a compatibility change is necessary and clearly explained.

## 1. F1 must be zero when precision or recall is zero

**Location:** `src/forge_activation_monitor/metrics.py`, around line 52.

The F1 calculation currently treats a zero precision or recall value as if the metric were unavailable. For example, with labels `[1, 1]`, scores `[0.1, 0.2]`, and threshold `0.5`, the measured recall is `0`, there are two false negatives, but F1 is returned as `None`. Given defined labels and predictions, F1 is a valid numeric zero in this case.

**Requested correction:** distinguish missing/undefined input from a valid zero metric. Return F1 `0.0` when precision and recall are defined but their sum is zero. Preserve `None` only for genuinely unavailable/undefined cases according to the existing API contract.

**Acceptance criteria:**

- Add regression coverage for zero recall, zero precision, and both zero.
- Check the resulting confusion counts and ensure F1 is `0.0`, not `None`.
- Keep existing behavior for genuinely empty or unavailable metric inputs, with tests documenting that behavior.

## 2. Reject invalid or empty train/validation/test splits

**Location:** `src/forge_activation_monitor/split.py`, around lines 74–80.

The split validation accepts fractions `(1.0, 0.0, 0.0)`. The resulting split puts every case in training and leaves validation and test empty, yet the leakage check can still pass. A completed run under that configuration has no held-out evidence and must not look like a valid evaluation.

**Requested correction:** validate the split-fraction shape and values before assigning groups. Require exactly three finite, strictly positive fractions whose sum meets the intended existing tolerance. Also ensure the realized split has the required non-empty partitions; if the dataset is too small or grouping makes that impossible, fail clearly instead of reporting a successful evaluation.

**Acceptance criteria:**

- Reject `(1.0, 0.0, 0.0)` and other zero/negative, non-finite, wrong-length, or non-normalized fractions with a clear error.
- Add a regression test proving an empty validation/test partition cannot produce a successful scan/evaluation or a passing evaluation receipt.
- Preserve valid existing split behavior and leakage checks.

## 3. Keep uncertainty estimates aligned with grouped data

**Locations:** `src/forge_activation_monitor/metrics.py` (bootstrap implementation) and its call sites in `src/forge_activation_monitor/pipeline.py`.

The splitter deliberately groups related and near-duplicate cases to reduce leakage, but the metric bootstrap samples individual rows. Rows within a group may be correlated, so row-level resampling can understate uncertainty. This is a methodological limitation rather than a claim that every current interval is numerically wrong.

**Requested correction:** inspect how group identifiers are available at metric computation. Prefer a group/cluster bootstrap that resamples independent groups and includes all rows in each selected group. If that cannot be implemented without changing the report contract, clearly mark the current interval as row-bootstrap/descriptive and avoid presenting it as group-independent uncertainty. Do not silently infer group IDs after the split.

**Acceptance criteria:**

- Add deterministic tests showing the resampling unit is the independent group when group bootstrap is implemented.
- Document behavior for too few groups and undefined metrics.
- Keep train/validation/test separation intact; never use test results to select a saved operational profile.

## Additional validation check

Review `near_dup_threshold` validation in `src/forge_activation_monitor/split.py`. It should be finite and within the documented Jaccard range `[0, 1]`; otherwise values above 1 can disable matching and values below 0 can merge unrelated non-empty cases. Add boundary and invalid-value tests if this is not already covered.

## Exploratory test-set comparison caveat

The “strongest layer” discovery/report path compares layers using test-set AUROC (`pipeline.py` calls discovery after test evaluation). Treat this as exploratory/post-hoc reporting, not confirmatory evidence or an unbiased estimate for a selected layer. The saved operational profile should continue to be selected using validation data only. Do not move layer selection onto the test set or tune thresholds against it.

## Scope and handoff rules

- Make only the fixes above and narrowly necessary supporting changes; do not refactor unrelated code or add provider adapters, enforcement, causal claims, or Stage E features.
- Add focused regression tests, then run the full existing suite in the project environment and report the exact command and result.
- Report changed files, behavior before/after, any compatibility impact, and any issue that remains unresolved.
- Do not use real provider credentials, make provider calls, download model weights, or test against external targets for these fixes.
- If the intended metric/split contract is ambiguous, document the ambiguity and ask Rick before changing public behavior.
