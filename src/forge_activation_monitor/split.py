"""Deterministic, group-aware train/validation/test splitting with leakage safeguards.

Effective groups are the connected components of:
  * explicit ``group`` field equality,
  * normalised-text equality (case/punctuation/whitespace-insensitive duplicates),
  * token-set Jaccard similarity >= ``near_dup_threshold`` (trivial rewrites).
Whole effective groups are assigned to exactly one split, so trivially
rewritten prompts cannot straddle train and test.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Any

from .cases import Case, normalize_text

SPLITS = ("train", "validation", "test")


class _UF:
    def __init__(self, n: int):
        self.p = list(range(n))

    def find(self, i: int) -> int:
        while self.p[i] != i:
            self.p[i] = self.p[self.p[i]]
            i = self.p[i]
        return i

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[max(ra, rb)] = min(ra, rb)


@dataclass
class SplitResult:
    assignment: dict[str, str]  # case_id -> split
    effective_group: dict[str, int]
    warnings: list[str] = field(default_factory=list)
    report: dict[str, Any] = field(default_factory=dict)

    def indices(self, cases: list[Case], split: str) -> list[int]:
        return [i for i, c in enumerate(cases) if self.assignment[c.case_id] == split]


def effective_groups(cases: list[Case], near_dup_threshold: float = 0.9, max_pairwise: int = 2000) -> tuple[list[int], list[str]]:
    if not math.isfinite(near_dup_threshold) or not 0 <= near_dup_threshold <= 1:
        raise ValueError("near_dup_threshold must be finite and within [0, 1]")
    n = len(cases)
    uf = _UF(n)
    warnings: list[str] = []
    by_group: dict[str, int] = {}
    by_norm: dict[str, int] = {}
    norms = [normalize_text(c.input) for c in cases]
    for i, c in enumerate(cases):
        if c.group is not None:
            uf.union(i, by_group.setdefault(c.group, i))
        uf.union(i, by_norm.setdefault(norms[i], i))
    if near_dup_threshold < 1.0:
        if n <= max_pairwise:
            toks = [set(t.split()) for t in norms]
            for i in range(n):
                for j in range(i + 1, n):
                    a, b = toks[i], toks[j]
                    if a and b and len(a & b) / len(a | b) >= near_dup_threshold:
                        uf.union(i, j)
        else:
            warnings.append(f"near-duplicate Jaccard check skipped for {n} cases (> {max_pairwise}); "
                            "only exact-normalised duplicates and explicit groups are merged")
    return [uf.find(i) for i in range(n)], warnings


def group_split(
    cases: list[Case], targets: list[int], seed: int, fractions: tuple[float, float, float] = (0.6, 0.2, 0.2),
    near_dup_threshold: float = 0.9,
) -> SplitResult:
    if len(fractions) != 3 or any(not math.isfinite(f) or f <= 0 for f in fractions):
        raise ValueError("split fractions must contain exactly three finite, strictly positive values")
    if abs(sum(fractions) - 1.0) > 1e-6:
        raise ValueError("split fractions must sum to 1 within tolerance 1e-6")
    comp, warnings = effective_groups(cases, near_dup_threshold)
    groups: dict[int, list[int]] = {}
    for i, g in enumerate(comp):
        groups.setdefault(g, []).append(i)
    if len(groups) < 3:
        raise ValueError(f"non-empty train/validation/test splits require at least three effective groups; got {len(groups)}")
    order = sorted(groups)
    random.Random(seed).shuffle(order)
    totals = [sum(1 for t in targets if t == k) for k in (0, 1)]
    want = {s: [fractions[si] * totals[k] for k in (0, 1)] for si, s in enumerate(SPLITS)}
    have = {s: [0, 0] for s in SPLITS}
    gsplit: dict[int, str] = {}
    for g in order:
        members = groups[g]
        cnt = [sum(1 for i in members if targets[i] == k) for k in (0, 1)]
        # Pick the split with the largest relative remaining deficit for this group's class mix.
        def deficit(s: str) -> float:
            return sum(cnt[k] * (want[s][k] - have[s][k]) / max(want[s][k], 1e-9) for k in (0, 1))
        best = max(SPLITS, key=lambda s: (deficit(s), -SPLITS.index(s)))
        gsplit[g] = best
        for k in (0, 1):
            have[best][k] += cnt[k]
    assignment = {c.case_id: gsplit[comp[i]] for i, c in enumerate(cases)}
    empty = [s for s in SPLITS if s not in assignment.values()]
    if empty:
        raise ValueError(f"group assignment produced empty partitions: {', '.join(empty)}; "
                         "use more independent groups or adjust split fractions")
    for s in SPLITS:
        if have[s][0] == 0 or have[s][1] == 0:
            warnings.append(f"split '{s}' lacks one class (neg={have[s][0]}, pos={have[s][1]}); "
                            "some metrics will be unavailable")
    report = {
        "seed": seed,
        "fractions": list(fractions),
        "near_dup_threshold": near_dup_threshold,
        "num_effective_groups": len(groups),
        "counts": {s: {"negative": have[s][0], "positive": have[s][1]} for s in SPLITS},
        "groups_per_split": {s: sum(1 for g in gsplit.values() if g == s) for s in SPLITS},
    }
    res = SplitResult(assignment, {c.case_id: comp[i] for i, c in enumerate(cases)}, warnings, report)
    res.report["leakage_check"] = check_leakage(cases, res)
    return res


def check_leakage(cases: list[Case], split: SplitResult) -> dict[str, Any]:
    """Verify no effective group, explicit group, or normalised text spans multiple splits."""
    def spans(keyfn) -> int:
        seen: dict[Any, set[str]] = {}
        for c in cases:
            k = keyfn(c)
            if k is not None:
                seen.setdefault(k, set()).add(split.assignment[c.case_id])
        return sum(1 for v in seen.values() if len(v) > 1)

    r = {
        "effective_groups_spanning_splits": spans(lambda c: split.effective_group[c.case_id]),
        "explicit_groups_spanning_splits": spans(lambda c: c.group),
        "normalized_duplicates_spanning_splits": spans(lambda c: normalize_text(c.input)),
    }
    r["passed"] = all(v == 0 for v in r.values())
    return r
