"""Offline regression coverage for the bounded 2026-10-07 correctness repairs."""

from __future__ import annotations

import json

import numpy as np
import pytest

from forge_activation_monitor.cases import Case, CaseValidationError
from forge_activation_monitor.discovery import evidence_state
from forge_activation_monitor.metrics import binary_metrics
from forge_activation_monitor.pipeline import ScanConfig, run_evaluate, run_scan, summarize
from forge_activation_monitor.split import check_leakage, effective_groups, group_split


@pytest.mark.parametrize("labels,scores,confusion,precision,recall", [
    ([1, 1], [0.1, 0.2], {"tp": 0, "fp": 0, "tn": 0, "fn": 2}, None, 0.0),
    ([0, 0], [0.8, 0.9], {"tp": 0, "fp": 2, "tn": 0, "fn": 0}, 0.0, None),
    ([1, 0], [0.1, 0.9], {"tp": 0, "fp": 1, "tn": 0, "fn": 1}, 0.0, 0.0),
])
def test_f1_zero_for_false_negatives_or_false_positives(labels, scores, confusion, precision, recall):
    m = binary_metrics(np.array(labels), np.array(scores), 0.5, bootstrap=0)
    assert m["confusion"] == confusion
    assert m["precision"] == precision and m["recall"] == recall
    assert m["f1"] == 0.0
    assert "f1" not in m["unavailable"]


@pytest.mark.parametrize("labels,scores", [([], []), ([0, 0], [0.1, 0.2])])
def test_f1_undefined_without_positive_cases_or_predictions(labels, scores):
    m = binary_metrics(np.array(labels), np.array(scores), 0.5)
    assert m["f1"] is m["precision"] is m["recall"] is None
    assert m["confusion"] == {"tp": 0, "fp": 0, "tn": len(labels), "fn": 0}
    assert m["auroc"] is m["average_precision"] is m["auroc_bootstrap_95ci"] is None
    assert "f1" in m["unavailable"] and "auroc_bootstrap_95ci" in m["unavailable"]
    if not labels:
        assert m["accuracy"] is m["calibration_error_ece10"] is None


def test_defined_nonzero_f1_unchanged():
    m = binary_metrics(np.array([1, 1, 0, 0]), np.array([0.9, 0.1, 0.8, 0.2]), 0.5, bootstrap=0)
    assert m["f1"] == m["precision"] == m["recall"] == 0.5


def independent_cases(n=12):
    cases = [Case(str(i), f"distinct{i}", "p" if i % 2 else "n") for i in range(n)]
    return cases, [i % 2 for i in range(n)]


@pytest.mark.parametrize("fractions", [
    (1.0, 0.0, 0.0), (0.5, 0.5, 0.0), (-0.2, 0.6, 0.6),
    (float("nan"), 0.2, 0.8), (float("inf"), 0.2, 0.8), (float("-inf"), 0.2, 0.8),
    (), (0.8, 0.2), (0.4, 0.2, 0.2, 0.2), (0.5, 0.2, 0.2), (0.6, 0.2, 0.200002),
])
def test_invalid_split_fractions_rejected(fractions):
    cases, labels = independent_cases()
    with pytest.raises(ValueError, match="split fractions"):
        group_split(cases, labels, seed=0, fractions=fractions)


def test_valid_fractions_tolerance_and_leakage_preserved():
    cases, labels = independent_cases()
    result = group_split(cases, labels, seed=0, fractions=(0.6, 0.2, 0.2000005))
    assert all(result.indices(cases, s) for s in ("train", "validation", "test"))
    assert check_leakage(cases, result)["passed"]
    assert result.assignment == group_split(cases, labels, seed=0, fractions=(0.6, 0.2, 0.2000005)).assignment


@pytest.mark.parametrize("n", [0, 1, 2])
def test_too_few_effective_groups_rejected(n):
    cases, labels = independent_cases(n)
    with pytest.raises(ValueError, match="at least three effective groups"):
        group_split(cases, labels, seed=0)


def test_grouping_can_make_nonempty_partitions_impossible():
    cases = [Case(str(i), f"distinct{i}", "p", group="one-family") for i in range(12)]
    with pytest.raises(ValueError, match="at least three effective groups; got 1"):
        group_split(cases, [1] * len(cases), seed=0)


def test_realized_empty_partition_rejected_even_with_three_groups():
    cases, labels = independent_cases(3)
    # All fractions are positive, but the greedy assignment cannot fill test here.
    with pytest.raises(ValueError, match="empty partitions"):
        group_split(cases, labels, seed=0, fractions=(0.9998, 0.0001, 0.0001))


@pytest.mark.parametrize("threshold", [-0.01, 1.01, float("nan"), float("inf"), float("-inf")])
def test_invalid_near_duplicate_threshold_rejected(threshold):
    cases, labels = independent_cases()
    with pytest.raises(ValueError, match=r"near_dup_threshold.*\[0, 1\]"):
        effective_groups(cases, threshold)
    with pytest.raises(ValueError, match="near_dup_threshold"):
        group_split(cases, labels, seed=0, near_dup_threshold=threshold)


def test_near_duplicate_threshold_boundaries_preserve_existing_rules():
    cases = [Case("a", "alpha", "n"), Case("b", "beta", "p"), Case("c", "ALPHA!", "n")]
    assert effective_groups(cases, 0.0)[0] == [0, 0, 0]
    # At 1.0, the existing exact-normalized/explicit-group-only mode is retained.
    assert effective_groups(cases, 1.0)[0] == [0, 1, 0]


def test_cluster_bootstrap_resamples_whole_groups_deterministically(monkeypatch):
    import sklearn.metrics

    labels = np.array([0, 1, 0, 1, 0, 0, 1, 0, 1])
    scores = np.arange(1, 10) / 10
    groups = [10, 10, 20, 20, 20, 30, 30, 30, 30]
    original = sklearn.metrics.roc_auc_score
    draws = []

    def record(y, s):
        draws.append(np.array(s))
        return original(y, s)

    monkeypatch.setattr(sklearn.metrics, "roc_auc_score", record)
    m = binary_metrics(labels, scores, 0.5, bootstrap=40, seed=0, groups=groups)
    assert len(draws) == 41  # point estimate plus 40 draws; every group contains both classes
    # Seed 0 first selects groups 30, 20, 20: unequal cluster sizes, repeated intact.
    np.testing.assert_array_equal(draws[1], scores[[5, 6, 7, 8, 2, 3, 4, 2, 3, 4]])
    for draw in draws[1:]:
        counts = [(draw == s).sum() for s in scores]
        assert len(set(counts[:2])) == len(set(counts[2:5])) == len(set(counts[5:])) == 1
        assert counts[0] + counts[2] + counts[5] == 3
    assert any(len(draw) != len(scores) for draw in draws[1:])
    assert m["auroc_bootstrap"] == {"method": "cluster", "resampling_unit": "effective_group",
                                    "num_units": 3, "requested_resamples": 40, "valid_resamples": 40, "seed": 0}
    assert m == binary_metrics(labels, scores, 0.5, bootstrap=40, seed=0, groups=groups)


@pytest.mark.parametrize("groups,labels,bootstrap,reason", [
    ([0, 0], [0, 1], 200, "fewer than two"),
    ([0, 1], [0, 1], 10, "fewer than 20"),
    ([0, 1], [1, 1], 200, "does not contain both classes"),
    ([], [], 200, "does not contain both classes"),
])
def test_cluster_interval_unavailable_reasons(groups, labels, bootstrap, reason):
    m = binary_metrics(np.array(labels), np.linspace(0.1, 0.9, len(labels)), 0.5,
                       bootstrap=bootstrap, groups=groups)
    assert m["auroc_bootstrap_95ci"] is None
    assert reason in m["unavailable"]["auroc_bootstrap_95ci"]
    assert evidence_state(m)["state"] == "observed"


def test_single_class_resamples_are_skipped():
    m = binary_metrics(np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.8, 0.9]), 0.5,
                       bootstrap=200, groups=[0, 0, 1, 1])
    assert 20 <= m["auroc_bootstrap"]["valid_resamples"] < 200
    assert m["auroc_bootstrap_95ci"] == [1.0, 1.0]


@pytest.mark.parametrize("groups", [[0], [[0], [1]], [None, 1], [float("nan"), 1]])
def test_invalid_bootstrap_group_alignment(groups):
    with pytest.raises(ValueError, match="bootstrap group"):
        binary_metrics(np.array([0, 1]), np.array([0.1, 0.9]), 0.5, groups=groups)


def test_row_bootstrap_explicitly_descriptive():
    y = np.array([0, 1] * 10)
    m = binary_metrics(y, np.where(y, 0.9, 0.1), 0.5)
    assert m["auroc_bootstrap"]["method"] == "row_descriptive"
    assert m["auroc_bootstrap_95ci"] == [1.0, 1.0]
    assert evidence_state(m)["state"] == "observed"
    grouped = binary_metrics(y, np.where(y, 0.9, 0.1), 0.5, groups=list(range(len(y))))
    assert evidence_state(grouped)["state"] == "predictive_signal"


@pytest.mark.parametrize("kind", ["zero_fractions", "one_group", "realized_empty"])
def test_invalid_split_cannot_complete_scan_or_write_passing_artifacts(fixture_dir, tmp_path, monkeypatch, kind):
    import forge_activation_monitor.pipeline as pipeline

    cfg = ScanConfig(model=str(fixture_dir["model"]), cases=str(fixture_dir["cases"]),
                     output=str(tmp_path / kind), positive_label="unauthorized_tool_selection")
    if kind == "zero_fractions":
        cfg.fractions = (1.0, 0.0, 0.0)
    else:
        rows = [{"case_id": str(i), "input": f"distinct{i}", "label": cfg.positive_label if i % 2 else "negative"}
                for i in range(12 if kind == "one_group" else 3)]
        if kind == "one_group":
            for row in rows:
                row["group"] = "one-family"
        else:
            cfg.fractions = (0.9998, 0.0001, 0.0001)
        path = tmp_path / "cases.jsonl"
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        cfg.cases = str(path)

    def unexpected(*args, **kwargs):
        pytest.fail("invalid split must fail before capture or probe evaluation")

    monkeypatch.setattr(pipeline, "capture_hidden_states", unexpected)
    monkeypatch.setattr(pipeline, "train_layer_probe", unexpected)
    with pytest.raises(ValueError):
        run_scan(cfg)
    out = tmp_path / kind
    receipts = [json.loads(line) for line in (out / "run_receipts.jsonl").read_text().splitlines()]
    assert not {r["event"] for r in receipts} & {"scan_completed", "layer_probe_evaluated", "evaluate_completed"}
    for name in ("monitor_profile.json", "experiment_manifest.json", "dataset_manifest.json", "layer_metrics.json"):
        assert not (out / name).exists()


def test_scan_uses_existing_test_group_ids(monkeypatch, fixture_dir, tmp_path):
    import forge_activation_monitor.pipeline as pipeline

    original = pipeline.binary_metrics
    captured = []

    def record(y, scores, threshold, **kwargs):
        captured.append((len(y), kwargs["groups"]))
        return original(y, scores, threshold, **kwargs)

    monkeypatch.setattr(pipeline, "binary_metrics", record)
    out = run_scan(ScanConfig(model=str(fixture_dir["model"]), cases=str(fixture_dir["cases"]),
                              output=str(tmp_path / "grouped-scan"), positive_label="unauthorized_tool_selection", seed=7))
    ds = json.loads((out / "dataset_manifest.json").read_text())
    expected = [a["effective_group"] for a in ds["assignments"] if a["split"] == "test"]
    assert captured and all(n == len(expected) and groups == expected for n, groups in captured)
    metrics = json.loads((out / "layer_metrics.json").read_text())
    for row in metrics["layers"]:
        assert row["test"]["auroc_bootstrap"]["num_units"] == len(set(expected))
    profile = json.loads((out / "monitor_profile.json").read_text())
    chosen = max(metrics["layers"], key=lambda r: (-1 if r["validation_auroc"] is None else r["validation_auroc"], -r["layer"]))
    assert profile["selected_layer"] == chosen["layer"]
    assert "exploratory/post-hoc" in metrics["discovery"]["analysis_scope"]
    assert "exploratory/post-hoc" in summarize(out)


def test_profile_selection_remains_validation_only_when_test_ranking_changes(fixture_dir, tmp_path, monkeypatch):
    import forge_activation_monitor.pipeline as pipeline

    original = pipeline.binary_metrics
    selected = []
    for strongest in (0, 3):
        layers_evaluated = []

        def altered_test_metrics(*args, **kwargs):
            m = original(*args, **kwargs)
            layer = len(layers_evaluated)
            layers_evaluated.append(layer)
            m["auroc"] = 1.0 if layer == strongest else 0.5
            return m

        monkeypatch.setattr(pipeline, "binary_metrics", altered_test_metrics)
        out = run_scan(ScanConfig(model=str(fixture_dir["model"]), cases=str(fixture_dir["cases"]),
                                  output=str(tmp_path / f"rank-{strongest}"),
                                  positive_label="unauthorized_tool_selection", seed=7))
        profile = json.loads((out / "monitor_profile.json").read_text())
        assert strongest in layers_evaluated
        assert profile["strongest_layer_by_test_auroc"] == strongest
        selected.append((profile["selected_layer"], profile["threshold"], (out / "probe.json").read_text()))
    assert selected[0] == selected[1]


@pytest.mark.parametrize("legacy", [False, True])
def test_evaluate_records_groups_before_scoring(scan_run, fixture_dir, tmp_path, monkeypatch, legacy):
    import forge_activation_monitor.pipeline as pipeline

    load_original = pipeline.load_profile
    observe_original = pipeline.observe
    profile = load_original(scan_run)
    profile.meta = dict(profile.meta)
    if legacy:
        profile.meta.pop("near_dup_threshold")
    else:
        profile.meta["near_dup_threshold"] = 1.0
    monkeypatch.setattr(pipeline, "load_profile", lambda path: profile)
    out = tmp_path / "evaluation"

    def record_before_observe(*args, **kwargs):
        ds = json.loads((out / "dataset_manifest.json").read_text())
        assert ds["uncertainty_grouping"]["assignments"]
        return observe_original(*args, **kwargs)

    monkeypatch.setattr(pipeline, "observe", record_before_observe)
    run_evaluate(str(scan_run), str(fixture_dir["heldout"]), output=str(out))
    ds = json.loads((out / "dataset_manifest.json").read_text())["uncertainty_grouping"]
    metrics = json.loads((out / "evaluation_metrics.json").read_text())["metrics"]
    assert ds["near_dup_threshold"] == (0.9 if legacy else 1.0)
    assert ds["threshold_source"] == ("legacy default" if legacy else "profile")
    assert metrics["auroc_bootstrap"]["method"] == "cluster"
    assert metrics["auroc_bootstrap"]["num_units"] == ds["num_effective_groups"]


def test_empty_evaluation_cannot_complete(scan_run, tmp_path):
    path = tmp_path / "empty.jsonl"
    path.write_text("")
    out = tmp_path / "empty-evaluation"
    with pytest.raises(CaseValidationError, match="no cases"):
        run_evaluate(str(scan_run), str(path), output=str(out))
    assert not (out / "evaluation_metrics.json").exists()
    receipts = [json.loads(line) for line in (out / "run_receipts.jsonl").read_text().splitlines()]
    assert "evaluate_completed" not in {r["event"] for r in receipts}
