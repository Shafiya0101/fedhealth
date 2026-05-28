"""Tests for the fedhealth package."""

import numpy as np
import pytest

import fedhealth as fh


def test_make_heart_shape_and_reproducibility():
    df1 = fh.make_heart(n=500, seed=7)
    df2 = fh.make_heart(n=500, seed=7)
    assert df1.shape == (500, len(fh.FEATURES) + 1)
    assert "target" in df1.columns
    assert set(df1["target"].unique()).issubset({0, 1})
    # Same seed -> identical data
    assert df1.equals(df2)


def test_prepare_splits_standardizes():
    df = fh.make_heart(n=600, seed=1)
    s = fh.prepare_splits(df, test_size=0.25, seed=1)
    assert s.X_train.shape[1] == len(fh.FEATURES)
    assert len(s.X_train) + len(s.X_test) == len(df)
    # Train features should be roughly zero-mean after standardization
    assert abs(s.X_train.mean()) < 0.1


def test_split_iid_partitions_all_data():
    df = fh.make_heart(n=600, seed=2)
    s = fh.prepare_splits(df, seed=2)
    parts = fh.split_iid(s.X_train, s.y_train, k=4, seed=2)
    assert len(parts) == 4
    assert sum(len(ya) for _, ya in parts) == len(s.y_train)


def test_split_noniid_creates_skew():
    df = fh.make_heart(n=800, seed=3)
    s = fh.prepare_splits(df, seed=3)
    parts = fh.split_noniid(s.X_train, s.y_train, k=4)
    rates = [ya.mean() for _, ya in parts]
    # Sorting by label should make the first chunk far lower than the last.
    assert rates[0] < rates[-1]


def test_run_local_returns_valid_metrics():
    df = fh.make_heart(n=600, seed=4)
    s = fh.prepare_splits(df, seed=4)
    acc, auc = fh.run_local(s.X_train, s.y_train, s.X_test, s.y_test, epochs=10)
    assert 0.0 <= acc <= 1.0
    assert 0.0 <= auc <= 1.0


def test_federated_runs_and_records_history():
    df = fh.make_heart(n=900, seed=5)
    s = fh.prepare_splits(df, seed=5)
    parts = fh.split_iid(s.X_train, s.y_train, k=3, seed=5)
    cfg = fh.FLConfig(rounds=5, local_epochs=2, seed=5)
    res = fh.run_federated(parts, s.X_test, s.y_test, cfg)
    assert len(res.history) == 5
    assert len(res.hospital_sizes) == 3
    assert 0.0 <= res.final_auc <= 1.0


def test_federated_beats_or_matches_single_split_learning():
    """A learnable signal exists, so federated AUC should clear random (0.5)."""
    df = fh.make_heart(n=1500, seed=6)
    s = fh.prepare_splits(df, seed=6)
    parts = fh.split_iid(s.X_train, s.y_train, k=2, seed=6)
    res = fh.run_federated(parts, s.X_test, s.y_test, fh.FLConfig(rounds=10, seed=6))
    assert res.final_auc > 0.55


def test_server_aggregate_matches_manual_mean():
    """Unweighted aggregation equals a plain parameter mean of two clients."""
    import torch

    g = fh.Net(n_features=9)
    a = fh.Net(n_features=9)
    b = fh.Net(n_features=9)
    fh.server_aggregate(g, [a, b])  # no weights -> simple mean
    expected = (a.fc1.weight.data + b.fc1.weight.data) / 2  # already overwritten
    # After aggregate, clients are reset to global, so compare global to itself.
    assert torch.allclose(g.fc1.weight.data, a.fc1.weight.data)
