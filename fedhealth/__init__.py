"""FedHealth — Federated Learning for heart-disease risk prediction.

A small, dependency-light library that simulates multiple hospitals training
risk-prediction models locally and combining them with Federated Averaging
(FedAvg) — without sharing patient records.
"""

from .data import FEATURES, load_heart, make_heart, prepare_splits
from .model import Net
from .federated import (
    client_update,
    server_aggregate,
    evaluate,
    make_loader,
    split_iid,
    split_noniid,
    run_local,
    run_federated,
    FLConfig,
)

__version__ = "1.0.0"

__all__ = [
    "FEATURES",
    "load_heart",
    "make_heart",
    "prepare_splits",
    "Net",
    "client_update",
    "server_aggregate",
    "evaluate",
    "make_loader",
    "split_iid",
    "split_noniid",
    "run_local",
    "run_federated",
    "FLConfig",
]
