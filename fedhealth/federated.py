"""Federated-learning primitives and experiment drivers.

Keeps the same conceptual API as the original example
(``client_update`` / ``server_aggregate`` / ``evaluate``) and adds
size-weighted FedAvg plus convenient drivers for running experiments.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
from sklearn.metrics import accuracy_score, roc_auc_score

from .model import Net

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# --------------------------------------------------------------------------- #
# Core federated primitives
# --------------------------------------------------------------------------- #
def make_loader(X: np.ndarray, y: np.ndarray, batch_size: int = 32, shuffle: bool = True):
    """Wrap arrays in a PyTorch DataLoader."""
    ds = torch.utils.data.TensorDataset(torch.tensor(X), torch.tensor(y))
    return torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=shuffle)


def client_update(client_model, optimizer, train_loader, epochs: int = 5) -> float:
    """Train one hospital's model locally on its own data. Returns final loss."""
    client_model.train()
    loss = torch.tensor(0.0)
    for _ in range(epochs):
        for data, target in train_loader:
            data, target = data.to(DEVICE), target.to(DEVICE)
            optimizer.zero_grad()
            loss = F.nll_loss(client_model(data), target)
            loss.backward()
            optimizer.step()
    return float(loss.item())


def server_aggregate(global_model, client_models, weights=None) -> None:
    """Federated averaging of client parameters into the global model.

    ``weights`` lets larger hospitals contribute proportionally more (the
    standard FedAvg formulation). If ``None``, a simple mean is used.
    """
    global_dict = global_model.state_dict()
    n = len(client_models)
    if weights is None:
        weights = [1.0 / n] * n

    for k in global_dict.keys():
        global_dict[k] = sum(
            weights[i] * client_models[i].state_dict()[k] for i in range(n)
        )
    global_model.load_state_dict(global_dict)

    # Broadcast the updated global weights back to every client.
    for m in client_models:
        m.load_state_dict(global_model.state_dict())


def evaluate(model, X: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Evaluate a model. Returns ``(accuracy, roc_auc)``."""
    model.eval()
    with torch.no_grad():
        out = model(torch.tensor(X).to(DEVICE))
        prob = out.exp()[:, 1].cpu().numpy()
        pred = out.argmax(1).cpu().numpy()
    return float(accuracy_score(y, pred)), float(roc_auc_score(y, prob))


# --------------------------------------------------------------------------- #
# Data partitioning across hospitals
# --------------------------------------------------------------------------- #
def split_iid(X, y, k: int, seed: int = 42):
    """Independent & Identically Distributed split: every hospital is representative."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(X))
    return [(X[p], y[p]) for p in np.array_split(idx, k)]


def split_noniid(X, y, k: int):
    """Non-IID split with heavy label skew (sort by label, then chunk)."""
    order = np.argsort(y)
    return [(X[p], y[p]) for p in np.array_split(order, k)]


# --------------------------------------------------------------------------- #
# Experiment drivers
# --------------------------------------------------------------------------- #
@dataclass
class FLConfig:
    rounds: int = 15
    local_epochs: int = 3
    lr: float = 0.01
    batch_size: int = 32
    weighted: bool = True
    seed: int = 42


@dataclass
class FLResult:
    history: list[tuple[float, float]] = field(default_factory=list)  # per-round (acc, auc)
    hospital_sizes: list[int] = field(default_factory=list)
    hospital_pos_rates: list[float] = field(default_factory=list)

    @property
    def final_acc(self) -> float:
        return self.history[-1][0]

    @property
    def final_auc(self) -> float:
        return self.history[-1][1]


def run_local(X_tr, y_tr, X_te, y_te, epochs: int = 45, lr: float = 0.01,
              batch_size: int = 32, seed: int = 42) -> tuple[float, float]:
    """Train a single model on one hospital's data only (the baseline)."""
    torch.manual_seed(seed)
    model = Net(n_features=X_tr.shape[1]).to(DEVICE)
    opt = optim.Adam(model.parameters(), lr=lr)
    client_update(model, opt, make_loader(X_tr, y_tr, batch_size), epochs)
    return evaluate(model, X_te, y_te)


def run_federated(parts, X_te, y_te, config: FLConfig | None = None,
                  progress=None) -> FLResult:
    """Run full federated training over ``parts`` (list of (X, y) per hospital).

    ``progress`` is an optional callable ``(round_idx, n_rounds, acc, auc)`` for
    UIs that want to show live progress.
    """
    config = config or FLConfig()
    torch.manual_seed(config.seed)

    n_features = parts[0][0].shape[1]
    global_model = Net(n_features=n_features).to(DEVICE)
    client_models = [Net(n_features=n_features).to(DEVICE) for _ in parts]
    for m in client_models:
        m.load_state_dict(global_model.state_dict())

    opts = [optim.Adam(m.parameters(), lr=config.lr) for m in client_models]
    loaders = [make_loader(Xa, ya, config.batch_size) for Xa, ya in parts]

    sizes = [len(ya) for _, ya in parts]
    weights = [s / sum(sizes) for s in sizes] if config.weighted else None

    result = FLResult(
        hospital_sizes=sizes,
        hospital_pos_rates=[round(float(ya.mean()), 3) for _, ya in parts],
    )

    for r in range(config.rounds):
        for i, m in enumerate(client_models):
            client_update(m, opts[i], loaders[i], config.local_epochs)
        server_aggregate(global_model, client_models, weights)
        acc, auc = evaluate(global_model, X_te, y_te)
        result.history.append((acc, auc))
        if progress is not None:
            progress(r + 1, config.rounds, acc, auc)

    return result
