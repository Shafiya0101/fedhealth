"""Neural-network model for tabular risk prediction."""

from __future__ import annotations

import torch.nn as nn
import torch.nn.functional as F


class Net(nn.Module):
    """A small MLP risk classifier for tabular clinical features.

    Mirrors the role of the CNN in the original federated-learning example,
    but is sized for low-dimensional tabular data instead of images.
    """

    def __init__(self, n_features: int = 9, n_classes: int = 2):
        super().__init__()
        self.fc1 = nn.Linear(n_features, 32)
        self.fc2 = nn.Linear(32, 16)
        self.fc3 = nn.Linear(16, n_classes)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return F.log_softmax(self.fc3(x), dim=1)
