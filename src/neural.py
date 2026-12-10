"""Compact neural baselines on the same sparse text and numeric features."""

import copy

import numpy as np
import torch
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler
from torch import nn

BATCH_SIZE = 256
SEEDS = (0, 1, 2)


class SparseMLP(nn.Module):
    """A weighted embedding sum is a dense projection of sparse TF-IDF."""

    def __init__(self, vocabulary, numeric_features=0):
        super().__init__()
        self.words = nn.EmbeddingBag(vocabulary, 32, mode="sum", include_last_offset=True)
        self.classifier = nn.Sequential(nn.Linear(32 + numeric_features, 32), nn.ReLU(),
                                        nn.Dropout(0.2), nn.Linear(32, 1))

    def forward(self, indices, offsets, weights, numeric):
        hidden = self.words(indices, offsets, per_sample_weights=weights)
        return self.classifier(torch.cat((hidden, numeric), dim=1)).squeeze(1)


def _batch(matrix, numeric, rows):
    features = matrix[rows]
    return (
        torch.as_tensor(features.indices, dtype=torch.long),
        torch.as_tensor(features.indptr, dtype=torch.long),
        torch.as_tensor(features.data, dtype=torch.float32),
        torch.from_numpy(numeric[rows]),
    )


def _predict(model, matrix, numeric):
    model.eval()
    with torch.inference_mode():
        return np.concatenate([
            model(*_batch(matrix, numeric, slice(i, i + BATCH_SIZE))).sigmoid().numpy()
            for i in range(0, matrix.shape[0], BATCH_SIZE)
        ])


class NeuralModel:
    def __init__(self, seed, epochs=6):
        self.seed = seed
        self.epochs = epochs
        self.scaler = StandardScaler()
        self.model = None
        self.selected_epoch = None

    def _numbers(self, text, numeric):
        if numeric.shape[1] == 0:
            return np.empty((text.shape[0], 0), dtype=np.float32)
        return self.scaler.transform(numeric).astype(np.float32)

    def fit(self, train_text, train_numeric, train_labels, tune_text, tune_numeric, tune_labels):
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        if train_numeric.shape[1]:
            self.scaler.fit(train_numeric)
        tr_num = self._numbers(train_text, train_numeric)
        tu_num = self._numbers(tune_text, tune_numeric)
        y = torch.tensor(np.asarray(train_labels), dtype=torch.float32)
        self.model = SparseMLP(train_text.shape[1], train_numeric.shape[1])
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=0.004)
        loss = nn.BCEWithLogitsLoss()

        best_ap = -1
        best_weights = None
        for epoch in range(1, self.epochs + 1):
            self.model.train()
            order = rng.permutation(len(y))
            for start in range(0, len(y), BATCH_SIZE):
                rows = order[start:start + BATCH_SIZE]
                optimizer.zero_grad(set_to_none=True)
                estimate = self.model(*_batch(train_text, tr_num, rows))
                loss(estimate, y[rows]).backward()
                optimizer.step()
            ap = average_precision_score(tune_labels, _predict(self.model, tune_text, tu_num))
            if ap > best_ap:
                best_ap = ap
                self.selected_epoch = epoch
                best_weights = copy.deepcopy(self.model.state_dict())
        self.model.load_state_dict(best_weights)
        return self

    def predict(self, text, numeric):
        return _predict(self.model, text, self._numbers(text, numeric))
