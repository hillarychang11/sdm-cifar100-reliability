import numpy as np
import torch
import torch.nn.functional as F


class TemperatureScaler:
    def __init__(self):
        self.temperature = 1.0

    def fit(self, logits, labels, max_iter=50):
        logits = torch.as_tensor(logits, dtype=torch.float64)
        labels = torch.as_tensor(labels, dtype=torch.long)

        log_temperature = torch.zeros(
            1,
            dtype=torch.float64,
            requires_grad=True
        )

        optimizer = torch.optim.LBFGS(
            [log_temperature],
            lr=0.1,
            max_iter=max_iter
        )

        def closure():
            optimizer.zero_grad()

            temperature = torch.exp(log_temperature)
            scaled_logits = logits / temperature

            loss = F.cross_entropy(scaled_logits, labels)
            loss.backward()

            return loss

        optimizer.step(closure)

        self.temperature = float(
            torch.exp(log_temperature.detach()).item()
        )

        return self

    def transform(self, logits):
        return np.asarray(logits) / self.temperature

    def predict_proba(self, logits):
        scaled = self.transform(logits)

        shifted = scaled - scaled.max(axis=1, keepdims=True)
        exp = np.exp(shifted)

        return exp / exp.sum(axis=1, keepdims=True)