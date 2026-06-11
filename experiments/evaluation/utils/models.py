from __future__ import annotations

from typing import Any

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from tqdm.auto import tqdm


class SimpleMLP(torch.nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden: int):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(in_dim, hidden),
            torch.nn.ReLU(inplace=True),
            torch.nn.Linear(hidden, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def _resolve_device(device: str) -> torch.device:
    return torch.device(device) if (not device.startswith("cuda") or torch.cuda.is_available()) else torch.device("cpu")


def train_classifier(
    x: np.ndarray,
    y: np.ndarray,
    *,
    num_classes: int,
    clf_type: str,
    device: str,
    hidden_dim: int,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    seed: int | None = None,
    show_progress: bool = True,
    progress_desc: str,
) -> Any:
    """
    Train a classifier (logreg or simple NN) for binary or multiclass.

    Returns a fitted model:
      - For NN: returns the torch model
      - For logreg: returns a sklearn pipeline
    """
    if clf_type == "logreg":
        steps = [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, solver="lbfgs", multi_class="auto")),
        ]
        model = Pipeline(steps=steps)
        model.fit(x, y)
        return model

    # NN
    dev = _resolve_device(device)
    if seed is not None:
        torch.manual_seed(int(seed))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(seed))
    out_dim = 1 if num_classes == 2 else num_classes
    model = SimpleMLP(in_dim=int(x.shape[1]), out_dim=out_dim, hidden=int(hidden_dim)).to(dev)

    opt = torch.optim.Adam(model.parameters(), lr=float(lr), weight_decay=float(weight_decay))
    loss_fn = torch.nn.BCEWithLogitsLoss() if num_classes == 2 else torch.nn.CrossEntropyLoss()

    x_t = torch.from_numpy(x).float()
    y_t = torch.from_numpy(y).float() if num_classes == 2 else torch.from_numpy(y).long()
    ds = torch.utils.data.TensorDataset(x_t, y_t)
    generator = None
    if seed is not None:
        generator = torch.Generator()
        generator.manual_seed(int(seed))
    dl = torch.utils.data.DataLoader(
        ds,
        batch_size=int(batch_size),
        shuffle=True,
        drop_last=False,
        generator=generator,
    )

    model.train()
    for _ in tqdm(
        range(int(epochs)),
        desc=progress_desc,
        leave=False,
        disable=(not bool(show_progress)),
    ):
        for xb, yb in dl:
            xb = xb.to(dev)
            yb = yb.to(dev)
            logits = model(xb).squeeze(-1) if num_classes == 2 else model(xb)
            loss = loss_fn(logits, yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

    return model


def predict_proba(model: Any, x: np.ndarray, *, num_classes: int, device: str) -> np.ndarray:
    """
    Get class probabilities for binary or multiclass models.
    """
    if isinstance(model, Pipeline):
        proba = model.predict_proba(x)
        if num_classes == 2 and proba.ndim == 2 and proba.shape[1] == 2:
            return proba
        if num_classes == 2 and proba.ndim == 1:
            return np.stack([1 - proba, proba], axis=1)
        return proba

    dev = _resolve_device(device)
    with torch.no_grad():
        logits = model(torch.from_numpy(x).float().to(dev))
        if num_classes == 2:
            logits = logits.squeeze(-1)
            probs_pos = 1.0 / (1.0 + np.exp(-logits.detach().cpu().numpy()))
            return np.stack([1.0 - probs_pos, probs_pos], axis=1)

        sm = torch.nn.functional.softmax(logits, dim=-1).detach().cpu().numpy()
        return sm


def fit_cox_risk(
    x_train: np.ndarray,
    t_train: np.ndarray,
    e_train: np.ndarray,
    x_test: np.ndarray,
    *,
    device: str,
    lr: float = 1e-2,
    epochs: int = 200,
    weight_decay: float = 1e-4,
) -> np.ndarray:
    """
    Lightweight Cox proportional hazards model (linear risk) trained with torch.

    Returns risk scores for x_test (higher = riskier).

    This avoids external survival libraries and is robust enough for evaluation.
    """
    if x_train.size == 0 or x_test.size == 0:
        return np.zeros((x_test.shape[0],), dtype=np.float32)

    # Need at least one observed event to train a Cox model.
    if int(np.sum(e_train)) == 0:
        return np.zeros((x_test.shape[0],), dtype=np.float32)

    scaler = StandardScaler()
    x_train_s = scaler.fit_transform(x_train)
    x_test_s = scaler.transform(x_test)

    # Sort by descending time so risk set is prefix [0..i]
    order = np.argsort(-t_train)
    x_train_s = x_train_s[order]
    e_train_s = e_train[order].astype(np.float32, copy=False)

    dev = _resolve_device(device)

    X = torch.from_numpy(x_train_s).float().to(dev)  # [N, D]
    E = torch.from_numpy(e_train_s).float().to(dev)  # [N]

    w = torch.nn.Parameter(torch.zeros((X.shape[1],), device=dev))
    opt = torch.optim.Adam([w], lr=float(lr), weight_decay=float(weight_decay))

    denom = torch.clamp(E.sum(), min=1.0)

    for _ in range(int(epochs)):
        opt.zero_grad(set_to_none=True)

        logits = X @ w  # [N]
        log_cumsum = torch.logcumsumexp(logits, dim=0)  # [N]
        pll = (logits - log_cumsum) * E  # [N]
        loss = -pll.sum() / denom

        loss.backward()
        opt.step()

    # Risk scores for test
    X_te = torch.from_numpy(x_test_s).float().to(dev)
    with torch.no_grad():
        risk = (X_te @ w).detach().cpu().numpy().astype(np.float32, copy=False)
    return risk.reshape(-1)
