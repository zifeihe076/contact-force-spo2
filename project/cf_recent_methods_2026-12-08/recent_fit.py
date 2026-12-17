# recent_fit.py
import copy
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from recent_models import FCN, DCT

MAX_EPOCHS, WARM, PATIENCE = 240, 30, 25
LOW, HIGH = 90., 100.
MODELS = {"FCN": FCN, "DCT": DCT}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def seed_all(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)

class ScaledModel(nn.Module):
    def __init__(self, network, mean, std):
        super().__init__()
        self.network = network
        self.register_buffer("y_mean", torch.tensor(mean, dtype=torch.float32))
        self.register_buffer("y_std", torch.tensor(std, dtype=torch.float32))

    def forward(self, x):
        return self.network(x)*self.y_std+self.y_mean

    def standardized(self, x):
        return self.network(x)


def person_rmse(y, pred, s):
    pred = np.clip(pred, LOW, HIGH)
    return float(np.mean([
        np.sqrt(np.mean((pred[s == k]-y[s == k])**2))
        for k in np.unique(s)]))

def validate_split(X, y, s, tr, va, epochs):
    require(X.shape == (len(y), 2, 150), "Invalid waveform shape")
    require(len(s) == len(y), "Subject length mismatch")
    require(len(tr) > 0, "Empty training partition")

    for idx in (tr, va):
        require(len(np.unique(idx)) == len(idx), "Duplicate indices")
        require(((idx >= 0) & (idx < len(y))).all(), "Invalid indices")
        require(np.isfinite(X[idx]).all(), "Nonfinite waveforms")
        require(np.isfinite(y[idx]).all(), "Nonfinite labels")
        require(np.isfinite(s[idx]).all(), "Nonfinite subjects")

    require(not np.intersect1d(tr, va).size, "Row leakage")
    require(not np.intersect1d(s[tr], s[va]).size, "Subject leakage")

    if epochs is None:
        require(len(va) > 0, "Validation required for epoch selection")
    else:
        require(len(va) == 0, "Fixed refit must not use validation")
        require(isinstance(epochs, (int, np.integer)) and
                1 <= epochs <= MAX_EPOCHS, "Invalid fixed epochs")

def make_loader(X, y, tr, model, p, seed):
    x = torch.as_tensor(X[tr], dtype=torch.float32)
    target = torch.as_tensor(y[tr], dtype=torch.float32)
    target = (target-model.y_mean)/model.y_std

    return DataLoader(
        TensorDataset(x, target),
        batch_size=int(p.get("batch_size", 32)),
        shuffle=True, num_workers=0,
        generator=torch.Generator().manual_seed(seed))


def train_epoch(model, loader, optimizer):
    model.train()

    for x, target in loader:
        optimizer.zero_grad(set_to_none=True)
        loss = nn.functional.mse_loss(model.standardized(x), target)
        require(torch.isfinite(loss).item(), "Nonfinite training loss")
        loss.backward()

        nn.utils.clip_grad_norm_(
            model.parameters(), max_norm=5.,
            norm_type=2., error_if_nonfinite=True)

        optimizer.step()

@torch.no_grad()
def predict(model, X, idx, raw=False, batch_size=128):
    model.eval()
    outputs = []

    for start in range(0, len(idx), batch_size):
        batch = idx[start:start+batch_size]
        x = torch.as_tensor(X[batch], dtype=torch.float32)
        outputs.append(model(x).cpu().numpy())

    pred = np.concatenate(outputs) if outputs else np.empty(0)
    require(np.isfinite(pred).all(), "Nonfinite predictions")

    return pred if raw else np.clip(pred, LOW, HIGH)

def fit(X, y, s, tr, va, p, seed, epochs=None):
    X = np.asarray(X)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    s = np.asarray(s).reshape(-1)
    tr = np.asarray(tr, dtype=np.int64)
    va = np.asarray([] if va is None else va, dtype=np.int64)

    validate_split(X, y, s, tr, va, epochs)
    seed_all(seed)

    mean = float(y[tr].mean())
    std = max(float(y[tr].std()), 1e-6)
    network = MODELS[p["model"]]()
    model = ScaledModel(network, mean, std).cpu()

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(p.get("lr", 1e-3)),
        weight_decay=float(p.get("weight_decay", 1e-4)))

    loader = make_loader(X, y, tr, model, p, seed)
    return fit_epochs(model, loader, optimizer, X, y, s, va, epochs)

def fit_epochs(model, loader, optimizer, X, y, s, va, epochs):
    best_score, best_epoch, best_state = np.inf, None, None
    stale = 0
    limit = MAX_EPOCHS if epochs is None else int(epochs)

    for epoch in range(1, limit+1):
        train_epoch(model, loader, optimizer)

        if epochs is not None or epoch <= WARM:
            continue

        score = person_rmse(y[va], predict(model, X, va), s[va])
        require(np.isfinite(score), "Nonfinite validation score")

        if score < best_score:
            best_score, best_epoch = score, epoch
            best_state = copy.deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1

        if stale >= PATIENCE:
            break

    if epochs is not None:
        model.eval()
        return model, int(epochs)

    require(best_state is not None, "No eligible validation checkpoint")
    model.load_state_dict(best_state, strict=True)
    model.eval()

    return model, best_epoch
