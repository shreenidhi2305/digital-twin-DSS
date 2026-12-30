"""
Sparse autoencoder training, matching the published notebook.

Loss = mean squared reconstruction error + lambda * mean(|h|), with h the
post-ReLU hidden code, both means taken over the batch and the units.
Early stopping watches validation reconstruction MSE only. The scaler is
fit on train presumed-normal rows. Test rows are never passed to fit or
to early stopping.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import numpy as np
import torch

from ablation.mfg_data import MetroStudyData, feature_names
from ablation.paths import ensure_import_paths
from ablation.seeding import set_seed

ensure_import_paths()
from dt.models.metropt3_sae import MetroSAE  # noqa: E402

LOG = logging.getLogger("ablation.train")

LAMBDA = 1e-2
LR = 1e-3
BATCH = 512
MAX_EPOCHS = 100
PATIENCE = 10
MIN_DELTA = 1e-5
ACTIVE_EPS = 1e-3


def _fit_mask(data: MetroStudyData, split_name: str) -> np.ndarray:
    return (data.split == split_name) & data.model_valid & (data.label == "outside_unverified")


def standardise(values: np.ndarray, train_rows: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Train-only z-score. Population std, matching numpy's default used in the notebook."""
    block = values[train_rows].astype(np.float64)
    mean = block.mean(axis=0)
    std = block.std(axis=0)
    std = np.where(std < 1e-6, 1.0, std)
    scaled = ((values.astype(np.float64) - mean) / std).astype(np.float32)
    return scaled, mean, std


def _evaluate(model: MetroSAE, matrix: torch.Tensor, hidden: int) -> tuple[float, float, float, int]:
    model.eval()
    se = 0.0
    activity = torch.zeros(hidden)
    n = len(matrix)
    with torch.no_grad():
        for start in range(0, n, 65536):
            batch = matrix[start:start + 65536]
            recon, code = model(batch, return_hidden=True)
            se += ((batch - recon) ** 2).mean(dim=1).sum().item()
            activity += (code > ACTIVE_EPS).float().sum(dim=0).cpu()
    fraction = activity / n
    return se / n, float(fraction.mean()), int((fraction == 0).sum()), n


def train_sae(data: MetroStudyData, feature_mode: str | tuple[str, ...], hidden_dim: int, seed: int,
              cache_dir: Path, label: str | None = None) -> dict:
    """
    Train or load one SAE. The cache key is the training configuration, so
    variants that share a model (full vs no episode merge) do not retrain.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    names = feature_names(feature_mode)
    mode_name = label or (feature_mode if isinstance(feature_mode, str) else "subset")
    tag = f"{mode_name}_h{hidden_dim}_seed{seed}"
    model_path = cache_dir / f"{tag}.pt"
    meta_path = cache_dir / f"{tag}.json"
    if model_path.is_file() and meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if tuple(meta["feature_names"]) != tuple(names):
            raise RuntimeError(f"cached model {tag} was trained on different features")
        meta["cached"] = True
        return meta

    train_rows = _fit_mask(data, "train")
    val_rows = _fit_mask(data, "validation")
    if int(train_rows.sum()) < 100_000:
        raise RuntimeError("fewer than 100,000 train-fit rows")
    scaled, mean, std = standardise(data.matrix(feature_mode), train_rows)
    set_seed(seed)
    model = MetroSAE(n_features=len(names), hidden_dim=hidden_dim)
    x_train = torch.from_numpy(np.ascontiguousarray(scaled[train_rows]))
    x_val = torch.from_numpy(np.ascontiguousarray(scaled[val_rows]))
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    generator = torch.Generator().manual_seed(seed)
    history = []
    best = float("inf")
    best_state = None
    best_epoch = 0
    stale = 0
    started = time.perf_counter()
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        perm = torch.randperm(len(x_train), generator=generator)
        total = recon_sum = n_batches = 0.0
        for start in range(0, len(perm), BATCH):
            batch = x_train[perm[start:start + BATCH]]
            recon, code = model(batch, return_hidden=True)
            rec = torch.mean((batch - recon) ** 2)
            penalty = torch.mean(torch.abs(code))
            loss = rec + LAMBDA * penalty
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += float(loss.item())
            recon_sum += float(rec.item())
            n_batches += 1
        val_recon, active, dead, _ = _evaluate(model, x_val, hidden_dim)
        history.append({
            "epoch": epoch,
            "train_recon": recon_sum / n_batches,
            "val_recon": val_recon,
            "val_active_frac": active,
            "val_dead_units": dead,
        })
        LOG.info(
            "%s epoch %d train_recon %.5f val_recon %.5f active %.2f dead %d",
            tag, epoch, recon_sum / n_batches, val_recon, active, dead,
        )
        if val_recon < best - MIN_DELTA:
            best = val_recon
            stale = 0
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= PATIENCE:
                break
    if best_state is None:
        raise RuntimeError("training produced no checkpoint")
    torch.save(best_state, model_path)
    meta = {
        "tag": tag,
        "feature_mode": mode_name,
        "hidden_dim": hidden_dim,
        "seed": seed,
        "n_features": len(names),
        "feature_names": list(names),
        "best_epoch": best_epoch,
        "best_val_recon": best,
        "epochs_ran": history[-1]["epoch"],
        "train_seconds": time.perf_counter() - started,
        "mean": mean.tolist(),
        "std": std.tolist(),
        "history": history,
        "cached": False,
        "model_path": str(model_path),
    }
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    return meta


def score_matrix(meta: dict, values: np.ndarray, cache_path: Path | None = None) -> np.ndarray:
    """Per-row reconstruction MSE. Non-finite input rows stay NaN and are not filled."""
    if cache_path is not None and cache_path.is_file():
        return np.load(cache_path)
    mean = np.asarray(meta["mean"], dtype=np.float64)
    std = np.asarray(meta["std"], dtype=np.float64)
    finite = np.isfinite(values).all(axis=1)
    scaled = np.full(values.shape, np.nan, dtype=np.float32)
    scaled[finite] = ((values[finite].astype(np.float64) - mean) / std).astype(np.float32)
    model = MetroSAE(n_features=meta["n_features"], hidden_dim=meta["hidden_dim"])
    state = torch.load(meta["model_path"], map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    model.eval()
    scores = np.full(len(values), np.nan, dtype=np.float64)
    rows = np.flatnonzero(finite)
    with torch.no_grad():
        for start in range(0, len(rows), 65536):
            chosen = rows[start:start + 65536]
            batch = torch.from_numpy(np.ascontiguousarray(scaled[chosen]))
            recon = model(batch)
            scores[chosen] = ((batch - recon) ** 2).mean(dim=1).numpy()
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache_path, scores)
    return scores
