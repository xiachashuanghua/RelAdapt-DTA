"""Core training/evaluation engine, metrics, and reference-target debiasing (C1)."""

from __future__ import annotations

from pathlib import Path
import time
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from numba import njit
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import mean_squared_error, r2_score

from .model import RelAdaptDTA


def save_history(history: List[dict], path: Path) -> None:
    """Atomically write training history CSV."""
    temporary = path.with_suffix(".tmp")
    pd.DataFrame(history).to_csv(temporary, index=False)
    for attempt in range(10):
        try:
            temporary.replace(path)
            return
        except PermissionError:
            if attempt == 9:
                raise
            time.sleep(0.2)


@njit
def concordance_index(y: np.ndarray, pred: np.ndarray) -> float:
    """Exact O(n log n) Fenwick-tree concordance index (C-index)."""
    order = np.argsort(y)
    ranks = np.searchsorted(np.sort(np.unique(pred)), pred) + 1
    tree = np.zeros(len(y) + 2, np.int64)
    numerator, denominator, seen, i = 0.0, 0, 0, 0
    while i < len(y):
        j = i + 1
        while j < len(y) and y[order[j]] == y[order[i]]:
            j += 1
        for a in range(i, j):
            rank = ranks[order[a]]
            less, atmost, k = 0, 0, rank - 1
            while k > 0:
                less += tree[k]
                k -= k & -k
            k = rank
            while k > 0:
                atmost += tree[k]
                k -= k & -k
            numerator += less + 0.5 * (atmost - less)
            denominator += seen
        for a in range(i, j):
            k = ranks[order[a]]
            while k < len(tree):
                tree[k] += 1
                k += k & -k
        seen += j - i
        i = j
    return numerator / denominator if denominator else np.nan


def compute_metrics(y: np.ndarray, pred: np.ndarray) -> Dict[str, Optional[float]]:
    """Compute pooled MSE, C-index, R2, Spearman rho, and Pearson r."""
    y = np.asarray(y, dtype=np.float64)
    pred = np.asarray(pred, dtype=np.float64)
    assert len(y) == len(pred) and np.isfinite(y).all() and np.isfinite(pred).all()
    varying = len(y) > 1 and np.ptp(y) > 0 and np.ptp(pred) > 0
    return {
        "MSE": float(mean_squared_error(y, pred)),
        "CI": float(concordance_index(y, pred)),
        "R2": float(r2_score(y, pred)) if len(y) > 1 and np.ptp(y) > 0 else None,
        "Spearman": float(spearmanr(y, pred).statistic) if varying else None,
        "Pearson": float(pearsonr(y, pred).statistic) if varying else None,
    }


def compute_within_target_spearman(predictions: pd.DataFrame) -> float:
    """Target-macro average within-target Spearman rho across targets with varying labels/preds."""
    rhos = []
    for _, grp in predictions.groupby("target_id"):
        yt = grp["y_true"].to_numpy(dtype=np.float64)
        yp = grp["y_pred"].to_numpy(dtype=np.float64)
        if len(yt) >= 2 and np.ptp(yt) > 0 and np.ptp(yp) > 0:
            val = float(spearmanr(yt, yp).statistic)
            if np.isfinite(val):
                rhos.append(val)
    return float(np.mean(rhos)) if rhos else float("nan")


def build_neighbors(
    frame: pd.DataFrame,
    train_targets: Sequence[int],
    num_drugs: int,
    seed: int,
    max_neighbors: int = 50,
) -> np.ndarray:
    """Build leakage-free drug->training-target neighbor table (capped at max_neighbors)."""
    ids = np.full((num_drugs, max_neighbors), -1, dtype=np.int64)
    rng = np.random.default_rng(seed)
    train_set = set(int(t) for t in train_targets)
    edges = frame[frame["target_id"].isin(train_set)][["drug_id", "target_id"]].drop_duplicates()
    for drug, rows in edges.groupby("drug_id"):
        candidates = rows["target_id"].to_numpy().copy()
        rng.shuffle(candidates)
        candidates = candidates[:max_neighbors]
        ids[int(drug), : len(candidates)] = candidates
    assert set(ids[ids >= 0].tolist()).issubset(train_set)
    return ids


def training_rows(
    task: Dict[str, List[int]],
    shot: int,
    query_count: int,
    rng: np.random.Generator,
) -> List[int]:
    """Sample support + query row indices for one meta-training task episode."""
    support, candidates = task["support"], task["query"]
    query = rng.choice(candidates, query_count, replace=len(candidates) < query_count).tolist()
    assert set(support).isdisjoint(query)
    return list(support) + list(query)


def evaluate(
    model: RelAdaptDTA,
    tensors: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    frame: pd.DataFrame,
    tasks: Dict[int, Dict[str, List[int]]],
    targets: Iterable[int],
    shot: int,
    seed: int,
    mean: float,
    std: float,
    device: str = "cuda",
    inner_steps: int = 5,
    inner_lr: float = 0.1,
    batch_size: int = 256,
) -> pd.DataFrame:
    """Evaluate a frozen RelAdapt-DTA checkpoint using strictly support-only local adaptation."""
    was_training = model.training
    model.eval()
    output = []
    for target in targets:
        target = int(target)
        support, query = tasks[target]["support"], tasks[target]["query"]
        gen = torch.Generator(device=device).manual_seed(seed * 100000 + target)
        target_tensor = torch.tensor([target], device=device)

        with torch.no_grad():
            s_ids = torch.tensor(frame.loc[support, "drug_id"].to_numpy()[None], device=device)
            head, tail = model.encode(*tensors, target_tensor, s_ids, len(support))
            labels = torch.tensor(
                (frame.loc[support, "affinity"].to_numpy()[None] - mean) / std,
                dtype=torch.float32,
                device=device,
            )

        adapted = model.adapt(
            head,
            tail,
            labels,
            steps=inner_steps,
            lr=inner_lr,
            training=False,
            generator=gen,
        )

        predictions: List[float] = []
        with torch.no_grad():
            for start in range(0, len(query), batch_size):
                batch = support + query[start : start + batch_size]
                q_ids = torch.tensor(frame.loc[batch, "drug_id"].to_numpy()[None], device=device)
                h, t = model.encode(*tensors, target_tensor, q_ids, len(support))
                pred = model.predict(h[:, len(support) :], t[:, len(support) :], *adapted)
                predictions.extend((pred[0] * std + mean).cpu().tolist())

        support_drugs = set(frame.loc[support, "drug_id"].tolist())
        baseline = float(frame.loc[support, "affinity"].mean())
        for row, pred in zip(query, predictions):
            record = frame.loc[row]
            output.append(
                {
                    "row_id": int(record["row_id"]),
                    "target_id": target,
                    "drug_id": int(record["drug_id"]),
                    "y_true": float(record["affinity"]),
                    "y_pred": float(pred),
                    "support_mean": baseline,
                    "duplicate_pair_in_support": int(record["drug_id"] in support_drugs),
                }
            )

    if was_training:
        model.train()
    return pd.DataFrame(output)


def score_library_for_target(
    model: RelAdaptDTA,
    drug_features: torch.Tensor,
    protein_features: torch.Tensor,
    neighbor_ids: torch.Tensor,
    target_id: int,
    support_drug_ids: Sequence[int],
    support_affinities: Sequence[float],
    query_drug_ids: Sequence[int],
    mean: float,
    std: float,
    seed: int = 0,
    inner_steps: int = 5,
    inner_lr: float = 0.1,
    batch_size: int = 512,
    device: str = "cuda",
) -> np.ndarray:
    """Adapt frozen RelAdapt-DTA to a target's support compounds and score a compound library."""
    was_training = model.training
    model.eval()
    target_tensor = torch.tensor([int(target_id)], device=device)
    sup_ids = list(int(x) for x in support_drug_ids)
    q_ids_all = list(int(x) for x in query_drug_ids)
    k = len(sup_ids)
    gen = torch.Generator(device=device).manual_seed(seed * 100000 + int(target_id))

    with torch.no_grad():
        s_tensor = torch.tensor([sup_ids], dtype=torch.long, device=device)
        head, tail = model.encode(drug_features, protein_features, neighbor_ids, target_tensor, s_tensor, k)
        labels = torch.tensor(
            (np.asarray(support_affinities, dtype=np.float32)[None] - mean) / std,
            dtype=torch.float32,
            device=device,
        )

    adapted = model.adapt(
        head,
        tail,
        labels,
        steps=inner_steps,
        lr=inner_lr,
        training=False,
        generator=gen,
    )

    scores: List[float] = []
    with torch.no_grad():
        for start in range(0, len(q_ids_all), batch_size):
            batch_ids = sup_ids + q_ids_all[start : start + batch_size]
            b_tensor = torch.tensor([batch_ids], dtype=torch.long, device=device)
            h, t = model.encode(drug_features, protein_features, neighbor_ids, target_tensor, b_tensor, k)
            pred = model.predict(h[:, k:], t[:, k:], *adapted)
            scores.extend((pred[0] * std + mean).cpu().tolist())

    if was_training:
        model.train()
    return np.asarray(scores, dtype=np.float64)


def debias_reference_targets(
    target_scores: np.ndarray,
    reference_scores: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Zero-retraining reference-target mean-centering debiasing (C1, Eq. 5).

    Args:
        target_scores: Raw predicted affinities for the query library on the target, shape (N,).
        reference_scores: Raw predicted affinities for the same library across M reference
            targets (e.g., M = 50), shape (M, N).

    Returns:
        specificity: Debiased target-specificity score specificity(tau, c) = pred(tau, c) - mean_T pred(T, c).
        compound_prior: Cross-target background mean pred_bar(c) across reference targets, shape (N,).
    """
    target_scores = np.asarray(target_scores, dtype=np.float64)
    reference_scores = np.asarray(reference_scores, dtype=np.float64)
    if reference_scores.ndim != 2 or reference_scores.shape[1] != target_scores.shape[0]:
        raise ValueError(
            f"Expected reference_scores shape (M, {target_scores.shape[0]}), got {reference_scores.shape}"
        )
    compound_prior = reference_scores.mean(axis=0)
    specificity = target_scores - compound_prior
    return specificity, compound_prior
