"""Unit tests for core RelAdapt-DTA architecture, adaptation isolation, and C1 debiasing."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from reladapt_dta import (
    RelAdaptDTA,
    build_neighbors,
    compute_metrics,
    compute_within_target_spearman,
    debias_reference_targets,
    evaluate,
    score_library_for_target,
    split_tasks,
)


def test_parameter_counts() -> None:
    model = RelAdaptDTA()
    total, local = model.count_parameters()
    assert total == 414_331, f"Expected 414,331 trainable params, got {total}"
    assert local == 1_304, f"Expected 1,304 local adapted params, got {local}"


def test_frozen_backbone_and_query_isolation() -> None:
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    n_targets, n_drugs = 12, 30
    rows = []
    rid = 0
    for t in range(n_targets):
        for d in range(15):
            rows.append({"row_id": rid, "target_id": t, "drug_id": (d + t) % n_drugs, "affinity": float(rng.normal(7.0, 1.0))})
            rid += 1
    frame = pd.DataFrame(rows)
    tasks, parts = split_tasks(frame, shot=5, seed=0, split="random")

    drug_f = rng.normal(size=(n_drugs, 1024)).astype(np.float32)
    prot_f = rng.normal(size=(n_targets, 1024)).astype(np.float32)
    prot_f = (prot_f / np.linalg.norm(prot_f, axis=1, keepdims=True) * np.sqrt(2.0)).astype(np.float32)
    nbrs = build_neighbors(frame, parts["train"], n_drugs, seed=0)

    tensors = (torch.tensor(drug_f), torch.tensor(prot_f), torch.tensor(nbrs))
    model = RelAdaptDTA()
    before = {k: v.clone() for k, v in model.state_dict().items()}

    pred1 = evaluate(model, tensors, frame, tasks, parts["test"], shot=5, seed=0, mean=7.0, std=1.0, device="cpu")
    poisoned = frame.copy()
    q_rows = [r for t in parts["test"] for r in tasks[t]["query"]]
    poisoned.loc[q_rows, "affinity"] = -9999.0
    pred2 = evaluate(model, tensors, poisoned, tasks, parts["test"], shot=5, seed=0, mean=7.0, std=1.0, device="cpu")

    np.testing.assert_array_equal(pred1["y_pred"].to_numpy(), pred2["y_pred"].to_numpy())
    assert all(torch.equal(v, model.state_dict()[k]) for k, v in before.items())

    m = compute_metrics(pred1["y_true"].to_numpy(), pred1["y_pred"].to_numpy())
    rho = compute_within_target_spearman(pred1)
    assert np.isfinite(m["MSE"]) and np.isfinite(rho)


def test_c1_debiasing() -> None:
    torch.manual_seed(1)
    rng = np.random.default_rng(1)
    drug_t = torch.tensor(rng.normal(size=(25, 1024)).astype(np.float32))
    prot_t = torch.tensor(rng.normal(size=(8, 1024)).astype(np.float32))
    nbr_t = torch.full((25, 50), -1, dtype=torch.long)
    model = RelAdaptDTA()

    target_scores = score_library_for_target(
        model, drug_t, prot_t, nbr_t,
        target_id=0, support_drug_ids=[0, 1, 2, 3, 4], support_affinities=[7.0, 6.5, 8.0, 5.5, 7.2],
        query_drug_ids=list(range(5, 25)), mean=7.0, std=1.0, device="cpu",
    )
    ref_scores = np.vstack(
        [
            score_library_for_target(
                model, drug_t, prot_t, nbr_t,
                target_id=tid, support_drug_ids=[0, 1, 2, 3, 4], support_affinities=[6.0, 6.2, 6.5, 6.1, 6.3],
                query_drug_ids=list(range(5, 25)), mean=7.0, std=1.0, device="cpu",
            )
            for tid in range(1, 6)
        ]
    )
    spec, prior = debias_reference_targets(target_scores, ref_scores)
    assert spec.shape == (20,) and prior.shape == (20,)
    np.testing.assert_allclose(spec, target_scores - ref_scores.mean(axis=0))


if __name__ == "__main__":
    test_parameter_counts()
    test_frozen_backbone_and_query_isolation()
    test_c1_debiasing()
    print("ALL CORE TESTS PASSED.")
