"""Evaluate a frozen RelAdapt-DTA checkpoint with query-label isolation and backbone invariance checks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from reladapt_dta.data import load_prott5_features
from reladapt_dta.engine import (
    build_neighbors,
    compute_metrics,
    compute_within_target_spearman,
    evaluate,
)
from reladapt_dta.model import RelAdaptDTA


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate a frozen RelAdapt-DTA checkpoint.")
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True, help="Path to best.pt checkpoint.")
    p.add_argument("--split-json", type=Path, required=True, help="Path to split.json produced during training.")
    p.add_argument("--prott5-npy", type=Path, default=None)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out-csv", type=Path, default=None)
    args = p.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    frame = pd.read_csv(args.data_dir / "rows.csv")
    frame["affinity"] = frame["affinity"].astype(np.float32)

    raw_split = json.loads(args.split_json.read_text(encoding="utf-8"))
    tasks = {int(k): v for k, v in raw_split["tasks"].items()}
    partitions = raw_split["partitions"]

    drug_features = np.load(args.data_dir / "drug_features.npz")["drug"].astype(np.float32)
    protein_features = load_prott5_features(args.prott5_npy or (args.data_dir / "prott5.npy"))
    neighbors = build_neighbors(frame, partitions["train"], len(drug_features), int(cfg["seed"]))
    tensors = (
        torch.tensor(drug_features, device=args.device),
        torch.tensor(protein_features, device=args.device),
        torch.tensor(neighbors, device=args.device),
    )

    model = RelAdaptDTA(adapter_width=int(cfg.get("adapter_width", 4))).to(args.device)
    model.load_state_dict(ckpt["model"], strict=True)
    before = {k: v.clone() for k, v in model.state_dict().items()}

    test_df = evaluate(
        model, tensors, frame, tasks, partitions["test"],
        shot=int(cfg["shot"]), seed=int(cfg["seed"]),
        mean=float(ckpt["mean"]), std=float(ckpt["std"]),
        device=args.device,
        inner_steps=int(cfg.get("inner_steps", 5)),
        inner_lr=float(cfg.get("inner_lr", 0.1)),
    )

    # Audit: verify query labels never leak and global weights stay strictly frozen
    query_rows = [row for t in partitions["test"] for row in tasks[int(t)]["query"]]
    poisoned = frame.copy()
    poisoned.loc[query_rows, "affinity"] = -12345.0
    masked_df = evaluate(
        model, tensors, poisoned, tasks, partitions["test"],
        shot=int(cfg["shot"]), seed=int(cfg["seed"]),
        mean=float(ckpt["mean"]), std=float(ckpt["std"]),
        device=args.device,
        inner_steps=int(cfg.get("inner_steps", 5)),
        inner_lr=float(cfg.get("inner_lr", 0.1)),
    )
    np.testing.assert_array_equal(test_df["y_pred"].to_numpy(), masked_df["y_pred"].to_numpy())
    assert all(torch.equal(v, model.state_dict()[k]) for k, v in before.items())

    scores = compute_metrics(test_df["y_true"].to_numpy(), test_df["y_pred"].to_numpy())
    scores["WithinTarget_Spearman"] = compute_within_target_spearman(test_df)
    if args.out_csv is not None:
        args.out_csv.parent.mkdir(parents=True, exist_ok=True)
        test_df.to_csv(args.out_csv, index=False)

    print(
        json.dumps(
            {
                "test_metrics": scores,
                "query_label_isolated": True,
                "global_weights_unchanged": True,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
