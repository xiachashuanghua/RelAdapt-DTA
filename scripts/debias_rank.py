"""Zero-retraining reference-target mean-centering debiasing (C1, Eq. 5) for library ranking."""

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
    debias_reference_targets,
    score_library_for_target,
)
from reladapt_dta.model import RelAdaptDTA


def main() -> None:
    p = argparse.ArgumentParser(description="Rank a compound library with C1 reference-target mean-centering.")
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--split-json", type=Path, required=True)
    p.add_argument("--target-id", type=int, required=True, help="Target ID to rank the compound library against.")
    p.add_argument("--support-k", type=int, default=10, help="Number of support compounds per reference target.")
    p.add_argument("--num-references", type=int, default=50, help="Number of reference targets M (default: 50).")
    p.add_argument("--ref-seed", type=int, default=42)
    p.add_argument("--prott5-npy", type=Path, default=None)
    p.add_argument("--out-csv", type=Path, required=True)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    mean, std = float(ckpt["mean"]), float(ckpt["std"])
    seed = int(cfg["seed"])

    frame = pd.read_csv(args.data_dir / "rows.csv")
    frame["affinity"] = frame["affinity"].astype(np.float32)
    raw_split = json.loads(args.split_json.read_text(encoding="utf-8"))
    tasks = {int(k): v for k, v in raw_split["tasks"].items()}
    partitions = raw_split["partitions"]

    drug_features = np.load(args.data_dir / "drug_features.npz")["drug"].astype(np.float32)
    protein_features = load_prott5_features(args.prott5_npy or (args.data_dir / "prott5.npy"))
    neighbors = build_neighbors(frame, partitions["train"], len(drug_features), seed)
    drug_t = torch.tensor(drug_features, device=args.device)
    prot_t = torch.tensor(protein_features, device=args.device)
    nbr_t = torch.tensor(neighbors, device=args.device)

    model = RelAdaptDTA(adapter_width=int(cfg.get("adapter_width", 4))).to(args.device)
    model.load_state_dict(ckpt["model"], strict=True)
    model.eval()

    target_sup_rows = tasks[args.target_id]["support"][: args.support_k]
    target_sup_drugs = frame.loc[target_sup_rows, "drug_id"].tolist()
    target_sup_aff = frame.loc[target_sup_rows, "affinity"].tolist()
    query_drug_ids = [d for d in range(len(drug_features)) if d not in set(target_sup_drugs)]

    raw_scores = score_library_for_target(
        model, drug_t, prot_t, nbr_t,
        target_id=args.target_id,
        support_drug_ids=target_sup_drugs,
        support_affinities=target_sup_aff,
        query_drug_ids=query_drug_ids,
        mean=mean, std=std, seed=seed, device=args.device,
    )

    rng = np.random.default_rng(args.ref_seed)
    eligible_refs = [
        int(t) for t in partitions["train"]
        if int(t) != args.target_id and len(frame[frame["target_id"] == int(t)]) >= args.support_k
    ]
    ref_targets = rng.choice(eligible_refs, size=min(args.num_references, len(eligible_refs)), replace=False)

    ref_scores = []
    for ref_t in ref_targets:
        ref_rows = frame[frame["target_id"] == int(ref_t)]
        sampled = ref_rows.sample(n=args.support_k, random_state=int(rng.integers(0, 1_000_000)))
        sc = score_library_for_target(
            model, drug_t, prot_t, nbr_t,
            target_id=int(ref_t),
            support_drug_ids=sampled["drug_id"].tolist(),
            support_affinities=sampled["affinity"].tolist(),
            query_drug_ids=query_drug_ids,
            mean=mean, std=std, seed=seed, device=args.device,
        )
        ref_scores.append(sc)

    specificity, compound_prior = debias_reference_targets(raw_scores, np.vstack(ref_scores))
    out_df = pd.DataFrame(
        {
            "drug_id": query_drug_ids,
            "raw_score": raw_scores,
            "compound_prior": compound_prior,
            "specificity_score": specificity,
        }
    ).sort_values("specificity_score", ascending=False)
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(args.out_csv, index=False)
    print(f"Saved C1 debiased rankings ({len(out_df)} compounds, M={len(ref_targets)} refs) to {args.out_csv}")


if __name__ == "__main__":
    main()
