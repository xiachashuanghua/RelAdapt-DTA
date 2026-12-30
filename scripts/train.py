"""Train RelAdapt-DTA from scratch and evaluate the validation-selected checkpoint."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import random
import sys
import time

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from reladapt_dta.data import load_prott5_features, split_tasks
from reladapt_dta.engine import (
    build_neighbors,
    compute_metrics,
    compute_within_target_spearman,
    evaluate,
    save_history,
    training_rows,
)
from reladapt_dta.model import RelAdaptDTA


def run_training(args: argparse.Namespace) -> None:
    torch.set_num_threads(4)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    frame = pd.read_csv(data_dir / "rows.csv")
    frame["affinity"] = frame["affinity"].astype(np.float32)

    clusters = None
    if args.split == "novel":
        clusters = json.loads((data_dir / "clusters.json").read_text(encoding="utf-8"))

    tasks, partitions = split_tasks(
        frame=frame,
        shot=args.shot,
        seed=args.seed,
        split=args.split,
        clusters=clusters,
    )
    (out_dir / "split.json").write_text(
        json.dumps({"tasks": tasks, "partitions": partitions}),
        encoding="utf-8",
    )

    train_y = frame[frame["target_id"].isin(partitions["train"])]["affinity"].to_numpy(dtype=np.float64)
    mean, std = float(train_y.mean()), max(float(train_y.std()), 1e-6)

    drug_npz = np.load(data_dir / "drug_features.npz")
    drug_features = drug_npz["drug"].astype(np.float32)
    protein_features = load_prott5_features(
        Path(args.prott5_npy) if args.prott5_npy else (data_dir / "prott5.npy")
    )
    neighbors = build_neighbors(frame, partitions["train"], len(drug_features), args.seed)

    device = args.device
    tensors = (
        torch.tensor(drug_features, device=device),
        torch.tensor(protein_features, device=device),
        torch.tensor(neighbors, device=device),
    )
    drug_rows = torch.tensor(frame["drug_id"].to_numpy(), device=device)
    labels = torch.tensor((frame["affinity"].to_numpy() - mean) / std, device=device, dtype=torch.float32)

    model = RelAdaptDTA(adapter_width=args.adapter_width).to(device)
    total_params, local_params = model.count_parameters()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.outer_lr)
    rng = np.random.default_rng(args.seed)

    history = []
    best_val_mse = float("inf")
    best_epoch = 0
    best_state = None
    start_time = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        model.train()
        losses, gnorms = [], []
        t0 = time.perf_counter()
        for _ in range(args.updates):
            selected = rng.choice(partitions["train"], args.meta_batch, replace=False)
            rows = [training_rows(tasks[int(t)], args.shot, args.train_query, rng) for t in selected]
            target_t = torch.tensor(selected, device=device)
            indices_t = torch.tensor(rows, device=device)

            h, t = model.encode(*tensors, target_t, drug_rows[indices_t], args.shot)
            y = labels[indices_t]
            local = model.adapt(
                h[:, : args.shot],
                t[:, : args.shot],
                y[:, : args.shot],
                steps=args.inner_steps,
                lr=args.inner_lr,
                training=True,
            )
            pred, residual = model.predict_components(h[:, args.shot :], t[:, args.shot :], *local)
            mse = (pred - y[:, args.shot :]).square().mean()
            objective = mse + args.residual_penalty * residual.square().mean()
            if not torch.isfinite(objective):
                raise RuntimeError("Non-finite training objective encountered.")

            optimizer.zero_grad(set_to_none=True)
            objective.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip, error_if_nonfinite=True)
            optimizer.step()
            losses.append(float(mse.detach()))
            gnorms.append(float(grad_norm))

        train_sec = time.perf_counter() - t0
        t1 = time.perf_counter()
        val_df = evaluate(
            model,
            tensors,
            frame,
            tasks,
            partitions["val"],
            shot=args.shot,
            seed=args.seed,
            mean=mean,
            std=std,
            device=device,
            inner_steps=args.inner_steps,
            inner_lr=args.inner_lr,
        )
        val_mse = float(np.mean((val_df["y_pred"] - val_df["y_true"]) ** 2))
        if val_mse < best_val_mse:
            best_val_mse = val_mse
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            torch.save(
                {
                    "model": best_state,
                    "config": vars(args),
                    "mean": mean,
                    "std": std,
                    "epoch": epoch,
                    "val_mse": best_val_mse,
                },
                out_dir / "best.pt",
            )

        record = {
            "epoch": epoch,
            "train_mse": float(np.mean(losses)),
            "val_mse": val_mse,
            "max_grad_norm": max(gnorms),
            "train_seconds": round(train_sec, 2),
            "val_seconds": round(time.perf_counter() - t1, 2),
        }
        history.append(record)
        save_history(history, out_dir / "history.csv")
        print(json.dumps(record), flush=True)

    # Evaluate frozen validation-selected checkpoint on held-out test targets
    assert best_state is not None
    model.load_state_dict(best_state)
    val_df = evaluate(
        model, tensors, frame, tasks, partitions["val"],
        shot=args.shot, seed=args.seed, mean=mean, std=std,
        device=device, inner_steps=args.inner_steps, inner_lr=args.inner_lr,
    )
    test_df = evaluate(
        model, tensors, frame, tasks, partitions["test"],
        shot=args.shot, seed=args.seed, mean=mean, std=std,
        device=device, inner_steps=args.inner_steps, inner_lr=args.inner_lr,
    )
    val_df.to_csv(out_dir / "validation_predictions.csv", index=False)
    test_df.to_csv(out_dir / "test_predictions.csv", index=False)

    val_metrics = compute_metrics(val_df["y_true"].to_numpy(), val_df["y_pred"].to_numpy())
    test_metrics = compute_metrics(test_df["y_true"].to_numpy(), test_df["y_pred"].to_numpy())
    test_metrics["WithinTarget_Spearman"] = compute_within_target_spearman(test_df)

    summary = {
        "best_epoch": best_epoch,
        "total_trainable_parameters": total_params,
        "local_adapted_parameters": local_params,
        "validation_metrics": val_metrics,
        "test_metrics": test_metrics,
        "elapsed_seconds": round(time.perf_counter() - start_time, 2),
    }
    (out_dir / "result.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("TRAINING COMPLETE:", json.dumps(summary, indent=2), flush=True)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train RelAdapt-DTA on a prepared DTA benchmark.")
    p.add_argument("--data-dir", type=str, required=True, help="Directory with rows.csv, drug_features.npz, prott5.npy.")
    p.add_argument("--out-dir", type=str, required=True, help="Output directory for checkpoints and predictions.")
    p.add_argument("--prott5-npy", type=str, default=None, help="Optional explicit path to ProtT5 .npy embeddings.")
    p.add_argument("--split", choices=["random", "novel"], default="novel")
    p.add_argument("--shot", type=int, default=5, help="Support compounds per target (K).")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=150)
    p.add_argument("--updates", type=int, default=100, help="Meta-updates per epoch.")
    p.add_argument("--meta-batch", type=int, default=8)
    p.add_argument("--train-query", type=int, default=32)
    p.add_argument("--outer-lr", type=float, default=1e-3)
    p.add_argument("--inner-steps", type=int, default=5)
    p.add_argument("--inner-lr", type=float, default=0.1)
    p.add_argument("--grad-clip", type=float, default=5.0)
    p.add_argument("--residual-penalty", type=float, default=0.1)
    p.add_argument("--adapter-width", type=int, default=4)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p


if __name__ == "__main__":
    run_training(build_parser().parse_args())
