"""Extract frozen 1,024-dim ProtT5-XL-UniRef50 embeddings (L2-normalized to sqrt(2))."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
from typing import List, Tuple

import numpy as np
import torch


WINDOW = 1022
OVERLAP = 128


def sliding_windows(length: int, window: int = WINDOW, overlap: int = OVERLAP) -> List[Tuple[int, int]]:
    """Generate overlapping residue windows covering the full protein sequence."""
    if length <= window:
        return [(0, length)]
    step = window - overlap
    spans: List[Tuple[int, int]] = []
    start = 0
    while start < length:
        end = min(length, start + window)
        spans.append((start, end))
        if end == length:
            break
        start += step
    return spans


def extract_prott5(
    entities_json: Path,
    out_npy: Path,
    model_name: str = "Rostlab/prot_t5_xl_half_uniref50-enc",
    device: str = "cuda",
) -> None:
    """Compute mean-pooled residue embeddings (FP16 inference, FP32 accumulation, L2 norm = sqrt(2))."""
    from transformers import T5EncoderModel, T5Tokenizer

    sequences = json.loads(Path(entities_json).read_text(encoding="utf-8"))["proteins"]
    tokenizer = T5Tokenizer.from_pretrained(model_name, do_lower_case=False, legacy=True)
    dtype = torch.float16 if device.startswith("cuda") else torch.float32
    encoder = T5EncoderModel.from_pretrained(model_name, torch_dtype=dtype).to(device).eval()
    encoder.requires_grad_(False)

    features = np.zeros((len(sequences), 1024), dtype=np.float32)
    for idx, seq in enumerate(sequences):
        cleaned = re.sub(r"[UZOB]", "X", seq.upper())
        acc = np.zeros((len(cleaned), 1024), dtype=np.float32)
        cnt = np.zeros(len(cleaned), dtype=np.int32)
        for start, end in sliding_windows(len(cleaned)):
            encoded = tokenizer(
                " ".join(cleaned[start:end]),
                return_tensors="pt",
                return_special_tokens_mask=True,
                truncation=False,
            )
            keep = (encoded.pop("special_tokens_mask")[0] == 0) & (encoded["attention_mask"][0] == 1)
            with torch.inference_mode():
                hidden = encoder(**{k: v.to(device) for k, v in encoded.items()}).last_hidden_state[0]
            acc[start:end] += hidden[keep.to(device)].float().cpu().numpy()
            cnt[start:end] += 1
        acc /= cnt[:, None]
        pooled = acc.mean(axis=0)
        norm = float(np.linalg.norm(pooled))
        features[idx] = (pooled / max(norm, 1e-12) * np.sqrt(2.0)).astype(np.float32)
        if (idx + 1) % 50 == 0 or idx + 1 == len(sequences):
            print(f"[{idx + 1}/{len(sequences)}] Extracted ProtT5 embeddings", flush=True)

    out_npy = Path(out_npy)
    out_npy.parent.mkdir(parents=True, exist_ok=True)
    np.save(out_npy, features)
    print(f"Saved ProtT5 embeddings {features.shape} to {out_npy}")


def main() -> None:
    p = argparse.ArgumentParser(description="Extract frozen ProtT5 protein embeddings.")
    p.add_argument("--entities-json", type=Path, required=True, help="Path to prepared entities.json.")
    p.add_argument("--out-npy", type=Path, required=True, help="Output .npy path for ProtT5 embeddings.")
    p.add_argument("--model-name", default="Rostlab/prot_t5_xl_half_uniref50-enc")
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    extract_prott5(args.entities_json, args.out_npy, args.model_name, args.device)


if __name__ == "__main__":
    main()
