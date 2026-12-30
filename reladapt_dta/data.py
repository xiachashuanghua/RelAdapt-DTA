"""Dataset preprocessing, Morgan fingerprint encoding, and task splitting utilities."""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


def sha256_file(path: Path) -> str:
    """Compute SHA-256 checksum of a file."""
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def featurize_smiles_morgan(smiles_list: List[str], radius: int = 2, fp_size: int = 1024) -> np.ndarray:
    """Encode SMILES into L2-normalized Morgan/ECFP circular fingerprints."""
    from rdkit import Chem
    from rdkit.Chem import rdFingerprintGenerator

    generator = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=fp_size)
    fps = np.zeros((len(smiles_list), fp_size), dtype=np.float32)
    for i, smi in enumerate(smiles_list):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            raise ValueError(f"Invalid SMILES at index {i}: {smi}")
        vec = generator.GetFingerprintAsNumPy(mol).astype(np.float32)
        norm = float(np.linalg.norm(vec))
        fps[i] = vec / max(1.0, norm)
    return fps


def prepare_dataset(
    raw_csv: Path,
    out_dir: Path,
    smiles_col: str = "compound_iso_smiles",
    sequence_col: str = "target_sequence",
    affinity_col: str = "affinity",
) -> Path:
    """Prepare indexed rows, L2-normalized Morgan fingerprints, and FASTA sequences from a DTA CSV."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    frame = pd.read_csv(raw_csv)
    cols = [smiles_col, sequence_col, affinity_col]
    if frame[cols].isna().any().any():
        raise ValueError(f"Found missing values in columns {cols}")

    frame = frame[np.isfinite(frame[affinity_col])].copy()
    proteins = sorted(frame[sequence_col].unique().tolist())
    drugs = sorted(frame[smiles_col].unique().tolist())
    pmap = {s: i for i, s in enumerate(proteins)}
    dmap = {s: i for i, s in enumerate(drugs)}

    rows = pd.DataFrame(
        {
            "row_id": frame.index.to_numpy(dtype=np.int64),
            "target_id": frame[sequence_col].map(pmap).to_numpy(dtype=np.int64),
            "drug_id": frame[smiles_col].map(dmap).to_numpy(dtype=np.int64),
            "affinity": frame[affinity_col].to_numpy(dtype=np.float32),
        }
    )
    rows.to_csv(out_dir / "rows.csv", index=False)

    drug_fps = featurize_smiles_morgan(drugs)
    np.savez_compressed(out_dir / "drug_features.npz", drug=drug_fps)

    (out_dir / "entities.json").write_text(
        json.dumps({"proteins": proteins, "drugs": drugs}),
        encoding="utf-8",
    )
    (out_dir / "proteins.fasta").write_text(
        "".join(f">p{i}\n{seq}\n" for i, seq in enumerate(proteins)),
        encoding="ascii",
    )
    return out_dir


def load_prott5_features(prott5_npy: Path, expected_proteins: Optional[int] = None) -> np.ndarray:
    """Load frozen 1,024-dim ProtT5 protein embeddings (L2-normalized to sqrt(2))."""
    features = np.load(prott5_npy, allow_pickle=False).astype(np.float32)
    if features.ndim != 2 or features.shape[1] != 1024:
        raise ValueError(f"Expected ProtT5 shape (N_proteins, 1024), got {features.shape}")
    if expected_proteins is not None and features.shape[0] != expected_proteins:
        raise ValueError(f"Expected {expected_proteins} proteins, got {features.shape[0]}")
    if not np.isfinite(features).all():
        raise ValueError("Non-finite values found in ProtT5 features")
    norms = np.linalg.norm(features, axis=1, keepdims=True)
    if not np.allclose(norms, np.sqrt(2.0), rtol=1e-4):
        features = (features / np.maximum(norms, 1e-12) * np.sqrt(2.0)).astype(np.float32)
    return features


def split_tasks(
    frame: pd.DataFrame,
    shot: int,
    seed: int,
    split: str = "random",
    clusters: Optional[Dict[str, int]] = None,
) -> Tuple[Dict[int, Dict[str, List[int]]], Dict[str, List[int]]]:
    """Create disjoint train/val/test target splits (80%/10%/10%) and support/query episodes.

    Args:
        frame: Indexed rows DataFrame with columns ['row_id', 'target_id', 'drug_id', 'affinity'].
        shot: Number of support compounds per target (K).
        seed: Random seed controlling episode sampling and target/cluster partitioning.
        split: 'random' (target-level) or 'novel' (CD-HIT 40% sequence-cluster-level).
        clusters: Mapping from str(target_id) -> cluster_id (required when split == 'novel').
    """
    if split not in ("random", "novel"):
        raise ValueError(f"Unsupported split: {split}")
    if split == "novel" and clusters is None:
        raise ValueError("Sequence cluster mapping (CD-HIT 40%) is required for split='novel'")

    rng = random.Random(seed)
    tasks: Dict[int, Dict[str, List[int]]] = {}
    for target, group in frame.groupby("target_id", sort=True):
        rows = group.index.tolist()
        rng.shuffle(rows)
        if len(rows) > shot:
            tasks[int(target)] = {"support": rows[:shot], "query": rows[shot:]}

    units = list(tasks) if split == "random" else sorted({clusters[str(t)] for t in tasks})
    rng.shuffle(units)
    a, b = int(len(units) * 0.8), int(len(units) * 0.1)
    partitions: Dict[str, List[int]] = {}
    for name, selected in zip(["train", "val", "test"], [units[:a], units[a : a + b], units[a + b :]]):
        partitions[name] = (
            list(selected)
            if split == "random"
            else [t for t in tasks if clusters[str(t)] in set(selected)]
        )
        if not partitions[name]:
            raise ValueError(f"Empty {name} partition for split={split}, shot={shot}, seed={seed}")

    sets = [set(partitions[k]) for k in ("train", "val", "test")]
    assert sets[0].isdisjoint(sets[1]) and sets[0].isdisjoint(sets[2]) and sets[1].isdisjoint(sets[2])
    if split == "novel" and clusters is not None:
        csets = [{clusters[str(t)] for t in partitions[k]} for k in ("train", "val", "test")]
        assert csets[0].isdisjoint(csets[1]) and csets[0].isdisjoint(csets[2]) and csets[1].isdisjoint(csets[2])
    return tasks, partitions


def parse_cdhit_clstr(clstr_path: Path) -> Dict[str, int]:
    """Parse CD-HIT .clstr output into {str(target_id): cluster_id}."""
    import re

    groups: Dict[str, int] = {}
    current_group = -1
    for line in Path(clstr_path).read_text(encoding="utf-8").splitlines():
        if line.startswith(">Cluster"):
            current_group = int(line.split()[-1])
        else:
            m = re.search(r">p(\d+)\.\.\.", line)
            if m:
                groups[m.group(1)] = current_group
    return groups
