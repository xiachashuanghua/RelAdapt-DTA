"""Prepare indexed rows, L2-normalized Morgan fingerprints, and FASTA sequences from raw DTA CSV."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from reladapt_dta.data import parse_cdhit_clstr, prepare_dataset


def main() -> None:
    p = argparse.ArgumentParser(description="Prepare DTA dataset for RelAdapt-DTA.")
    p.add_argument("--raw-csv", type=Path, required=True, help="Input CSV with SMILES, sequence, affinity columns.")
    p.add_argument("--out-dir", type=Path, required=True, help="Output directory for prepared dataset artifacts.")
    p.add_argument("--smiles-col", default="compound_iso_smiles")
    p.add_argument("--sequence-col", default="target_sequence")
    p.add_argument("--affinity-col", default="affinity")
    p.add_argument("--cdhit-clstr", type=Path, default=None, help="Optional CD-HIT .clstr file to save clusters.json.")
    args = p.parse_args()

    out_dir = prepare_dataset(
        raw_csv=args.raw_csv,
        out_dir=args.out_dir,
        smiles_col=args.smiles_col,
        sequence_col=args.sequence_col,
        affinity_col=args.affinity_col,
    )
    if args.cdhit_clstr is not None:
        clusters = parse_cdhit_clstr(args.cdhit_clstr)
        (out_dir / "clusters.json").write_text(json.dumps(clusters, sort_keys=True), encoding="utf-8")
        print(f"Saved {len(set(clusters.values()))} sequence clusters to {out_dir / 'clusters.json'}")
    print(f"Prepared dataset at {out_dir}")


if __name__ == "__main__":
    main()
