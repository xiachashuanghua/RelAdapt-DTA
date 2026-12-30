# RelAdapt-DTA

Official core implementation of **RelAdapt-DTA**, a frozen-backbone, parameter-efficient cross-target adaptation framework for few-shot drug–target affinity (DTA) prediction and within-target compound prioritization.

## Overview

RelAdapt-DTA decouples meta-trained cross-target relational representations from lightweight target-specific test-time adaptation:

- **Frozen pretrained protein & molecular representations**: Uses frozen 1,024-dim ProtT5-XL-UniRef50 protein embeddings (L2-normalized to $\sqrt{2}$) paired with 1,024-bit L2-normalized Morgan/ECFP circular fingerprints projected into a shared 100-dim latent space.
- **Query-edge-masked inductive bipartite aggregation**: Aggregates direction-aware neighborhood context strictly from support compounds (target side) and historical training targets (compound side) with explicit masking of all edges to the evaluated target.
- **Feature-only sparse MoE + continuous affinity label branch**: Routes 8 experts (top-5 activation) strictly from protein–drug feature pairs while fusing support affinity measurements through a dedicated continuous label encoder.
- **Parameter-efficient test-time adaptation (1,304 local parameters)**: Freezes all **414,331** meta-trained backbone parameters at test time and updates only **1,304** target-specific scalar parameters per target over 5 inner gradient steps:
  - 100-dim task relation vector $\mathbf{r}$
  - Three 100-dim relation-direction modulation vectors $(\mathbf{p}_h, \mathbf{p}_r, \mathbf{p}_t)$
  - Width-4 nonlinear residual drug bottleneck adapter ($100 \times 4 + 4 + 4 \times 100 + 100 = 904$ parameters)
- **Signed interaction residual readout**: Combines isotropic distance readout with a frozen signed protein–drug interaction residual head incorporating the Hadamard product $\mathbf{h}' \odot \mathbf{t}'$.
- **Zero-retraining reference-target mean-centering (C1)**: Subtracts each compound's cross-target background mean across $M=50$ reference targets to isolate target-specific ranking signals during large-library virtual screening without modifying model weights.

## Repository Structure

```text
RelAdapt-DTA/
├── reladapt_dta/
│   ├── __init__.py       # Public API exports
│   ├── model.py          # RelAdaptDTA architecture and inner-loop adaptation
│   ├── engine.py         # Episode sampling, evaluation metrics, and C1 debiasing
│   └── data.py           # Dataset indexing, Morgan fingerprints, and task splitting
├── scripts/
│   ├── prepare_data.py   # Prepare rows, Morgan fingerprints, FASTA, and CD-HIT clusters
│   ├── extract_prott5.py # Extract frozen ProtT5-XL-UniRef50 embeddings
│   ├── train.py          # Meta-training and validation-selected test evaluation
│   ├── evaluate.py       # Checkpoint evaluation with query-label isolation check
│   └── debias_rank.py    # Zero-retraining C1 library prioritization
├── tests/
│   └── test_core.py      # Unit tests for parameter counts, isolation, and C1 debiasing
├── requirements.txt
└── LICENSE
```

## Installation

```bash
git clone https://github.com/xiachashuanghua/RelAdapt-DTA.git
cd RelAdapt-DTA
pip install -r requirements.txt
```

## Quick Start

### 1. Prepare a DTA Dataset

Prepare indexed rows, L2-normalized Morgan fingerprints (`radius=2`, `1024` bits), and target FASTA sequences from a CSV containing `compound_iso_smiles`, `target_sequence`, and `affinity` columns (e.g., Davis, KIBA, or BindingDB):

```bash
python scripts/prepare_data.py \
  --raw-csv data/raw/davis.csv \
  --out-dir data/davis
```

For sequence-clustered novel-target splits (40% sequence identity), run CD-HIT on `data/davis/proteins.fasta` (`-c 0.4 -n 2 -g 1 -G 1 -aS 0.8`) and pass `--cdhit-clstr` to generate `clusters.json`.

### 2. Extract Frozen ProtT5 Embeddings

```bash
python scripts/extract_prott5.py \
  --entities-json data/davis/entities.json \
  --out-npy data/davis/prott5.npy \
  --device cuda
```

### 3. Train and Evaluate RelAdapt-DTA

```bash
python scripts/train.py \
  --data-dir data/davis \
  --out-dir runs/davis_novel_5shot_s0 \
  --split novel \
  --shot 5 \
  --seed 0 \
  --epochs 150 \
  --updates 100 \
  --inner-steps 5 \
  --inner-lr 0.1 \
  --device cuda
```

To verify a saved checkpoint (including strict query-label isolation and global-backbone invariance checks):

```bash
python scripts/evaluate.py \
  --data-dir data/davis \
  --checkpoint runs/davis_novel_5shot_s0/best.pt \
  --split-json runs/davis_novel_5shot_s0/split.json \
  --device cuda
```

### 4. Zero-Retraining Reference-Target Debiasing (C1)

```bash
python scripts/debias_rank.py \
  --data-dir data/bindingdb \
  --checkpoint runs/bindingdb_novel_5shot_s0/best.pt \
  --split-json runs/bindingdb_novel_5shot_s0/split.json \
  --target-id 0 \
  --support-k 10 \
  --num-references 50 \
  --out-csv runs/c1_ranked_library.csv
```

### 5. Run Core Unit Tests

```bash
python tests/test_core.py
```

## License

This project is released under the MIT License. See [LICENSE](LICENSE) for details.
