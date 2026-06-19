#!/usr/bin/env bash
# run_jepa.sh - End-to-end Microbiome-JEPA training on a GPU box.
#
# Prereqs:
#   - data/ populated (Zenodo data.zip extracted: prokbert_embeddings.h5,
#     microbeatlas mapped file, DIABIMMUNE tables).
#   - Python env with torch+cuda, h5py, scikit-learn, matplotlib.
#     With uv:   uv sync && PY="uv run python"
#     With pip:  pip install torch h5py scikit-learn matplotlib numpy tqdm pandas
#
# Usage:
#   bash run_jepa.sh                 # uses $PY or python
#   PY="uv run python" bash run_jepa.sh
set -euo pipefail

PY="${PY:-python}"
CKPT="${CKPT:-data/model/large-notext.pt}"   # DNA-only pretrained encoder

echo "== [0/3] Ensure pretrained encoder present =="
if [ ! -f "$CKPT" ]; then
  $PY scripts/jepa/fetch_checkpoint.py --which "$(basename "$CKPT")" --verify
fi

echo "== [1/3] Profile longitudinal data =="
$PY scripts/jepa/data.py

echo "== [2/3] Train (2-phase, GPU + AMP) =="
$PY scripts/jepa/train_jepa.py \
  --checkpoint "$CKPT" \
  --device cuda --amp \
  --phase2-epochs 60 --phase3-epochs 40 \
  --batch-size 256 \
  --lr-predictor 3e-4 --lr-encoder 1e-5 \
  --lambda-vic 1.0 --lambda-mask 0.5 \
  --out data/model/microbiome_jepa.pt

echo "== [3/3] Generate the intervention-planner demo figure =="
$PY scripts/jepa/plan_demo.py \
  --jepa data/model/microbiome_jepa.pt \
  --steps 8 \
  --out data/rollout_metropolis/jepa_intervention_plan.png

echo "Done. Figure -> data/rollout_metropolis/jepa_intervention_plan.png"
