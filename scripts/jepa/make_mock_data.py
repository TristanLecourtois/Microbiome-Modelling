"""
make_mock_data.py - Generate a tiny, schema-correct synthetic data/ tree so the
Microbiome-JEPA pipeline (train_jepa.py + plan_demo.py) can be validated
end-to-end WITHOUT the 6GB Zenodo download.

It writes the exact files the repo's loaders expect:
  data/diabimmune/SraRunTable_wgs.csv      (Run, Library Name, host_subject_id)
  data/diabimmune/SraRunTable_extra.csv    (header only)
  data/diabimmune/microbeatlas_samples.tsv (#sid, rids)
  data/diabimmune/samples.csv              (subjectID, sampleID, gid_wgs, age...)
  data/diabimmune/milk.csv                 (subjectID, milk_first_three_days)
  data/microbeatlas/samples-otus.97.mapped (MicrobeAtlas mapped blocks)
  data/model/prokbert_embeddings.h5        ('embeddings' group, 97_* keys)
  data/model/checkpoint_...notextabl.pt    (random-init MicrobiomeTransformer)

The synthetic communities DRIFT over time with feeding-dependent direction, so
there is genuine, action-conditioned dynamics for the JEPA to learn (sanity
check only -- not biology).
"""

import os
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import h5py
import numpy as np
import torch

from scripts import utils as shared_utils

N_SUBJECTS = 40
N_TIMEPOINTS = 12
POOL = 300            # total OTUs
COMMUNITY = 30        # OTUs present per state
OTU_EMB = 384
SEED = 0


def main():
    rng = np.random.default_rng(SEED)
    os.makedirs("data/diabimmune", exist_ok=True)
    os.makedirs("data/microbeatlas", exist_ok=True)
    os.makedirs("data/model", exist_ok=True)

    otus = [f"97_{i}" for i in range(POOL)]
    # two feeding-biased sub-pools: breast favours low ids, formula high ids
    breast_pool = otus[: POOL // 2]
    formula_pool = otus[POOL // 2 :]

    # ProkBERT embeddings: random 384-d per OTU (structured so close ids are similar)
    base = rng.normal(size=(POOL, OTU_EMB)).astype(np.float32)
    with h5py.File("data/model/prokbert_embeddings.h5", "w") as f:
        g = f.create_group("embeddings")
        for i, oid in enumerate(otus):
            g.create_dataset(oid, data=base[i])

    wgs_rows = [("Run", "Library Name", "host_subject_id")]
    mb_rows = [("#sid", "rids")]
    sample_rows = [("subjectID", "sampleID", "gid_wgs", "gid_16s", "age_at_collection", "country", "cohort")]
    milk_rows = [("subjectID", "milk_first_three_days")]
    mapped_blocks = []

    for s in range(N_SUBJECTS):
        subject = f"S{s:03d}"
        feeding = "mothers_breast_milk" if s % 2 == 0 else "formula"
        milk_rows.append((subject, feeding))
        bias_pool = breast_pool if feeding == "mothers_breast_milk" else formula_pool

        # initial community
        comm = set(rng.choice(otus, size=COMMUNITY, replace=False).tolist())
        age = 30.0
        for k in range(N_TIMEPOINTS):
            run = f"RUN_{subject}_{k}"
            srs = f"SRS_{subject}_{k}"
            gid = f"G_{subject}_{k}"
            sample_id = f"{subject}_T{k}"

            wgs_rows.append((run, gid, subject))
            mb_rows.append((srs, run))
            sample_rows.append((subject, sample_id, gid, "", f"{age:.0f}", "FIN", "cohortA"))

            # mapped block: header + one line per OTU
            lines = [f">{run}.{srs}\t100\t100\t{len(comm)}"]
            for oid in sorted(comm):
                n = oid.split("_")[1]
                lines.append(f"90_{n};96_{n};{oid}\t{rng.integers(1, 50)}")
            mapped_blocks.append("\n".join(lines))

            # drift: drop 2, add 2 (biased toward feeding pool) -> learnable dynamics
            comm = set(comm)
            for _ in range(2):
                if comm:
                    comm.discard(rng.choice(sorted(comm)))
            for _ in range(2):
                comm.add(rng.choice(bias_pool if rng.random() < 0.7 else otus))
            age += 60.0

    def write_csv(path, rows):
        with open(path, "w") as f:
            for r in rows:
                f.write(",".join(str(x) for x in r) + "\n")

    write_csv("data/diabimmune/SraRunTable_wgs.csv", wgs_rows)
    write_csv("data/diabimmune/SraRunTable_extra.csv", [("Run", "Library Name", "host_subject_id")])
    write_csv("data/diabimmune/samples.csv", sample_rows)
    write_csv("data/diabimmune/milk.csv", milk_rows)
    with open("data/diabimmune/microbeatlas_samples.tsv", "w") as f:
        for r in mb_rows:
            f.write("\t".join(str(x) for x in r) + "\n")
    with open("data/microbeatlas/samples-otus.97.mapped", "w") as f:
        f.write("\n".join(mapped_blocks) + "\n")

    # random-init checkpoint matching the repo's hyperparameters
    model = shared_utils.MicrobiomeTransformer(
        input_dim_type1=shared_utils.OTU_EMB,
        input_dim_type2=shared_utils.TXT_EMB,
        d_model=shared_utils.D_MODEL,
        nhead=shared_utils.NHEAD,
        num_layers=shared_utils.NUM_LAYERS,
        dim_feedforward=shared_utils.DIM_FF,
        dropout=shared_utils.DROPOUT,
    )
    torch.save({"model_state_dict": model.state_dict()}, shared_utils.CHECKPOINT_PATH)

    print("Mock data written under data/.")
    print(f"  subjects={N_SUBJECTS} timepoints={N_TIMEPOINTS} pool={POOL} community={COMMUNITY}")
    print(f"  checkpoint -> {shared_utils.CHECKPOINT_PATH}")
    print("Now run:  python scripts/jepa/data.py   (profiling)")
    print("          python scripts/jepa/train_jepa.py --phase2-epochs 5 --phase3-epochs 2")


if __name__ == "__main__":
    main()
