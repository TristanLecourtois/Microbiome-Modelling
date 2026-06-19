"""
train_jepa.py - Train the Microbiome-JEPA on DIABIMMUNE longitudinal data.

GPU-ready: OTU embeddings are precomputed ONCE into per-state CPU tensors, so
the training hot-loop never touches the HDF5 file and the GPU stays fed.
Supports AMP (mixed precision), grad clipping, device selection, resume.

Two-phase schedule (the "best model" recipe):
  Phase 2 (encoder frozen): train only the action-conditioned predictor on
           (z_t, a_t) -> z_{t+1}. Fast, robust, gives a working world model.
  Phase 3 (encoder unfrozen): co-train encoder + predictor with the predictive
           loss + VICReg (anti-collapse) + masked-set SSL (keeps the encoder
           grounded). The latent space becomes both "coherent-community-aware"
           and "predictable-under-dynamics".

Run (GPU):
    python scripts/jepa/train_jepa.py --device cuda --amp \
        --phase2-epochs 60 --phase3-epochs 40 --batch-size 256
"""

import argparse
import os
import sys
import time

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import h5py
import numpy as np
import torch

from scripts import utils as shared_utils
from scripts.rollout.core import EmbeddingCache
from scripts.jepa.data import (
    build_timelines,
    build_transitions,
    ActionVectorizer,
)
from scripts.jepa.jepa import (
    Predictor,
    EMATarget,
    encode_states,
    jepa_predict_loss,
    vicreg_loss,
    masked_set_loss,
    load_encoder,
)


# ---------------------------------------------------------------------------
# Resolver + one-time embedding precompute
# ---------------------------------------------------------------------------
def build_resolver(transitions):
    """Exact OTU->HDF5-key resolver (prefer bacteria, like DIABIMMUNE)."""
    micro_to_otus = {}
    for i, t in enumerate(transitions):
        micro_to_otus[f"t{i}a"] = t.otus_t
        micro_to_otus[f"t{i}b"] = t.otus_tp1
    rename_map = (
        shared_utils.load_otu_rename_map(shared_utils.RENAME_MAP_PATH)
        if os.path.exists(shared_utils.RENAME_MAP_PATH)
        else None
    )
    if not rename_map:
        return {}
    return shared_utils.build_otu_key_resolver(
        micro_to_otus, rename_map, shared_utils.PROKBERT_PATH, prefer="B"
    )


def _resolve_present(otu_ids, emb_group, resolver, emb_table):
    """Resolve OTU ids to embedding keys present in the HDF5; fill emb_table with
    the UNIQUE vectors only (memory-light). Returns the list of resolved keys."""
    keys = []
    for oid in otu_ids:
        key = resolver.get(oid, oid) if resolver else oid
        if key in emb_table:
            keys.append(key)
        elif key in emb_group:
            emb_table[key] = torch.as_tensor(emb_group[key][()], dtype=torch.float32)
            keys.append(key)
    return keys


def precompute_states(transitions, prokbert_path, resolver):
    """Resolve each transition's endpoints to OTU-key lists ONCE, storing only
    the UNIQUE embedding vectors in a shared table (not per-state copies, so
    memory stays ~#unique_OTUs * 384 * 4 bytes instead of blowing up).
    Drops transitions where either endpoint has no resolvable OTU."""
    emb_table = {}
    ids_t, ids_b, kept = [], [], []
    with h5py.File(prokbert_path, "r") as f:
        emb_group = f["embeddings"]
        for t in transitions:
            kt = _resolve_present(t.otus_t, emb_group, resolver, emb_table)
            kb = _resolve_present(t.otus_tp1, emb_group, resolver, emb_table)
            if not kt or not kb:
                continue
            ids_t.append(kt)
            ids_b.append(kb)
            kept.append(t)
    print(f"  unique OTU embeddings held in RAM: {len(emb_table)} "
          f"(~{len(emb_table) * shared_utils.OTU_EMB * 4 / 1e6:.0f} MB)")
    return ids_t, ids_b, kept, emb_table


def pad_collate(indices, id_lists, emb_table, device, pin, max_set=None, rng=None):
    """Build a padded (B, L, OTU_EMB) batch. Communities larger than `max_set`
    are randomly subsampled (attention is O(L^2) — capping bounds memory and
    doubles as a set-level augmentation since the encoder is permutation-invariant)."""
    key_lists = []
    for i in indices:
        ks = id_lists[i]
        if max_set and len(ks) > max_set:
            if rng is not None:
                sel = rng.choice(len(ks), size=max_set, replace=False)
                ks = [ks[s] for s in sel]
            else:
                ks = ks[:max_set]
        key_lists.append(ks)
    seqs = [[emb_table[k] for k in ks] for ks in key_lists]
    L = max(len(s) for s in seqs)
    B = len(seqs)
    x = torch.zeros(B, L, shared_utils.OTU_EMB)
    mask = torch.zeros(B, L, dtype=torch.bool)
    for r, s in enumerate(seqs):
        n = len(s)
        x[r, :n] = torch.stack(s, dim=0)
        mask[r, :n] = True
    if pin:
        x = x.pin_memory()
        mask = mask.pin_memory()
    return x.to(device, non_blocking=pin), mask.to(device, non_blocking=pin)


# ---------------------------------------------------------------------------
def subject_split_idx(kept, val_frac, seed):
    subjects = sorted({t.subject for t in kept})
    rng = np.random.default_rng(seed)
    rng.shuffle(subjects)
    n_val = max(1, int(round(len(subjects) * val_frac)))
    val_subj = set(subjects[:n_val])
    train_idx = [i for i, t in enumerate(kept) if t.subject not in val_subj]
    val_idx = [i for i, t in enumerate(kept) if t.subject in val_subj]
    return train_idx, val_idx


def run_epoch(
    *,
    idx_list,
    ids_t,
    ids_b,
    emb_table,
    A,
    online,
    target,
    predictor,
    device,
    optimizer,
    scaler,
    rng,
    batch_size,
    train_encoder,
    use_action,
    use_masked_aux,
    lambda_vic,
    lambda_mask,
    amp,
    grad_clip,
    pin,
    max_set,
    train=True,
):
    online.train(mode=train_encoder and train)
    predictor.train(mode=train)
    totals = {"pred": 0.0, "vic": 0.0, "mask": 0.0, "ident": 0.0, "n": 0}
    torch_rng = torch.Generator(device=device)
    idx = np.array(idx_list)
    if train:
        rng.shuffle(idx)
    autocast = torch.autocast(device_type=device.type, enabled=amp and device.type == "cuda")

    for i in range(0, len(idx), batch_size):
        b = idx[i : i + batch_size]
        x1_t, mask_t = pad_collate(b, ids_t, emb_table, device, pin, max_set=max_set, rng=rng)
        x1_b, mask_b = pad_collate(b, ids_b, emb_table, device, pin, max_set=max_set, rng=rng)
        a = torch.as_tensor(A[b], dtype=torch.float32, device=device) if use_action else None

        grad_ctx = torch.enable_grad() if train else torch.no_grad()
        with grad_ctx, autocast:
            z_t = encode_states(online, x1_t, mask_t, no_grad=not (train_encoder and train))
            z_pred = predictor(z_t, a)
            z_tgt = encode_states(target.model, x1_b, mask_b, no_grad=True)
            l_pred = jepa_predict_loss(z_pred, z_tgt)
            l_vic = (
                vicreg_loss(z_pred) + vicreg_loss(z_t)
                if (train_encoder and train)
                else z_pred.new_zeros(())
            )
            l_mask = (
                masked_set_loss(online, target, x1_t, mask_t, rng=torch_rng)
                if (use_masked_aux and train_encoder and train)
                else z_pred.new_zeros(())
            )
            loss = l_pred + lambda_vic * l_vic + lambda_mask * l_mask
            l_ident = jepa_predict_loss(z_t.detach(), z_tgt)  # no-change baseline

        if train:
            optimizer.zero_grad(set_to_none=True)
            if scaler is not None:
                scaler.scale(loss).backward()
                if grad_clip:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(_trainable(online, predictor, train_encoder), grad_clip)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                if grad_clip:
                    torch.nn.utils.clip_grad_norm_(_trainable(online, predictor, train_encoder), grad_clip)
                optimizer.step()
            target.update(online)

        bs = x1_t.shape[0]
        totals["pred"] += l_pred.item() * bs
        totals["vic"] += l_vic.item() * bs
        totals["mask"] += l_mask.item() * bs
        totals["ident"] += l_ident.item() * bs
        totals["n"] += bs

    n = max(1, totals["n"])
    return {k: (v / n if k != "n" else v) for k, v in totals.items()}


def _trainable(online, predictor, train_encoder):
    params = list(predictor.parameters())
    if train_encoder:
        params += list(online.parameters())
    return params


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=shared_utils.CHECKPOINT_PATH)
    ap.add_argument("--prokbert", default=shared_utils.PROKBERT_PATH)
    ap.add_argument("--out", default="data/model/microbiome_jepa.pt")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu", "mps"])
    ap.add_argument("--amp", action="store_true", help="mixed precision (CUDA)")
    ap.add_argument("--phase2-epochs", type=int, default=60)
    ap.add_argument("--phase3-epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr-predictor", type=float, default=3e-4)
    ap.add_argument("--lr-encoder", type=float, default=1e-5)
    ap.add_argument("--ema-decay", type=float, default=0.996)
    ap.add_argument("--lambda-vic", type=float, default=1.0)
    ap.add_argument("--lambda-mask", type=float, default=0.5)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--max-set-size", type=int, default=256,
                    help="cap OTUs per community (attention is O(L^2)); larger sets are randomly subsampled")
    ap.add_argument("--max-gap", type=float, default=None)
    ap.add_argument("--no-action", action="store_true")
    ap.add_argument("--all-pairs", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if args.device == "auto":
        dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    else:
        dev = args.device
    device = torch.device(dev)
    pin = device.type == "cuda"
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    print(f"== device={device}  amp={args.amp and device.type=='cuda'} ==")

    print("== Building longitudinal transitions ==")
    timelines = build_timelines()
    transitions = build_transitions(timelines, max_gap=args.max_gap, consecutive_only=not args.all_pairs)
    av = ActionVectorizer().fit(transitions)
    print(f"raw transitions={len(transitions)}  action_dim={av.dim}")

    resolver = build_resolver(transitions)
    print("== Precomputing per-state OTU embeddings (one pass over HDF5) ==")
    t0 = time.time()
    ids_t, ids_b, kept, emb_table = precompute_states(transitions, args.prokbert, resolver)
    A = av.transform(kept)
    print(f"usable transitions={len(kept)}  subjects={len({t.subject for t in kept})}  ({time.time()-t0:.1f}s)")
    if len(kept) < 10:
        raise SystemExit(f"Only {len(kept)} usable transitions — not enough to train.")

    train_idx, val_idx = subject_split_idx(kept, val_frac=0.2, seed=args.seed)
    print(f"train={len(train_idx)}  val={len(val_idx)} (subject-disjoint)")

    print("== Loading pretrained encoder ==")
    online, dims = load_encoder(args.checkpoint, device)
    target = EMATarget(online, decay=args.ema_decay)
    target.model.to(device)
    action_dim = 0 if args.no_action else av.dim
    predictor = Predictor(d_model=dims["d_model"], action_dim=action_dim).to(device)
    scaler = torch.cuda.amp.GradScaler(enabled=args.amp and device.type == "cuda")
    enc_dims = dims

    def epoch(idx_list, optimizer, train_encoder, use_masked_aux, train):
        return run_epoch(
            idx_list=idx_list, ids_t=ids_t, ids_b=ids_b, emb_table=emb_table, A=A,
            online=online, target=target, predictor=predictor, device=device,
            optimizer=optimizer, scaler=scaler if train else None, rng=rng,
            batch_size=args.batch_size, train_encoder=train_encoder,
            use_action=not args.no_action, use_masked_aux=use_masked_aux,
            lambda_vic=args.lambda_vic, lambda_mask=args.lambda_mask,
            amp=args.amp, grad_clip=args.grad_clip, pin=pin,
            max_set=args.max_set_size, train=train,
        )

    best_val = float("inf")

    def maybe_save(va):
        nonlocal best_val
        if va["pred"] < best_val:
            best_val = va["pred"]
            torch.save(_state(online, target, predictor, av, args, enc_dims), args.out)
            return True
        return False

    # ---------------- Phase 2: frozen encoder ----------------
    print("\n== Phase 2: encoder frozen, training predictor ==")
    opt2 = torch.optim.AdamW(predictor.parameters(), lr=args.lr_predictor, weight_decay=1e-4)
    for ep in range(1, args.phase2_epochs + 1):
        tr = epoch(train_idx, opt2, train_encoder=False, use_masked_aux=False, train=True)
        va = epoch(val_idx, opt2, train_encoder=False, use_masked_aux=False, train=False)
        star = "*" if maybe_save(va) else " "
        skill = va["ident"] / max(1e-9, va["pred"])
        print(f"[P2 {ep:03d}]{star} train_pred={tr['pred']:.4f} val_pred={va['pred']:.4f} "
              f"val_identity={va['ident']:.4f} skill={skill:.3f}x")

    # ---------------- Phase 3: unfreeze encoder ----------------
    if args.phase3_epochs > 0:
        print("\n== Phase 3: unfreezing encoder, co-training (pred + VICReg + masked-set) ==")
        opt3 = torch.optim.AdamW(
            [
                {"params": predictor.parameters(), "lr": args.lr_predictor},
                {"params": online.parameters(), "lr": args.lr_encoder},
            ],
            weight_decay=1e-4,
        )
        for ep in range(1, args.phase3_epochs + 1):
            tr = epoch(train_idx, opt3, train_encoder=True, use_masked_aux=True, train=True)
            va = epoch(val_idx, opt3, train_encoder=True, use_masked_aux=False, train=False)
            star = "*" if maybe_save(va) else " "
            skill = va["ident"] / max(1e-9, va["pred"])
            print(f"[P3 {ep:03d}]{star} train_pred={tr['pred']:.4f} vic={tr['vic']:.4f} "
                  f"mask={tr['mask']:.4f} | val_pred={va['pred']:.4f} "
                  f"val_identity={va['ident']:.4f} skill={skill:.3f}x")

    print(f"\nDone. Best val_pred={best_val:.4f}. Saved -> {args.out}")


def _state(online, target, predictor, av, args, enc_dims):
    return {
        "online_state_dict": online.state_dict(),
        "target_state_dict": target.model.state_dict(),
        "predictor_state_dict": predictor.state_dict(),
        "action_vectorizer": {
            "vocab": av.vocab, "dt_mean": av.dt_mean, "dt_std": av.dt_std, "dim": av.dim,
        },
        "encoder_dims": enc_dims,
        "d_model": enc_dims["d_model"],
        "use_action": not args.no_action,
    }


if __name__ == "__main__":
    main()
