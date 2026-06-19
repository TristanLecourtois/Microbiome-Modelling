"""
pretrain_jepa.py - Phase 1: pretrain a JEPA-NATIVE encoder from scratch.

Instead of inheriting Susagi's (contrastive 'imposter') encoder, we pretrain
the encoder with a masked-set JEPA objective on static community snapshots:

    take a community (set of OTUs) -> hide a random fraction (masked set)
    -> encode the VISIBLE subset with the online encoder
    -> a predictor maps that context-latent to the FULL-set latent
       produced by the EMA target encoder (stop-grad)
    -> smooth-L1 in latent space + VICReg (anti-collapse)

This is I-JEPA, transposed from image patches to OTU sets. The output is a
MicrobiomeTransformer encoder that is JEPA from weight #1, ready to feed into
train_jepa.py via --checkpoint (it stores model_state_dict, so the robust
load_encoder() picks it up with strict=True).

Data source: the full MicrobeAtlas mapped file (hundreds of thousands of
community snapshots) -- the SAME abundant data the imposter objective used.

Run (GPU):
    python scripts/jepa/pretrain_jepa.py --device cuda --amp \
        --max-samples 100000 --epochs 30 --out data/model/jepa_encoder_pretrained.pt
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
from scripts.jepa.jepa import (
    build_encoder,
    EMATarget,
    Predictor,
    encode_states,
    jepa_predict_loss,
    vicreg_loss,
)
from scripts.jepa.train_jepa import pad_collate


# ---------------------------------------------------------------------------
def stream_snapshots(mapped_path, max_samples, min_otus, max_otus):
    """Yield per-sample OTU id lists ('97_*') from the MicrobeAtlas mapped file."""
    cur = None
    otus = []
    n = 0
    with open(mapped_path, "r", errors="replace") as f:
        for line in f:
            if line.startswith(">"):
                if cur is not None and min_otus <= len(otus) <= max_otus:
                    yield otus
                    n += 1
                    if max_samples and n >= max_samples:
                        return
                cur = line
                otus = []
                continue
            if cur is None:
                continue
            first = line.split("\t", 1)[0] if "\t" in line else line.split()[0]
            otu97 = None
            for tok in first.split(";"):
                if tok.startswith("97_"):
                    otu97 = tok
                    break
            if otu97 is None:
                parts = first.split(";")
                otu97 = parts[-1] if parts else None
            if otu97:
                otus.append(otu97)
        if cur is not None and min_otus <= len(otus) <= max_otus:
            if not max_samples or n < max_samples:
                yield otus


def build_resolver_for_otus(all_otu_ids):
    micro_to_otus = {"all": sorted(all_otu_ids)}
    if not os.path.exists(shared_utils.RENAME_MAP_PATH):
        return {}
    rename_map = shared_utils.load_otu_rename_map(shared_utils.RENAME_MAP_PATH)
    return shared_utils.build_otu_key_resolver(
        micro_to_otus, rename_map, shared_utils.PROKBERT_PATH, prefer="B"
    )


def precompute_snapshots(snapshots, prokbert_path, resolver):
    """Resolve snapshots to embedding-key lists; hold only UNIQUE vectors."""
    emb_table = {}
    id_lists = []
    with h5py.File(prokbert_path, "r") as f:
        emb_group = f["embeddings"]
        for otus in snapshots:
            keys = []
            for oid in otus:
                key = resolver.get(oid, oid) if resolver else oid
                if key in emb_table:
                    keys.append(key)
                elif key in emb_group:
                    emb_table[key] = torch.as_tensor(emb_group[key][()], dtype=torch.float32)
                    keys.append(key)
            if len(keys) >= 2:  # need at least 1 visible + 1 masked
                id_lists.append(keys)
    return id_lists, emb_table


def split_context(id_list, drop_frac, rng):
    """Return (context_keys, full_keys). Context = full minus a random masked frac."""
    n = len(id_list)
    n_drop = max(1, int(round(drop_frac * n)))
    n_drop = min(n_drop, n - 1)  # keep at least one visible
    perm = rng.permutation(n)
    drop = set(perm[:n_drop].tolist())
    ctx = [k for i, k in enumerate(id_list) if i not in drop]
    return ctx, id_list


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mapped", default=shared_utils.MAPPED_PATH)
    ap.add_argument("--prokbert", default=shared_utils.PROKBERT_PATH)
    ap.add_argument("--out", default="data/model/jepa_encoder_pretrained.pt")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu", "mps"])
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--max-samples", type=int, default=100000, help="snapshots to stream (0=all)")
    ap.add_argument("--min-otus", type=int, default=5)
    ap.add_argument("--max-otus", type=int, default=400, help="skip pathologically huge sets")
    ap.add_argument("--drop-frac", type=float, default=0.4, help="masked fraction")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--ema-decay", type=float, default=0.996)
    ap.add_argument("--lambda-vic", type=float, default=1.0)
    ap.add_argument("--d-model", type=int, default=shared_utils.D_MODEL)
    ap.add_argument("--num-layers", type=int, default=shared_utils.NUM_LAYERS)
    ap.add_argument("--dim-ff", type=int, default=shared_utils.DIM_FF)
    ap.add_argument("--grad-clip", type=float, default=1.0)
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

    print(f"== Streaming up to {args.max_samples or 'ALL'} community snapshots ==")
    t0 = time.time()
    snapshots = list(stream_snapshots(args.mapped, args.max_samples, args.min_otus, args.max_otus))
    print(f"snapshots={len(snapshots)}  ({time.time()-t0:.1f}s)")

    all_otus = {o for s in snapshots for o in s}
    print(f"unique raw OTUs across snapshots: {len(all_otus)}")
    resolver = build_resolver_for_otus(all_otus)

    print("== Resolving embeddings (unique vectors only) ==")
    id_lists, emb_table = precompute_snapshots(snapshots, args.prokbert, resolver)
    print(f"usable snapshots={len(id_lists)}  unique OTU embeddings={len(emb_table)} "
          f"(~{len(emb_table)*shared_utils.OTU_EMB*4/1e6:.0f} MB)")
    if len(id_lists) < 50:
        raise SystemExit("Too few usable snapshots — check resolver / prokbert coverage.")

    dims = {"input_dim_type1": shared_utils.OTU_EMB, "input_dim_type2": shared_utils.TXT_EMB,
            "d_model": args.d_model, "num_layers": args.num_layers,
            "dim_feedforward": args.dim_ff, "nhead": next(h for h in (5, 8, 4, 2, 1) if args.d_model % h == 0)}
    online = build_encoder(dims).to(device)
    online.train()
    target = EMATarget(online, decay=args.ema_decay)
    target.model.to(device)
    predictor = Predictor(d_model=args.d_model, action_dim=0).to(device)  # action-less (static SSL)
    opt = torch.optim.AdamW(list(online.parameters()) + list(predictor.parameters()),
                            lr=args.lr, weight_decay=1e-4)
    scaler = torch.cuda.amp.GradScaler(enabled=args.amp and device.type == "cuda")
    autocast = torch.autocast(device_type=device.type, enabled=args.amp and device.type == "cuda")

    n = len(id_lists)
    print("== Masked-set JEPA pretraining ==")
    for ep in range(1, args.epochs + 1):
        idx = rng.permutation(n)
        tot, cnt = 0.0, 0
        for i in range(0, n, args.batch_size):
            b = idx[i : i + args.batch_size]
            ctx_lists, full_lists = [], []
            for j in b:
                ctx, full = split_context(id_lists[j], args.drop_frac, rng)
                ctx_lists.append(ctx)
                full_lists.append(full)
            x_ctx, m_ctx = pad_collate(range(len(ctx_lists)), ctx_lists, emb_table, device, pin)
            x_full, m_full = pad_collate(range(len(full_lists)), full_lists, emb_table, device, pin)
            with autocast:
                z_ctx = encode_states(online, x_ctx, m_ctx)
                z_pred = predictor(z_ctx, None)
                z_full = encode_states(target.model, x_full, m_full, no_grad=True)
                loss = jepa_predict_loss(z_pred, z_full) + args.lambda_vic * (
                    vicreg_loss(z_pred) + vicreg_loss(z_ctx)
                )
            opt.zero_grad(set_to_none=True)
            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(online.parameters(), args.grad_clip)
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(online.parameters(), args.grad_clip)
                opt.step()
            target.update(online)
            tot += loss.item() * len(b)
            cnt += len(b)
        # std of latents = collapse monitor (should stay well above 0)
        with torch.no_grad():
            xb, mb = pad_collate(range(min(512, len(id_lists))), id_lists, emb_table, device, pin)
            zb = encode_states(online, xb, mb, no_grad=True)
            zstd = zb.std(dim=0).mean().item()
        print(f"[pretrain {ep:03d}] loss={tot/max(1,cnt):.4f}  latent_std={zstd:.3f}")
        torch.save({"model_state_dict": online.state_dict(), "encoder_dims": dims}, args.out)

    print(f"\nDone. JEPA-native encoder saved -> {args.out}")
    print(f"Now train the world model on top:\n"
          f"  python scripts/jepa/train_jepa.py --checkpoint {args.out} --device {dev} ...")


if __name__ == "__main__":
    main()
