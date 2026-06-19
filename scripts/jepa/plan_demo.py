"""
plan_demo.py - The "wow" demo for the Microbiome-JEPA: a gut-microbiome
flight simulator + intervention planner.

Given a trained Microbiome-JEPA it produces ONE figure that tells a story:

  1. FORECAST   - roll the world model forward in latent space from an early
                  infant gut state and overlay the child's REAL future
                  trajectory  -> "the model predicts how the gut matures".
  2. WHAT-IF    - re-roll under different actions (e.g. breast-milk vs formula)
                  -> "interventions bend the trajectory".
  3. PLAN       - optimise the (actionable part of the) action to steer the
                  state toward a healthy/mature target z*  -> "the model
                  prescribes the intervention that reaches a healthy gut
                  fastest".

Everything is shown in the SAME 2D latent projection (PCA fit on all real
states), so the audience sees real data, predictions, counterfactuals and the
plan in one picture.

Run (after training):
    uv run python scripts/jepa/plan_demo.py --jepa data/model/microbiome_jepa.pt
"""

import argparse
import os
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import h5py
import numpy as np
import torch

from scripts import utils as shared_utils
from scripts.rollout.core import EmbeddingCache
from scripts.jepa.data import build_timelines, build_transitions, ActionVectorizer
from scripts.jepa.jepa import Predictor, encode_states, otu_lists_to_batch, build_encoder, infer_encoder_dims
from scripts.jepa.train_jepa import build_resolver


# ---------------------------------------------------------------------------
def load_jepa(path, device):
    ckpt = torch.load(path, map_location="cpu")
    dims = ckpt.get("encoder_dims") or infer_encoder_dims(ckpt["online_state_dict"])
    d_model = dims["d_model"]
    online = build_encoder(dims)
    online.load_state_dict(ckpt["online_state_dict"], strict=True)
    online.to(device).eval()

    av = ActionVectorizer()
    avd = ckpt["action_vectorizer"]
    av.vocab, av.dt_mean, av.dt_std, av.dim = avd["vocab"], avd["dt_mean"], avd["dt_std"], avd["dim"]
    av._fitted = True

    action_dim = av.dim if ckpt.get("use_action", True) else 0
    predictor = Predictor(d_model=d_model, action_dim=action_dim).to(device)
    predictor.load_state_dict(ckpt["predictor_state_dict"])
    predictor.eval()
    return online, predictor, av, ckpt.get("use_action", True)


@torch.no_grad()
def encode_one(online, otus, emb_group, resolver, device, cache):
    x1, mask, _ = otu_lists_to_batch([otus], emb_group, resolver, device, emb_cache=cache)
    if not bool(mask.any()):
        return None
    return encode_states(online, x1, mask, no_grad=True)[0]


def actionable_mask(av):
    """Indices we are allowed to change when planning: dt + feeding ('milk').
    Country/cohort are fixed attributes of the subject, not interventions."""
    mask = np.zeros(av.dim, dtype=bool)
    mask[0] = True  # dt
    off = len(av.NUMERIC)
    for cat in av.CATEGORICAL:
        k = len(av.vocab[cat])
        if cat == "milk":
            mask[off : off + k] = True
        off += k
    return mask


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jepa", default="data/model/microbiome_jepa.pt")
    ap.add_argument("--prokbert", default=shared_utils.PROKBERT_PATH)
    ap.add_argument("--steps", type=int, default=8, help="rollout horizon")
    ap.add_argument("--mature-age", type=float, default=730.0, help="age (days) defining 'mature' target z*")
    ap.add_argument("--out", default="data/rollout_metropolis/jepa_intervention_plan.png")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(args.seed)
    online, predictor, av, use_action = load_jepa(args.jepa, device)

    print("== Building states & latents ==")
    timelines = build_timelines()
    transitions = build_transitions(timelines)
    resolver = build_resolver(transitions)
    cache = EmbeddingCache(max_items=200000)

    # encode every (subject, age) state
    states = []  # dicts: subject, age, z (np), meta
    with h5py.File(args.prokbert, "r") as f:
        emb_group = f["embeddings"]
        for subject, tps in timelines.items():
            for tp in tps:
                z = encode_one(online, tp.otus, emb_group, resolver, device, cache)
                if z is not None:
                    states.append({"subject": subject, "age": tp.age, "z": z.cpu().numpy(), "meta": tp.meta})

    Z = np.stack([s["z"] for s in states], axis=0)
    ages = np.array([s["age"] for s in states])

    # target z*: centroid of mature states (proxy for healthy adult-like gut)
    mature = ages >= args.mature_age
    if mature.sum() < 5:
        mature = ages >= np.quantile(ages, 0.8)
    z_star = torch.tensor(Z[mature].mean(0), dtype=torch.float32, device=device)
    print(f"states={len(states)}  mature states for z*={int(mature.sum())}")

    # PCA (fit on all real states) for a stable 2D canvas
    Zc = Z - Z.mean(0, keepdims=True)
    U, S, Vt = np.linalg.svd(Zc, full_matrices=False)
    pca = Vt[:2]  # (2, d)
    proj = lambda z_np: (z_np - Z.mean(0)) @ pca.T

    # pick a demo subject: long timeline, starts young
    cand = [(sub, tps) for sub, tps in timelines.items() if len(tps) >= args.steps + 1]
    cand.sort(key=lambda kv: kv[1][0].age)
    demo_subject, demo_tps = cand[0]
    print(f"demo subject={demo_subject} ({len(demo_tps)} timepoints, start age={demo_tps[0].age})")

    with h5py.File(args.prokbert, "r") as f:
        emb_group = f["embeddings"]
        z0 = encode_one(online, demo_tps[0].otus, emb_group, resolver, device, cache)

    # ---- helpers ----
    def base_action(dt_days):
        """Subject's fixed context + a given dt; feeding left at observed value."""
        # use the first transition's metadata template
        from scripts.jepa.data import Transition
        t = Transition(
            subject=demo_subject, otus_t=[], otus_tp1=[],
            age_t=0, age_tp1=dt_days, dt=dt_days, meta_t=demo_tps[0].meta,
        )
        return torch.tensor(av.transform_one(t), dtype=torch.float32, device=device)

    def rollout(z_start, action_vec, steps):
        zs = [z_start]
        z = z_start
        for _ in range(steps):
            a = action_vec.unsqueeze(0) if use_action else None
            z = predictor(z.unsqueeze(0), a)[0].detach()
            zs.append(z)
        return torch.stack(zs, 0)

    # ---- 1. FORECAST under observed (median dt) action ----
    median_dt = float(np.median([t.dt for t in transitions]))
    a_obs = base_action(median_dt)
    traj_forecast = rollout(z0, a_obs, args.steps).cpu().numpy()

    # real future of the demo subject
    real_future = np.stack([s["z"] for s in states if s["subject"] == demo_subject], 0)

    # ---- 2. WHAT-IF: flip feeding one-hot ----
    amask = actionable_mask(av)
    off = len(av.NUMERIC)
    milk_slice = None
    o = off
    for cat in av.CATEGORICAL:
        k = len(av.vocab[cat])
        if cat == "milk":
            milk_slice = slice(o, o + k)
        o += k
    whatifs = {}
    if use_action and milk_slice is not None and (milk_slice.stop - milk_slice.start) >= 2:
        for j, label in enumerate(av.vocab["milk"]):
            a_cf = a_obs.clone()
            a_cf[milk_slice] = 0.0
            a_cf[milk_slice.start + j] = 1.0
            whatifs[label] = rollout(z0, a_cf, args.steps).cpu().numpy()

    # ---- 3. PLAN: optimise actionable dims to reach z* ----
    planned_traj, plan_summary = None, ""
    if use_action:
        a_var = a_obs.clone().requires_grad_(True)
        mask_t = torch.tensor(amask, device=device)
        opt = torch.optim.Adam([a_var], lr=0.05)
        for it in range(300):
            opt.zero_grad()
            # keep non-actionable dims fixed to a_obs
            a_eff = torch.where(mask_t, a_var, a_obs)
            z = z0
            for _ in range(args.steps):
                z = predictor(z.unsqueeze(0), a_eff.unsqueeze(0))[0]
            loss = ((z - z_star) ** 2).mean()
            loss.backward()
            opt.step()
        a_eff = torch.where(mask_t, a_var, a_obs).detach()
        planned_traj = rollout(z0, a_eff, args.steps).cpu().numpy()
        # decode recommended feeding
        if milk_slice is not None:
            probs = torch.softmax(a_eff[milk_slice], 0).cpu().numpy()
            rec = av.vocab["milk"][int(probs.argmax())]
            plan_summary = f"recommended feeding={rec}  | planned dt={a_eff[0].item()*av.dt_std + av.dt_mean:.0f}d"
        print("PLAN:", plan_summary)

    # ---- plot ----
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 8))
    P = proj(Z)
    ax.scatter(P[:, 0], P[:, 1], c=ages, cmap="viridis", s=10, alpha=0.35, label="real states (age)")
    zs_star = proj(z_star.cpu().numpy()[None])[0]
    ax.scatter(*zs_star, marker="*", s=600, c="gold", edgecolor="k", zorder=5, label="z* healthy/mature")

    pf = proj(traj_forecast)
    ax.plot(pf[:, 0], pf[:, 1], "-o", c="tab:blue", lw=2, label="forecast (no intervention)")
    p0 = proj(z0.cpu().numpy()[None])[0]
    ax.scatter(*p0, marker="s", s=160, c="red", edgecolor="k", zorder=6, label="start (dysbiotic)")

    rf = proj(real_future)
    ax.plot(rf[:, 0], rf[:, 1], "--", c="gray", lw=1.5, alpha=0.8, label="real future (this child)")

    for label, tr in whatifs.items():
        pw = proj(tr)
        ax.plot(pw[:, 0], pw[:, 1], ":", lw=1.5, alpha=0.7, label=f"what-if: {label}")

    if planned_traj is not None:
        pp = proj(planned_traj)
        ax.plot(pp[:, 0], pp[:, 1], "-o", c="crimson", lw=2.5, zorder=4, label="PLAN -> z*")

    ax.set_title("Microbiome-JEPA: forecast, counterfactuals & planned intervention\n" + plan_summary)
    ax.set_xlabel("latent PC1"); ax.set_ylabel("latent PC2")
    ax.legend(loc="best", fontsize=8)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fig.tight_layout(); fig.savefig(args.out, dpi=150)
    print(f"saved -> {args.out}")


if __name__ == "__main__":
    main()
