"""
app.py - Interactive Microbiome-JEPA demo (Streamlit).

A "gut microbiome flight simulator": pick an infant, move the intervention
sliders (feeding type, time horizon), and watch the world model roll the gut
forward in latent space LIVE. Hit "Plan" to let the model prescribe the
feeding that steers fastest toward a healthy/mature target z*.

Run:
    streamlit run scripts/jepa/app.py -- --jepa data/model/microbiome_jepa.pt

(Everything after `--` is passed to the script.)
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
import streamlit as st

from scripts import utils as shared_utils
from scripts.rollout.core import EmbeddingCache
from scripts.jepa.data import build_timelines, build_transitions, ActionVectorizer, Transition
from scripts.jepa.jepa import Predictor, encode_states, otu_lists_to_batch, build_encoder, infer_encoder_dims
from scripts.jepa.train_jepa import build_resolver


def _args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jepa", default="data/model/microbiome_jepa.pt")
    ap.add_argument("--prokbert", default=shared_utils.PROKBERT_PATH)
    ap.add_argument("--mature-age", type=float, default=730.0)
    # streamlit passes its own args; parse only known
    known, _ = ap.parse_known_args()
    return known


@st.cache_resource
def load_everything(jepa_path, prokbert_path, mature_age):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(jepa_path, map_location="cpu")
    dims = ckpt.get("encoder_dims") or infer_encoder_dims(ckpt["online_state_dict"])
    online = build_encoder(dims)
    online.load_state_dict(ckpt["online_state_dict"], strict=True)
    online.to(device).eval()

    av = ActionVectorizer()
    avd = ckpt["action_vectorizer"]
    av.vocab, av.dt_mean, av.dt_std, av.dim = avd["vocab"], avd["dt_mean"], avd["dt_std"], avd["dim"]
    av._fitted = True
    use_action = ckpt.get("use_action", True)
    action_dim = av.dim if use_action else 0
    predictor = Predictor(d_model=dims["d_model"], action_dim=action_dim).to(device)
    predictor.load_state_dict(ckpt["predictor_state_dict"])
    predictor.eval()

    timelines = build_timelines()
    transitions = build_transitions(timelines)
    resolver = build_resolver(transitions)
    cache = EmbeddingCache(max_items=300000)

    states = []
    with h5py.File(prokbert_path, "r") as f:
        emb_group = f["embeddings"]
        for subject, tps in timelines.items():
            for tp in tps:
                x1, mask, _ = otu_lists_to_batch([tp.otus], emb_group, resolver, device, emb_cache=cache)
                if not bool(mask.any()):
                    continue
                z = encode_states(online, x1, mask, no_grad=True)[0]
                states.append({"subject": subject, "age": tp.age, "z": z.cpu().numpy(),
                               "meta": tp.meta, "otus": tp.otus})

    Z = np.stack([s["z"] for s in states])
    ages = np.array([s["age"] for s in states])
    mature = ages >= mature_age
    if mature.sum() < 5:
        mature = ages >= np.quantile(ages, 0.8)
    z_star = Z[mature].mean(0)

    Zmean = Z.mean(0)
    _, _, Vt = np.linalg.svd(Z - Zmean, full_matrices=False)
    pca = Vt[:2]
    return dict(device=device, online=online, predictor=predictor, av=av, use_action=use_action,
                timelines=timelines, states=states, Z=Z, ages=ages, z_star=z_star,
                Zmean=Zmean, pca=pca)


def proj(z_np, B):
    return (np.atleast_2d(z_np) - B["Zmean"]) @ B["pca"].T


def make_action(B, feeding, dt_days, subject_meta):
    meta = dict(subject_meta); meta["milk"] = feeding
    t = Transition(subject="x", otus_t=[], otus_tp1=[], age_t=0, age_tp1=dt_days,
                   dt=dt_days, meta_t=meta)
    return torch.tensor(B["av"].transform_one(t), dtype=torch.float32, device=B["device"])


def rollout(B, z0, action_vec, steps):
    zs, z = [z0], z0
    for _ in range(steps):
        a = action_vec.unsqueeze(0) if B["use_action"] else None
        z = B["predictor"](z.unsqueeze(0), a)[0].detach()
        zs.append(z)
    return torch.stack(zs, 0).cpu().numpy()


def main():
    args = _args()
    st.set_page_config(page_title="Microbiome-JEPA", layout="wide")
    st.title("🦠 Microbiome-JEPA — gut flight simulator & intervention planner")

    if not os.path.exists(args.jepa):
        st.error(f"Trained model not found: {args.jepa}. Train it first with train_jepa.py.")
        return

    B = load_everything(args.jepa, args.prokbert, args.mature_age)
    av = B["av"]

    subjects = sorted({s["subject"] for s in B["states"]})
    with st.sidebar:
        st.header("Patient & intervention")
        subject = st.selectbox("Infant (subject)", subjects)
        feeding_opts = av.vocab.get("milk", []) or ["(none)"]
        feeding = st.selectbox("Feeding intervention", feeding_opts)
        dt_days = st.slider("Time step (days)", 15, 180, 60, 15)
        steps = st.slider("Horizon (steps)", 2, 16, 8)
        do_plan = st.button("🎯 Plan optimal feeding → healthy z*")

    subj_states = [s for s in B["states"] if s["subject"] == subject]
    subj_states.sort(key=lambda s: s["age"])
    start = subj_states[0]
    z0 = torch.tensor(start["z"], dtype=torch.float32, device=B["device"])

    a_user = make_action(B, feeding, dt_days, start["meta"])
    traj = rollout(B, z0, a_user, steps)
    real_future = np.stack([s["z"] for s in subj_states])

    # optional planning
    planned, rec = None, None
    if do_plan and B["use_action"]:
        z_star = torch.tensor(B["z_star"], dtype=torch.float32, device=B["device"])
        # actionable = dt + milk one-hot
        amask = np.zeros(av.dim, dtype=bool); amask[0] = True
        off = len(av.NUMERIC); milk_slice = None; o = off
        for cat in av.CATEGORICAL:
            k = len(av.vocab[cat])
            if cat == "milk":
                amask[o:o + k] = True; milk_slice = slice(o, o + k)
            o += k
        a_var = a_user.clone().requires_grad_(True)
        mask_t = torch.tensor(amask, device=B["device"])
        opt = torch.optim.Adam([a_var], lr=0.05)
        for _ in range(300):
            opt.zero_grad()
            a_eff = torch.where(mask_t, a_var, a_user)
            z = z0
            for _ in range(steps):
                z = B["predictor"](z.unsqueeze(0), a_eff.unsqueeze(0))[0]
            (((z - z_star) ** 2).mean()).backward()
            opt.step()
        a_eff = torch.where(mask_t, a_var, a_user).detach()
        planned = rollout(B, z0, a_eff, steps)
        if milk_slice is not None:
            probs = torch.softmax(a_eff[milk_slice], 0).cpu().numpy()
            rec = av.vocab["milk"][int(probs.argmax())]

    # plot
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 7))
    P = proj(B["Z"], B)
    sc = ax.scatter(P[:, 0], P[:, 1], c=B["ages"], cmap="viridis", s=10, alpha=0.3)
    plt.colorbar(sc, ax=ax, label="age (days)")
    zs = proj(B["z_star"], B)[0]
    ax.scatter(*zs, marker="*", s=600, c="gold", edgecolor="k", zorder=5, label="z* healthy/mature")
    p0 = proj(start["z"], B)[0]
    ax.scatter(*p0, marker="s", s=160, c="red", edgecolor="k", zorder=6, label="start")
    pf = proj(traj, B)
    ax.plot(pf[:, 0], pf[:, 1], "-o", c="tab:blue", lw=2, label=f"forecast ({feeding})")
    rf = proj(real_future, B)
    ax.plot(rf[:, 0], rf[:, 1], "--", c="gray", lw=1.5, alpha=0.8, label="real future")
    if planned is not None:
        pp = proj(planned, B)
        ax.plot(pp[:, 0], pp[:, 1], "-o", c="crimson", lw=2.5, zorder=4, label="PLAN → z*")
    ax.set_xlabel("latent PC1"); ax.set_ylabel("latent PC2"); ax.legend(fontsize=8)
    st.pyplot(fig)

    c1, c2, c3 = st.columns(3)
    c1.metric("Infant", subject)
    c2.metric("Distance start → z*", f"{np.linalg.norm(start['z'] - B['z_star']):.3f}")
    end_d = np.linalg.norm(traj[-1] - B["z_star"])
    c3.metric(f"After {steps} steps → z*", f"{end_d:.3f}")
    if rec:
        st.success(f"🎯 Recommended feeding to reach a healthy gut fastest: **{rec}**")


# Streamlit re-executes this script top-to-bottom on every interaction.
main()
