"""
jepa.py - Microbiome-JEPA core: differentiable set encoder, action-conditioned
latent predictor, EMA target encoder, and the JEPA / anti-collapse losses.

Design (I-JEPA style, adapted to microbial community sets):
  - Encoder f_theta  : OTU set -> latent state z   (reuses the pretrained
                       MicrobiomeTransformer weights; masked mean-pool readout)
  - Target  f_theta_bar : EMA copy of f_theta, stop-grad, produces the
                       prediction targets
  - Predictor g_phi  : (z_t, a_t) -> z_hat_{t+1}    (FiLM action conditioning)
  - Loss             : smooth_l1(z_hat, sg(z_target_next))
                       + VICReg variance/covariance (anti-collapse)
                       + optional masked-set self-prediction (keeps the encoder
                         grounded when unfrozen in phase 3)
"""

import copy
import os
import sys
from typing import List, Optional, Tuple

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import torch
import torch.nn as nn
import torch.nn.functional as F

from scripts.rollout.core import _otu_ids_to_padded_batch  # padded OTU emb batch
from model import MicrobiomeTransformer


# ---------------------------------------------------------------------------
# Robust encoder loading (infer dims from the checkpoint, load strict=True)
# ---------------------------------------------------------------------------
def infer_encoder_dims(state_dict: dict) -> dict:
    """Recover (d_model, num_layers, dim_feedforward, nhead) from a checkpoint
    so we never silently mis-load with wrong hyperparameters."""
    sd = state_dict
    d_model = sd["input_projection_type1.weight"].shape[0]
    in1 = sd["input_projection_type1.weight"].shape[1]
    in2 = sd["input_projection_type2.weight"].shape[1]
    layer_ids = set()
    for k in sd:
        if k.startswith("transformer.layers."):
            layer_ids.add(int(k.split(".")[2]))
    num_layers = max(layer_ids) + 1 if layer_ids else 1
    dim_ff = sd["transformer.layers.0.linear1.weight"].shape[0]
    nhead = next((h for h in (5, 8, 4, 2, 1) if d_model % h == 0), 1)
    return {
        "input_dim_type1": in1, "input_dim_type2": in2, "d_model": d_model,
        "num_layers": num_layers, "dim_feedforward": dim_ff, "nhead": nhead,
    }


def build_encoder(dims: dict, dropout: float = 0.1) -> "MicrobiomeTransformer":
    return MicrobiomeTransformer(
        input_dim_type1=dims["input_dim_type1"],
        input_dim_type2=dims["input_dim_type2"],
        d_model=dims["d_model"],
        nhead=dims["nhead"],
        num_layers=dims["num_layers"],
        dim_feedforward=dims["dim_feedforward"],
        dropout=dropout,
    )


def load_encoder(checkpoint_path: str, device) -> Tuple["MicrobiomeTransformer", dict]:
    """Load the pretrained encoder with dims inferred from the weights.
    Loads strict=True so any architecture mismatch is a hard error, not silent."""
    ckpt = torch.load(checkpoint_path, map_location="cpu")
    sd = ckpt.get("model_state_dict", ckpt.get("online_state_dict", ckpt))
    dims = infer_encoder_dims(sd)
    model = build_encoder(dims)
    model.load_state_dict(sd, strict=True)
    model.to(device).eval()
    print(f"encoder loaded: {dims}")
    return model, dims


# ---------------------------------------------------------------------------
# Encoder readout (differentiable; mirrors compute_embedding_from_otus pooling)
# ---------------------------------------------------------------------------
def encode_states(
    model,
    x1: torch.Tensor,      # (B, L, OTU_EMB)  padded OTU embeddings
    mask: torch.Tensor,    # (B, L) bool, True = real token
    *,
    no_grad: bool = False,
) -> torch.Tensor:
    """Run the MicrobiomeTransformer encoder and masked-mean-pool to a state z.

    Returns (B, d_model). Set no_grad=True for the target encoder / frozen phase.
    """
    ctx = torch.no_grad() if no_grad else torch.enable_grad()
    with ctx:
        h = model.input_projection_type1(x1)                 # (B, L, d_model)
        h = model.transformer(h, src_key_padding_mask=~mask) # (B, L, d_model)
        m = mask.unsqueeze(-1).float()
        denom = m.sum(dim=1).clamp_min(1.0)
        z = (h * m).sum(dim=1) / denom                       # (B, d_model)
    return z


def otu_lists_to_batch(otu_id_lists, emb_group, resolver, device, *, emb_cache=None):
    """Thin wrapper around the repo's padded-batch builder."""
    return _otu_ids_to_padded_batch(otu_id_lists, emb_group, resolver, device, emb_cache=emb_cache)


# ---------------------------------------------------------------------------
# Action-conditioned latent predictor
# ---------------------------------------------------------------------------
class Predictor(nn.Module):
    """g_phi: (z_t, a_t) -> z_hat_{t+1}.

    Action conditions the dynamics through FiLM (feature-wise scale/shift),
    plus a residual MLP. Predicts the *delta* by default (residual around z_t),
    which is the right inductive bias for slowly-evolving communities.
    """

    def __init__(self, d_model: int, action_dim: int, hidden: int = 256, residual: bool = True):
        super().__init__()
        self.residual = residual
        self.action_dim = action_dim
        if action_dim > 0:
            self.film = nn.Sequential(
                nn.Linear(action_dim, hidden), nn.GELU(), nn.Linear(hidden, 2 * d_model)
            )
        self.net = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, d_model),
        )

    def forward(self, z: torch.Tensor, a: Optional[torch.Tensor]) -> torch.Tensor:
        h = z
        if self.action_dim > 0 and a is not None:
            scale, shift = self.film(a).chunk(2, dim=-1)
            h = h * (1.0 + scale) + shift
        out = self.net(h)
        return z + out if self.residual else out


# ---------------------------------------------------------------------------
# EMA target encoder
# ---------------------------------------------------------------------------
class EMATarget:
    """Maintains an exponential-moving-average copy of the online encoder."""

    def __init__(self, online_model: nn.Module, decay: float = 0.996):
        self.decay = decay
        self.model = copy.deepcopy(online_model)
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.model.eval()

    @torch.no_grad()
    def update(self, online_model: nn.Module):
        d = self.decay
        for pt, po in zip(self.model.parameters(), online_model.parameters()):
            pt.mul_(d).add_(po.detach(), alpha=1.0 - d)
        for bt, bo in zip(self.model.buffers(), online_model.buffers()):
            bt.copy_(bo)


# ---------------------------------------------------------------------------
# Losses
# ---------------------------------------------------------------------------
def jepa_predict_loss(z_pred: torch.Tensor, z_target: torch.Tensor) -> torch.Tensor:
    """Smooth-L1 in latent space against the stop-grad target."""
    return F.smooth_l1_loss(z_pred, z_target.detach())


def vicreg_loss(
    z: torch.Tensor,
    *,
    std_coef: float = 1.0,
    cov_coef: float = 0.04,
    gamma: float = 1.0,
) -> torch.Tensor:
    """Variance + covariance terms (no invariance term here; that's the
    prediction loss). Prevents representational collapse when the encoder is
    trained/fine-tuned."""
    if z.shape[0] < 2:
        return z.new_zeros(())
    z = z - z.mean(dim=0, keepdim=True)
    std = torch.sqrt(z.var(dim=0) + 1e-4)
    var_loss = torch.mean(F.relu(gamma - std))
    n, d = z.shape
    cov = (z.T @ z) / (n - 1)
    off_diag = cov - torch.diag(torch.diag(cov))
    cov_loss = (off_diag ** 2).sum() / d
    return std_coef * var_loss + cov_coef * cov_loss


def masked_set_loss(
    online_model,
    target: EMATarget,
    x1: torch.Tensor,
    mask: torch.Tensor,
    *,
    drop_frac: float = 0.3,
    rng: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Auxiliary SSL: encode a partial community (random OTU dropout) and
    predict the full-community latent from the EMA target. Keeps the encoder
    grounded in 'what belongs together' when it is unfrozen, using only each
    sample's own OTUs (no global negative pool needed)."""
    B, L = mask.shape
    keep = mask.clone()
    r = torch.rand(B, L, generator=rng, device=x1.device)
    # drop a fraction of *present* tokens
    drop = (r < drop_frac) & mask
    # never drop everything: ensure at least one token remains per row
    fully_dropped = (mask & ~drop).sum(dim=1) == 0
    if fully_dropped.any():
        drop[fully_dropped] = False
    keep = mask & ~drop
    z_partial = encode_states(online_model, x1, keep)
    z_full = encode_states(target.model, x1, mask, no_grad=True)
    return jepa_predict_loss(z_partial, z_full)
