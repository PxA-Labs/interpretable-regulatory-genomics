"""CIM: Composition-Invariant Motif-syntax model (experiment 39).

Precommitted design and rules: docs/research/cim_model_plan.md. Nothing here applies a rule;
training/evaluation scripts in hf_jobs/39-cim/ do.

Architecture (fixed in the plan, section 2):
- Strand-symmetric motif scanning: 128 filters of width 19, first 64 seeded from JASPAR log-odds
  (seeds supplied by the caller; selection from training data only).
- Composition standardisation: per motif and per sequence, z = (max - mean) / (std + eps) of the
  sequence's own scores. Invariance to score-level composition shifts is by construction.
- Head: exact decomposition  logit = b + sum_m w_m z_m + sum_{r=1..R} (a_r . z)(b_r . z), R = 8.
  term_contributions() returns the named per-term values for any batch.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

_EPS = 1e-6


def reverse_complement_onehot(x: torch.Tensor) -> torch.Tensor:
    """x: (B, 4, L) one-hot in ACGT channel order -> reverse-complement (B, 4, L)."""
    # A<->T (channels 0,3), C<->G (channels 1,2)
    comp = x[:, [3, 2, 1, 0], :]
    return comp.flip(dims=[2])


class CIM(nn.Module):
    def __init__(
        self,
        seq_len: int = 1000,
        n_motifs: int = 128,
        motif_width: int = 19,
        n_seeded: int = 64,
        rank: int = 8,
        seed_logodds: torch.Tensor | None = None,
    ):
        """seed_logodds: (n_seeded, 4, motif_width) JASPAR log-odds tensors, ACGT order.
        Free filters are initialised with the empirical std of the seed scores."""
        super().__init__()
        self.seq_len = seq_len
        self.n_motifs = n_motifs
        self.motif_width = motif_width
        self.n_seeded = n_seeded
        self.rank = rank

        self.motif = nn.Conv1d(4, n_motifs, motif_width, bias=True)
        with torch.no_grad():
            if seed_logodds is not None:
                assert seed_logds_shape_ok(seed_logodds, n_seeded, motif_width)
                init = torch.zeros(n_motifs, 4, motif_width)
                init[:n_seeded] = seed_logodds
                sd = seed_logodds.std().item()
            else:
                init = torch.randn(n_motifs, 4, motif_width) * 0.1
                sd = 0.1
            self.motif.weight.copy_(init)
            self.motif.bias.zero_()  # bias cancels in the standardisation; kept at 0
            self.motif.weight.data[n_seeded:] *= max(sd, 0.05) / self.motif.weight.data[n_seeded:].std(
                dim=(1, 2), keepdim=True
            ).clamp_min(1e-8)

        if seed_logodds is not None:
            self.register_buffer("seed_anchor", seed_logodds.clone().detach())
        self.w = nn.Parameter(torch.zeros(n_motifs))
        self.a = nn.Parameter(torch.zeros(rank, n_motifs) * 0.01)
        self.bv = nn.Parameter(torch.zeros(rank, n_motifs) * 0.01)
        self.bias = nn.Parameter(torch.zeros(1))

    # -- scanning and standardisation ------------------------------------
    def scores(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, 4, L) -> strand-symmetric scores (B, M, L)."""
        s = self.motif(x)
        s_rc = self.motif(reverse_complement_onehot(x)).flip(dims=[2])
        return torch.maximum(s, s_rc)

    def features(self, x: torch.Tensor) -> torch.Tensor:
        """Composition-standardised features z: (B, M)."""
        s = self.scores(x)  # (B, M, L)
        mx = s.max(dim=2).values
        mean = s.mean(dim=2)
        std = s.std(dim=2)
        return (mx - mean) / (std + _EPS)

    # -- head with exact decomposition -------------------------------------
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.features(x)
        return self.logit_from_z(z).squeeze(-1)

    def logit_from_z(self, z: torch.Tensor) -> torch.Tensor:
        """z: (B, M) -> logits (B, 1). Exact sum of named terms."""
        lin = z @ self.w  # (B,)
        pair = ((z @ self.a.T) * (z @ self.bv.T)).sum(dim=1)  # (B,) sum over rank terms
        return (self.bias + lin + pair).unsqueeze(-1)

    def term_contributions(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """Named contributions for a batch: bias, per-motif linear terms, per-rank pair terms.
        The logit equals bias + sum(linear) + sum(pair) exactly."""
        z = self.features(x)
        linear = z * self.w  # (B, M)
        pa = z @ self.a.T  # (B, R)
        pb = z @ self.bv.T  # (B, R)
        pair = pa * pb  # (B, R)
        return {"bias": self.bias.expand(z.shape[0]), "linear": linear, "pair": pair}


    def seed_anchor_loss(self, weight: float = 1.0) -> torch.Tensor:
            """L2 pull of the seeded filters toward their JASPAR seeds (keeps names meaningful; rule R3).
            Zero if no seeds were supplied. Call inside train_step when weight > 0."""
            if not hasattr(self, "seed_anchor"):
                return self.motif.weight.sum() * 0.0
            return weight * ((self.motif.weight[: self.n_seeded] - self.seed_anchor) ** 2).mean()


def seed_logds_shape_ok(t: torch.Tensor, n_seeded: int, width: int) -> bool:
    return t.dim() == 3 and t.shape[0] == n_seeded and t.shape[1] == 4 and t.shape[2] == width


def pfm_to_logodds(pfm: torch.Tensor, pseudocount: float = 0.1) -> torch.Tensor:
    """pfm: (4, W) counts in ACGT order -> log-odds against a uniform background, (4, W)."""
    pwm = (pfm + pseudocount) / (pfm + pseudocount).sum(dim=0, keepdim=True)
    return torch.log(pwm / 0.25)


def train_step(model: CIM, x: torch.Tensor, y: torch.Tensor, optimiser, seed_anchor_weight: float = 1.0) -> float:
    """One BCE step on a batch; returns the loss. x: (B, 4, L) one-hot, y: (B,) float.
    seed_anchor_weight > 0 adds the R3 anchor penalty."""
    model.train()
    # reverse-complement augmentation: half the batch scored on its reverse complement
    flip = torch.rand(x.shape[0]) < 0.5
    x_in = x.clone()
    x_in[flip] = reverse_complement_onehot(x[flip])
    logits = model(x_in)
    loss = F.binary_cross_entropy_with_logits(logits, y) + model.seed_anchor_loss(seed_anchor_weight)
    optimiser.zero_grad()
    loss.backward()
    optimiser.step()
    return loss.item()


@torch.no_grad()
def predict(model: CIM, x: torch.Tensor) -> torch.Tensor:
    """Strand-symmetric probabilities (average of both strand passes)."""
    model.eval()
    p1 = torch.sigmoid(model(x))
    p2 = torch.sigmoid(model(reverse_complement_onehot(x)))
    return 0.5 * (p1 + p2)
