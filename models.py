"""
Model components for privacy-preserving split LLM inference (v2).

Architecture:
    - SplitAutoEncoder: 2-layer encoder/decoder with SiLU (matching Qwen2.5)
    - GradientReversalLayer: flips gradients for adversarial training
    - TokenAdversary: predicts input tokens from z (training)
    - PostHocAttacker: stronger attacker for evaluation
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Function


# =============================================================================
#  Gradient Reversal Layer
# =============================================================================

class _GradientReversalFn(Function):
    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam
        return x.clone()

    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.lam * grad_output, None


class GradientReversalLayer(nn.Module):
    def __init__(self, lam=1.0):
        super().__init__()
        self.lam = lam

    def set_lambda(self, lam):
        self.lam = lam

    def forward(self, x):
        return _GradientReversalFn.apply(x, self.lam)


# =============================================================================
#  Split AutoEncoder (2-layer, SiLU activation matching Qwen2.5)
# =============================================================================

class SplitAutoEncoder(nn.Module):
    """
    2-layer encoder and decoder with SiLU activation (matching Qwen2.5).

    Architecture:
        Encoder: H -> H -> bottleneck_dim   (two linear + SiLU + LayerNorm)
        Decoder: bottleneck_dim -> H -> H    (two linear + SiLU + LayerNorm)

    Args:
        hidden_size: model hidden dim (896 for Qwen2.5-0.5B)
        bottleneck_dim: compressed representation size
    """

    def __init__(self, hidden_size=896, bottleneck_dim=64):
        super().__init__()
        self.hidden_size = hidden_size
        self.bottleneck_dim = bottleneck_dim

        # Encoder: H -> H -> bn
        self.encoder = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.SiLU(),
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, bottleneck_dim),
        )

        # Decoder: bn -> H -> H
        self.decoder = nn.Sequential(
            nn.Linear(bottleneck_dim, hidden_size),
            nn.SiLU(),
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, hidden_size),
        )

    def encode(self, h):
        """h: [B, S, H] -> z: [B, S, bn]"""
        return self.encoder(h)

    def decode(self, z):
        """z: [B, S, bn] -> h_hat: [B, S, H]"""
        return self.decoder(z)

    def forward(self, h):
        z = self.encode(h)
        h_hat = self.decode(z)
        return h_hat, z


# =============================================================================
#  Token Adversary (training)
# =============================================================================

class TokenAdversary(nn.Module):
    """
    Predicts input token IDs from bottleneck z during training.
    """

    def __init__(self, bottleneck_dim=64, vocab_size=151936,
                 hidden_dim=512, num_layers=2):
        super().__init__()

        layers = []
        in_dim = bottleneck_dim
        for _ in range(num_layers):
            layers.extend([
                nn.Linear(in_dim, hidden_dim),
                nn.SiLU(),
                nn.LayerNorm(hidden_dim),
            ])
            in_dim = hidden_dim
        self.backbone = nn.Sequential(*layers)
        self.head = nn.Linear(hidden_dim, vocab_size)

    def forward(self, z):
        return self.head(self.backbone(z))


# =============================================================================
#  Post-hoc Attacker (evaluation, stronger than training adversary)
# =============================================================================

class PostHocAttacker(nn.Module):
    """
    Stronger attacker for evaluation. Larger and with dropout.
    """

    def __init__(self, bottleneck_dim=64, vocab_size=151936,
                 hidden_dim=1024, num_layers=3):
        super().__init__()

        layers = []
        in_dim = bottleneck_dim
        for _ in range(num_layers):
            layers.extend([
                nn.Linear(in_dim, hidden_dim),
                nn.SiLU(),
                nn.LayerNorm(hidden_dim),
                nn.Dropout(0.1),
            ])
            in_dim = hidden_dim
        self.backbone = nn.Sequential(*layers)
        self.head = nn.Linear(hidden_dim, vocab_size)

    def forward(self, z):
        return self.head(self.backbone(z))