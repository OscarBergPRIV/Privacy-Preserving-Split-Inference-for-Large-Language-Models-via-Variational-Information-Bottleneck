"""
SplitVAE: Variational autoencoder bottleneck for split inference.

Key difference from SplitAutoEncoder:
    - Encoder outputs (mean, logvar) instead of z directly
    - z is sampled via reparameterization: z = mean + eps * exp(0.5 * logvar)
    - KL(q(z|h) || N(0,I)) bounds the information in z

This makes the encoding stochastic: the same token produces different z
each time, preventing deterministic inversion attacks.
"""

import torch
import torch.nn as nn


class SplitVAE(nn.Module):
    """
    Variational autoencoder for split inference bottleneck.

    Encoder: h -> shared_layers -> (z_mean, z_logvar)
    Sample:  z = z_mean + eps * exp(0.5 * z_logvar)
    Decoder: z -> h_hat

    Architecture matches SplitAutoEncoder exactly (same depth, same
    activations, same LayerNorm) except the encoder has two output
    heads instead of one.
    """

    def __init__(self, hidden_size=896, bottleneck_dim=56):
        super().__init__()
        self.hidden_size = hidden_size
        self.bottleneck_dim = bottleneck_dim

        # Encoder shared body (matches SplitAutoEncoder encoder structure)
        self.encoder_body = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.SiLU(),
            nn.LayerNorm(hidden_size),
        )

        # Two output heads: mean and log-variance
        self.fc_mean = nn.Linear(hidden_size, bottleneck_dim)
        self.fc_logvar = nn.Linear(hidden_size, bottleneck_dim)

        # Initialize logvar to produce small initial variance
        # logvar=0 means std=1, logvar=-2 means std≈0.37
        nn.init.zeros_(self.fc_logvar.weight)
        nn.init.constant_(self.fc_logvar.bias, -2.0)

        # Decoder (identical to SplitAutoEncoder decoder)
        self.decoder_net = nn.Sequential(
            nn.Linear(bottleneck_dim, hidden_size),
            nn.SiLU(),
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, hidden_size),
        )

    def encode(self, h):
        """
        Encode hidden states to (mean, logvar).

        Args:
            h: [B, S, H] hidden states from device-side layers
        Returns:
            mean:   [B, S, D] bottleneck mean
            logvar: [B, S, D] bottleneck log-variance (clamped to [-10, 2])
        """
        shared = self.encoder_body(h)
        mean = self.fc_mean(shared)
        logvar = self.fc_logvar(shared)
        # Clamp logvar for numerical stability
        logvar = torch.clamp(logvar, min=-10.0, max=2.0)
        return mean, logvar

    def reparameterize(self, mean, logvar):
        """
        Sample z using the reparameterization trick.
        Always samples (both train and eval) because the transmitted z
        is always stochastic in deployment.

        Args:
            mean:   [B, S, D]
            logvar: [B, S, D]
        Returns:
            z: [B, S, D] sampled bottleneck representation
        """
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mean + eps * std

    def decode(self, z):
        """
        Decode sampled z back to hidden state space.

        Args:
            z: [B, S, D]
        Returns:
            h_hat: [B, S, H]
        """
        return self.decoder_net(z)

    def forward(self, h):
        """
        Full forward pass: encode, sample, decode.

        Returns:
            h_hat:  [B, S, H] reconstructed hidden states
            z:      [B, S, D] sampled bottleneck (what gets transmitted)
            mean:   [B, S, D] bottleneck mean
            logvar: [B, S, D] bottleneck log-variance
        """
        mean, logvar = self.encode(h)
        z = self.reparameterize(mean, logvar)
        h_hat = self.decode(z)
        return h_hat, z, mean, logvar

    @staticmethod
    def kl_loss(mean, logvar):
        """
        KL divergence: KL(q(z|h) || N(0,I)).
        Averaged over batch, positions, and dimensions.

        Returns scalar loss.
        """
        return -0.5 * (1 + logvar - mean.pow(2) - logvar.exp()).mean()