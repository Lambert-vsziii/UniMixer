"""
UniMixer: Unifying Context and Latent Distribution Tokens
         for Generative Watch Time Prediction

Minimal single-file implementation containing only the model architecture.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributions as D


# ======================================================================
# Building Blocks
# ======================================================================

class FeedForward(nn.Module):
    def __init__(self, dim_in: int, dim_hidden: int, dropout: float = 0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim_in, dim_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_hidden, dim_in),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class UniMixerBlock(nn.Module):
    """Token Mixing + Channel Mixing with pre-norm residual connections."""

    def __init__(self, num_tokens: int, dim: int,
                 token_mlp_dim: int, channel_mlp_dim: int,
                 dropout: float = 0.0):
        super().__init__()
        self.ln_token = nn.LayerNorm(dim)
        self.ln_channel = nn.LayerNorm(dim)
        self.token_mixing = FeedForward(num_tokens, token_mlp_dim, dropout)
        self.channel_mixing = FeedForward(dim, channel_mlp_dim, dropout)

    def forward(self, x):
        # Token Mixing: [B, S, D] -> transpose -> MLP along S -> transpose back
        y = self.ln_token(x).transpose(1, 2)       # [B, D, S]
        y = self.token_mixing(y).transpose(1, 2)    # [B, S, D]
        x = x + y

        # Channel Mixing: MLP along D for each token
        x = x + self.channel_mixing(self.ln_channel(x))
        return x


# ======================================================================
# UniMixer
# ======================================================================

class UniMixer(nn.Module):
    """Exponential-Log-Normal mixture model with token mixing.

    Parameters
    ----------
    input_dim : int
        Dimension of the input feature vector (output of your backbone).
    hidden_dim : int
        Hidden dimension D used throughout the model.
    num_components : int
        Number K of Log-Normal mixture components.
    mixer_layers : int
        Number of stacked UniMixer blocks L.
    token_mlp_dim : int
        Hidden size of the token-mixing MLP.
    mixer_dropout : float
        Dropout rate inside mixer blocks.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 128,
        num_components: int = 10,
        mixer_layers: int = 2,
        token_mlp_dim: int = 64,
        mixer_dropout: float = 0.1,
    ):
        super().__init__()
        self.num_components = num_components
        K = num_components

        # Context token projection (Eq. 7)
        self.context_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.LayerNorm(hidden_dim),
        )

        # Learnable component tokens z_1 ... z_K
        self.component_tokens = nn.Parameter(torch.randn(1, K, hidden_dim))
        nn.init.normal_(self.component_tokens, mean=0.0, std=0.01)

        # Stacked UniMixer blocks
        self.mixer = nn.Sequential(*[
            UniMixerBlock(
                num_tokens=1 + K,
                dim=hidden_dim,
                token_mlp_dim=token_mlp_dim,
                channel_mlp_dim=hidden_dim * 2,
                dropout=mixer_dropout,
            )
            for _ in range(mixer_layers)
        ])
        self.mixer_ln = nn.LayerNorm(hidden_dim)

        # Exponential branch — parameters from input directly
        self.lambda_head = nn.Sequential(nn.Linear(input_dim, 1), nn.Softplus())
        self.exp_weight_head = nn.Linear(input_dim, 1)

        # Log-Normal branch — parameters from fused component tokens
        self.logn_mu_head = nn.Sequential(
            nn.Linear(hidden_dim, 32), nn.ReLU(), nn.Linear(32, 1),
        )
        self.logn_sigma_head = nn.Sequential(
            nn.Linear(hidden_dim, 32), nn.ReLU(), nn.Linear(32, 1), nn.Softplus(),
        )
        self.logn_weight_head = nn.Linear(hidden_dim, 1)

    def forward(self, h: torch.Tensor):
        """
        Parameters
        ----------
        h : Tensor[B, input_dim]
            Hidden representation from any upstream backbone.

        Returns
        -------
        pi_logits   : Tensor[B, 1+K]   mixture logits
        lambda_     : Tensor[B, 1]      exponential rate (positive)
        logn_mu     : Tensor[B, K]      log-normal mu
        logn_sigma  : Tensor[B, K]      log-normal sigma (positive)
        """
        B = h.size(0)

        # --- Exponential branch ---
        lambda_ = self.lambda_head(h) + 1e-6               # [B, 1]
        pi_exp = self.exp_weight_head(h)                    # [B, 1]

        # --- Distribution tokenisation ---
        ctx = self.context_proj(h).unsqueeze(1)             # [B, 1, D]
        comp = self.component_tokens.expand(B, -1, -1)      # [B, K, D]
        tokens = torch.cat([ctx, comp], dim=1)               # [B, 1+K, D]

        # --- UniMixer fusion ---
        tokens = self.mixer_ln(self.mixer(tokens))
        comp_out = tokens[:, 1:, :]                          # [B, K, D]

        # --- Log-Normal parameter heads ---
        logn_mu    = self.logn_mu_head(comp_out).squeeze(-1)            # [B, K]
        logn_sigma = self.logn_sigma_head(comp_out).squeeze(-1) + 1e-6  # [B, K]
        pi_logn    = self.logn_weight_head(comp_out).squeeze(-1)        # [B, K]

        pi_logits = torch.cat([pi_exp, pi_logn], dim=1)     # [B, 1+K]
        return pi_logits, lambda_, logn_mu, logn_sigma

    def compute_loss(self, y: torch.Tensor, pi_logits, lambda_, logn_mu, logn_sigma,
                     alpha=1.0, beta=1.0, eps=1e-8):
        """Combined loss = NLL + alpha * Regression + beta * Entropy."""
        y = y.view(-1).clamp_min(0.0)
        B = y.size(0)

        # NLL — Exponential
        log_p_exp = D.Exponential(lambda_.view(-1)).log_prob(y).view(B, 1)

        # NLL — Log-Normal
        y_pos = y.clamp_min(eps)
        log_y = torch.log(y_pos).unsqueeze(1)                              # [B, 1]
        log_p_logn = D.Normal(logn_mu, logn_sigma).log_prob(log_y) - log_y  # [B, K]
        log_p_logn = torch.where(
            (y <= eps).unsqueeze(1), torch.full_like(log_p_logn, -1e30), log_p_logn
        )

        # Mixture NLL (log-sum-exp)
        log_mix = F.log_softmax(pi_logits, dim=1)
        log_p_all = torch.cat([log_p_exp, log_p_logn], dim=1)
        nll = -torch.logsumexp(log_mix + log_p_all, dim=1).mean()

        # Regression loss (log-space MAE)
        pi = F.softmax(pi_logits, dim=1)
        exp_mean  = 1.0 / lambda_                                      # [B, 1]
        logn_mean = torch.exp(logn_mu + 0.5 * logn_sigma ** 2)         # [B, K]
        pred = (pi * torch.cat([exp_mean, logn_mean], dim=1)).sum(1, keepdim=True)
        reg = F.l1_loss(torch.log1p(pred.clamp_min(eps)), torch.log1p(y.view(-1, 1)))

        # Entropy regularisation
        ent = (pi * torch.log(pi + 1e-6)).sum(1).mean()

        return nll + alpha * reg + beta * ent, nll, reg, ent

    @torch.no_grad()
    def predict(self, h: torch.Tensor) -> torch.Tensor:
        """Return E[t | x]."""
        pi_logits, lambda_, logn_mu, logn_sigma = self.forward(h)
        pi = F.softmax(pi_logits, dim=1)
        exp_mean  = 1.0 / lambda_
        logn_mean = torch.exp(logn_mu + 0.5 * logn_sigma ** 2)
        return (pi * torch.cat([exp_mean, logn_mean], dim=1)).sum(dim=1)


# ======================================================================
# Quick sanity check
# ======================================================================

if __name__ == "__main__":
    B, D = 32, 128
    model = UniMixer(input_dim=D, hidden_dim=128, num_components=10, mixer_layers=2)
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")

    h = torch.randn(B, D)                          # simulated backbone output
    y = torch.exp(torch.randn(B) * 0.8 + 2.0)     # simulated watch time

    pi, lam, mu, sigma = model(h)
    loss, nll, reg, ent = model.compute_loss(y, pi, lam, mu, sigma)
    pred = model.predict(h)

    print(f"pi_logits  : {pi.shape}")       # [32, 11]
    print(f"lambda     : {lam.shape}")      # [32, 1]
    print(f"logn_mu    : {mu.shape}")       # [32, 10]
    print(f"logn_sigma : {sigma.shape}")    # [32, 10]
    print(f"loss={loss.item():.4f}  nll={nll.item():.4f}  reg={reg.item():.4f}  ent={ent.item():.4f}")
    print(f"pred       : {pred.shape}, mean={pred.mean().item():.2f}")
