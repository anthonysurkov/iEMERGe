"""
Beta-binomial likelihoods and loss functions for modeling editing
read counts, with optional zero inflation and observation weighting.
"""

import torch


def binom_logprob(
    k: torch.Tensor,
    n: torch.Tensor,
    mu: torch.Tensor,
    log_binom: torch.Tensor | None = None
) -> torch.Tensor:
    """
    Computes binomial log probabilities for k edited reads out of
    n total reads, parameterized by mean mu.

    Accepts precomputed log binomial coefficients to avoid redundant
    computation during training.
    """
    mu = mu.clamp(1e-6, 1 - 1e-6)

    if log_binom is None:
        log_binom = log_choose(n, k)

    return log_binom + k * mu.log() + (n - k) * torch.log1p(-mu)

def log_choose(n: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    """Computes the log binomial coefficient using log-gamma identities."""
    return torch.lgamma(n+1) - torch.lgamma(k+1) - torch.lgamma(n-k+1)

def log_beta(alpha: torch.Tensor, beta: torch.Tensor) -> torch.Tensor:
    """Computes the natural logarithm of the beta function."""
    return torch.lgamma(alpha) + torch.lgamma(beta) - torch.lgamma(alpha+beta)

def betabinom_logprob(
    k: torch.Tensor,
    n: torch.Tensor,
    mu: torch.Tensor,
    phi: torch.Tensor,
    log_binom: torch.Tensor | None = None
) -> torch.Tensor:
    """
    Computes beta-binomial log probabilities for k edited reads out of
    n total reads, parameterized by mean mu and concentration phi.

    Accepts precomputed log binomial coefficients to avoid redundant
    computation during training.
    """
    mu = mu.clamp(min=1e-6, max=1-1e-6)
    phi = phi.clamp_min(1e-6)
    alpha = mu * phi
    beta = (1 - mu) * phi

    if log_binom is None:
        log_binom = log_choose(n, k)

    return (
        log_binom
        + log_beta(k+alpha, n-k+beta)
        - log_beta(alpha, beta)
    )

def calculate_betabinom_loss(
    k: torch.Tensor,
    n: torch.Tensor,
    pi: torch.Tensor | None,
    mu: torch.Tensor,
    phi: torch.Tensor | None,
    sample_weight: torch.Tensor | None = None,
    log_binom: torch.Tensor | None = None
) -> torch.Tensor:
    """
    Computes mean negative log-likelihood under a beta-binomial model,
    optionally incorporating zero inflation through probability pi.

    *pi is deprecated in the most recent modeling and/or the associated paper,
    but is retained here for back-compatibility with models specified under
    src.archive.

    If sample weights are provided, returns the weighted mean
    negative log-likelihood.
    """
    bb_logprob = (
        binom_logprob(k, n, mu, log_binom)
        if phi is None
        else betabinom_logprob(k, n, mu, phi, log_binom)
    )
    if pi is None:
        observation_logprob = bb_logprob
    else:
        pi = pi.clamp(min=1e-6, max=1-1e-6)
        log_bb_component = torch.log1p(-pi) + bb_logprob
        zero_logprob = torch.logaddexp(
            torch.log(pi),
            log_bb_component
        )

        observation_logprob = torch.where(
            k == 0,
            zero_logprob,
            log_bb_component
        )
    per_example_loss = -observation_logprob

    if sample_weight is None:
        return per_example_loss.mean()

    if sample_weight.shape != per_example_loss.shape:
        raise ValueError("sample_weight must match the per-example loss shape")

    weight_sum = sample_weight.sum()

    valid = (
        torch.isfinite(sample_weight).all()
        & (sample_weight >= 0).all()
        & torch.isfinite(weight_sum)
        & (weight_sum > 0)
    )

    if not valid.item():
        raise ValueError(
            "sample_weight must be finite, nonnegative, "
            "and have a finite positive sum"
        )

    return (sample_weight * per_example_loss).sum() / weight_sum


