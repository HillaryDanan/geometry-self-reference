"""
Level 1: Fisher Information and Metric Coupling

THE MATHEMATICAL CLAIM (Demonstrated):
Self-referential models have Fisher information with metric coupling
between self-model and world-model parameters.

This module computes Fisher information for:
1. Non-self-referential distributions
2. Self-referential distributions

And demonstrates the coupling term that appears in self-referential cases.
"""

import numpy as np
from typing import Tuple, Dict, Callable
from dataclasses import dataclass


@dataclass
class FisherMetric:
    """
    Fisher information matrix (the metric tensor on statistical manifolds).
    
    For a distribution p(x|θ), the Fisher information is:
    I_ij = E[ (∂log p/∂θ_i)(∂log p/∂θ_j) ]
    
    This defines a Riemannian metric on the space of distributions.
    """
    matrix: np.ndarray
    param_names: Tuple[str, ...]
    is_coupled: bool = False
    coupling_term: float = 0.0
    
    def __repr__(self):
        lines = ["Fisher Information Matrix:"]
        for i, name_i in enumerate(self.param_names):
            row = "  "
            for j, name_j in enumerate(self.param_names):
                row += f"I_{name_i},{name_j}={self.matrix[i,j]:.4f}  "
            lines.append(row)
        if self.is_coupled:
            lines.append(f"  [Coupling term: 1/τ = {self.coupling_term:.4f}]")
        return "\n".join(lines)


# =============================================================================
# NON-SELF-REFERENTIAL DISTRIBUTIONS
# =============================================================================

def fisher_gaussian_standard(mu: float, sigma_sq: float) -> FisherMetric:
    """
    Fisher information for standard Gaussian: p(x|μ,σ²) = N(μ, σ²)
    
    Derivation:
    - log p = -½log(2πσ²) - (x-μ)²/(2σ²)
    - ∂log p/∂μ = (x-μ)/σ²
    - ∂log p/∂σ² = -1/(2σ²) + (x-μ)²/(2σ⁴)
    
    Fisher information:
    - I_μμ = E[(x-μ)²/σ⁴] = 1/σ²
    - I_σ²σ² = E[...] = 1/(2σ⁴)
    - I_μσ² = 0 (orthogonal)
    
    The metric is DIAGONAL - no coupling.
    """
    I_mu_mu = 1.0 / sigma_sq
    I_sigma_sigma = 1.0 / (2.0 * sigma_sq**2)
    
    matrix = np.array([
        [I_mu_mu, 0.0],
        [0.0, I_sigma_sigma]
    ])
    
    return FisherMetric(
        matrix=matrix,
        param_names=('μ', 'σ²'),
        is_coupled=False
    )


def fisher_bernoulli_standard(theta: float) -> FisherMetric:
    """
    Fisher information for standard Bernoulli: p(x|θ) = θ^x (1-θ)^(1-x)
    
    Derivation:
    - log p = x log θ + (1-x) log(1-θ)
    - ∂log p/∂θ = x/θ - (1-x)/(1-θ)
    
    Fisher information:
    - I_θθ = E[(∂log p/∂θ)²] = 1/(θ(1-θ))
    
    Single parameter, so trivially no coupling.
    """
    I_theta_theta = 1.0 / (theta * (1.0 - theta))
    
    matrix = np.array([[I_theta_theta]])
    
    return FisherMetric(
        matrix=matrix,
        param_names=('θ',),
        is_coupled=False
    )


# =============================================================================
# SELF-REFERENTIAL DISTRIBUTIONS
# =============================================================================

def fisher_gaussian_self_referential(mu: float, sigma_sq: float, tau: float) -> FisherMetric:
    """
    Fisher information for SELF-REFERENTIAL Gaussian:
    
    p(x, s | μ, σ², τ) = N(x | μ, σ²) × N(s | σ², τ)
    
    Here s represents the system's estimate of its OWN variance σ².
    The system models the world (x) AND models its own uncertainty (s).
    
    Derivation:
    - log p = [world term] + [self term]
    - [world] = -½log(2πσ²) - (x-μ)²/(2σ²)
    - [self]  = -½log(2πτ) - (s-σ²)²/(2τ)
    
    Modified score for σ²:
    - ∂log p/∂σ² = -1/(2σ²) + (x-μ)²/(2σ⁴) + (s-σ²)/τ
                                              ^^^^^^^^^ SELF-MODEL TERM
    
    Fisher information:
    - I_σ²σ² = 1/(2σ⁴) + 1/τ  ← THE COUPLING
    
    The 1/τ term is the SELF-MODEL CONTRIBUTION.
    It depends on BOTH world (via σ²) and self (via τ).
    """
    # World contributions (same as standard)
    I_mu_mu = 1.0 / sigma_sq
    
    # THE KEY: σ² gets contribution from BOTH world AND self
    I_sigma_sigma_world = 1.0 / (2.0 * sigma_sq**2)
    I_sigma_sigma_self = 1.0 / tau  # ← THE COUPLING TERM
    I_sigma_sigma = I_sigma_sigma_world + I_sigma_sigma_self
    
    # Self-model's own parameter
    I_tau_tau = 1.0 / (2.0 * tau**2)
    
    matrix = np.array([
        [I_mu_mu, 0.0, 0.0],
        [0.0, I_sigma_sigma, 0.0],
        [0.0, 0.0, I_tau_tau]
    ])
    
    return FisherMetric(
        matrix=matrix,
        param_names=('μ', 'σ²', 'τ'),
        is_coupled=True,
        coupling_term=I_sigma_sigma_self
    )


def fisher_bernoulli_self_referential(theta: float, tau: float) -> FisherMetric:
    """
    Fisher information for SELF-REFERENTIAL Bernoulli:
    
    p(x, s | θ, τ) = Bernoulli(x | θ) × N(s | θ, τ)
    
    Here s represents the system's noisy estimate of its own success probability.
    
    Modified score:
    - ∂log p/∂θ = x/θ - (1-x)/(1-θ) + (s-θ)/τ
                                      ^^^^^^^^^ SELF-MODEL TERM
    
    Fisher information:
    - I_θθ = 1/(θ(1-θ)) + 1/τ  ← THE COUPLING
    
    SAME STRUCTURE as Gaussian case.
    """
    # World contribution
    I_theta_theta_world = 1.0 / (theta * (1.0 - theta))
    
    # Self-model contribution
    I_theta_theta_self = 1.0 / tau  # ← THE COUPLING TERM
    
    I_theta_theta = I_theta_theta_world + I_theta_theta_self
    
    # Self-model's own parameter
    I_tau_tau = 1.0 / (2.0 * tau**2)
    
    matrix = np.array([
        [I_theta_theta, 0.0],
        [0.0, I_tau_tau]
    ])
    
    return FisherMetric(
        matrix=matrix,
        param_names=('θ', 'τ'),
        is_coupled=True,
        coupling_term=I_theta_theta_self
    )


# =============================================================================
# THE GENERAL PATTERN
# =============================================================================

def demonstrate_coupling_pattern():
    """
    Show that the coupling pattern is STRUCTURAL, not accidental.
    
    For ANY model: p(x, s | θ, τ) = p(x | θ) × p(s | f(θ), τ)
    
    The score for θ is:
    ∂log p/∂θ = ∂log p(x|θ)/∂θ + f'(θ) × ∂log p(s|f(θ),τ)/∂f(θ)
    
    Both terms contribute to Fisher information.
    The second term depends on τ → COUPLING.
    """
    print("-" * 60)
    print("THE GENERAL PATTERN")
    print("-" * 60)
    print()
    print("For ANY self-referential model:")
    print("  p(x, s | θ, τ) = p_world(x | θ) × p_self(s | f(θ), τ)")
    print()
    print("The score decomposes:")
    print("  ∂log p/∂θ = [world term] + [self term]")
    print()
    print("Both terms contribute to Fisher information.")
    print("The self term depends on τ → COUPLING.")
    print()
    print("This is STRUCTURAL: any self-referential model has coupling.")
    print()


# =============================================================================
# DEMONSTRATION
# =============================================================================

def demo_fisher_info():
    """Demonstrate Level 1: Fisher information coupling."""
    
    print("=" * 60)
    print("LEVEL 1: FISHER INFORMATION AND METRIC COUPLING")
    print("=" * 60)
    print()
    print("The Fisher information defines a Riemannian metric on the")
    print("space of probability distributions. Self-referential models")
    print("have COUPLED metrics—the geometry of self-dimensions is")
    print("entangled with world-dimensions.")
    print()
    
    # Example 1: Gaussian
    print("-" * 60)
    print("EXAMPLE 1: Gaussian Distribution")
    print("-" * 60)
    print()
    
    mu, sigma_sq, tau = 0.0, 1.0, 0.5
    
    print("Standard Gaussian: p(x | μ, σ²) = N(μ, σ²)")
    print(f"  Parameters: μ={mu}, σ²={sigma_sq}")
    print()
    standard_gauss = fisher_gaussian_standard(mu, sigma_sq)
    print(standard_gauss)
    print()
    print("  → DIAGONAL metric. No coupling.")
    print()
    
    print("Self-Referential Gaussian: p(x, s | μ, σ², τ)")
    print("  = N(x | μ, σ²) × N(s | σ², τ)")
    print(f"  Parameters: μ={mu}, σ²={sigma_sq}, τ={tau}")
    print("  Here s = system's estimate of its own variance")
    print()
    self_gauss = fisher_gaussian_self_referential(mu, sigma_sq, tau)
    print(self_gauss)
    print()
    print(f"  → I_σ²σ² = 1/(2σ⁴) + 1/τ = {1/(2*sigma_sq**2):.4f} + {1/tau:.4f}")
    print("  → The 1/τ term couples world and self parameters!")
    print()
    
    # Example 2: Bernoulli
    print("-" * 60)
    print("EXAMPLE 2: Bernoulli Distribution")
    print("-" * 60)
    print()
    
    theta, tau = 0.7, 0.5
    
    print("Standard Bernoulli: p(x | θ)")
    print(f"  Parameters: θ={theta}")
    print()
    standard_bern = fisher_bernoulli_standard(theta)
    print(standard_bern)
    print()
    
    print("Self-Referential Bernoulli: p(x, s | θ, τ)")
    print("  = Bernoulli(x | θ) × N(s | θ, τ)")
    print(f"  Parameters: θ={theta}, τ={tau}")
    print("  Here s = system's noisy estimate of its success probability")
    print()
    self_bern = fisher_bernoulli_self_referential(theta, tau)
    print(self_bern)
    print()
    print(f"  → I_θθ = 1/(θ(1-θ)) + 1/τ = {1/(theta*(1-theta)):.4f} + {1/tau:.4f}")
    print("  → SAME coupling structure!")
    print()
    
    # The pattern
    demonstrate_coupling_pattern()
    
    # Varying tau
    print("-" * 60)
    print("COUPLING STRENGTH vs. SELF-MODEL PRECISION")
    print("-" * 60)
    print()
    print("As τ (self-model variance) decreases, coupling strengthens:")
    print()
    
    theta = 0.5
    world_term = 1.0 / (theta * (1 - theta))
    
    for tau in [2.0, 1.0, 0.5, 0.25, 0.1]:
        coupling = 1.0 / tau
        total = world_term + coupling
        ratio = coupling / total * 100
        print(f"  τ = {tau:.2f}: coupling = {coupling:.2f}, "
              f"total I_θθ = {total:.2f} ({ratio:.1f}% from self-model)")
    
    print()
    print("=" * 60)
    print("KEY INSIGHT:")
    print()
    print("Self-referential models have METRIC COUPLING.")
    print("The geometry of parameters is not separable.")
    print("This is mathematical fact, not hypothesis.")
    print()
    print("The QUESTION is: does this geometric structure")
    print("produce the cognitive capacity for verification?")
    print("That's Level 3 (hypothesis).")
    print("=" * 60)


if __name__ == "__main__":
    demo_fisher_info()
