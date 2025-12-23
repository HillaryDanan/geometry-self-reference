"""
Level 2: Curvature and Parallel Transport

THE GEOMETRIC CLAIM (Theoretical):
Metric coupling produces curvature. On curved manifolds,
parallel transport is path-dependent.

This module demonstrates:
1. How coupling produces non-zero Christoffel symbols
2. How Christoffel symbols produce curvature
3. How curvature makes parallel transport path-dependent

The cognitive implication: maintaining a "held value" during
inference (movement on the manifold) requires active tracking.
"""

import numpy as np
from typing import Tuple, List, Callable
from dataclasses import dataclass


@dataclass 
class ManifoldPoint:
    """A point on a statistical manifold."""
    coords: np.ndarray
    param_names: Tuple[str, ...]
    
    def __repr__(self):
        parts = [f"{n}={v:.3f}" for n, v in zip(self.param_names, self.coords)]
        return f"Point({', '.join(parts)})"


@dataclass
class TangentVector:
    """A tangent vector at a point on the manifold."""
    components: np.ndarray
    base_point: ManifoldPoint
    
    def __repr__(self):
        return f"Vec({self.components}) at {self.base_point}"
    
    def norm(self, metric: np.ndarray) -> float:
        """Compute norm using the metric."""
        return np.sqrt(self.components @ metric @ self.components)


class StatisticalManifold:
    """
    A statistical manifold with Fisher information metric.
    
    The metric determines:
    - Distances between distributions
    - Christoffel symbols (how coordinates curve)
    - Parallel transport (how vectors move along paths)
    """
    
    def __init__(self, 
                 metric_fn: Callable[[np.ndarray], np.ndarray],
                 param_names: Tuple[str, ...],
                 is_self_referential: bool = False):
        self.metric_fn = metric_fn
        self.param_names = param_names
        self.dim = len(param_names)
        self.is_self_referential = is_self_referential
    
    def metric_at(self, coords: np.ndarray) -> np.ndarray:
        """Get the metric tensor at a point."""
        return self.metric_fn(coords)
    
    def christoffel_symbols(self, coords: np.ndarray, eps: float = 1e-5) -> np.ndarray:
        """
        Compute Christoffel symbols Γ^k_ij at a point.
        
        Γ^k_ij = ½ g^kl (∂g_li/∂x^j + ∂g_lj/∂x^i - ∂g_ij/∂x^l)
        
        These determine how basis vectors change as you move.
        Non-zero Christoffel symbols mean the manifold is curved.
        """
        n = self.dim
        g = self.metric_at(coords)
        g_inv = np.linalg.inv(g)
        
        # Compute metric derivatives numerically
        dg = np.zeros((n, n, n))  # dg[i,j,k] = ∂g_ij/∂x^k
        
        for k in range(n):
            coords_plus = coords.copy()
            coords_minus = coords.copy()
            coords_plus[k] += eps
            coords_minus[k] -= eps
            
            g_plus = self.metric_at(coords_plus)
            g_minus = self.metric_at(coords_minus)
            
            dg[:, :, k] = (g_plus - g_minus) / (2 * eps)
        
        # Compute Christoffel symbols
        Gamma = np.zeros((n, n, n))  # Gamma[k,i,j] = Γ^k_ij
        
        for k in range(n):
            for i in range(n):
                for j in range(n):
                    for l in range(n):
                        Gamma[k, i, j] += 0.5 * g_inv[k, l] * (
                            dg[l, i, j] + dg[l, j, i] - dg[i, j, l]
                        )
        
        return Gamma
    
    def parallel_transport(self,
                           vector: TangentVector,
                           path: List[np.ndarray],
                           num_steps: int = 100) -> TangentVector:
        """
        Parallel transport a vector along a path.
        
        The parallel transport equation:
        dV^k/dt + Γ^k_ij V^i (dx^j/dt) = 0
        
        On a flat manifold: V stays constant.
        On a curved manifold: V changes as it moves.
        
        This is the geometric foundation of "hold-and-check":
        maintaining a value while moving through belief space.
        """
        # Interpolate path
        t_values = np.linspace(0, 1, num_steps)
        path_points = []
        for t in t_values:
            # Linear interpolation along path segments
            total_segments = len(path) - 1
            segment_t = t * total_segments
            segment_idx = min(int(segment_t), total_segments - 1)
            local_t = segment_t - segment_idx
            
            point = (1 - local_t) * path[segment_idx] + local_t * path[segment_idx + 1]
            path_points.append(point)
        
        # Transport the vector
        V = vector.components.copy()
        dt = 1.0 / num_steps
        
        for i in range(num_steps - 1):
            coords = path_points[i]
            next_coords = path_points[i + 1]
            dx_dt = (next_coords - coords) / dt
            
            Gamma = self.christoffel_symbols(coords)
            
            # dV^k/dt = -Γ^k_ij V^i dx^j/dt
            dV_dt = np.zeros(self.dim)
            for k in range(self.dim):
                for ii in range(self.dim):
                    for j in range(self.dim):
                        dV_dt[k] -= Gamma[k, ii, j] * V[ii] * dx_dt[j]
            
            V = V + dV_dt * dt
        
        final_point = ManifoldPoint(path_points[-1], self.param_names)
        return TangentVector(V, final_point)
    
    def holonomy(self,
                 vector: TangentVector,
                 loop: List[np.ndarray]) -> Tuple[TangentVector, float]:
        """
        Compute holonomy: parallel transport around a closed loop.
        
        On a flat manifold: vector returns unchanged.
        On a curved manifold: vector rotates/changes.
        
        The amount of change measures the curvature enclosed by the loop.
        """
        # Close the loop
        closed_loop = loop + [loop[0]]
        
        transported = self.parallel_transport(vector, closed_loop)
        
        # Compute the change
        original = vector.components
        final = transported.components
        
        # Holonomy angle (for 2D)
        if self.dim == 2:
            # Angle between original and transported
            cos_angle = np.dot(original, final) / (np.linalg.norm(original) * np.linalg.norm(final))
            cos_angle = np.clip(cos_angle, -1, 1)
            angle = np.arccos(cos_angle)
        else:
            # Frobenius norm of difference
            angle = np.linalg.norm(final - original)
        
        return transported, angle


# =============================================================================
# MANIFOLD FACTORIES
# =============================================================================

def create_flat_manifold() -> StatisticalManifold:
    """
    Create a flat (Euclidean) manifold.
    Metric is identity everywhere → no curvature.
    """
    def metric_fn(coords):
        return np.eye(2)
    
    return StatisticalManifold(
        metric_fn=metric_fn,
        param_names=('x', 'y'),
        is_self_referential=False
    )


def create_non_self_ref_manifold() -> StatisticalManifold:
    """
    Create manifold for non-self-referential Gaussian.
    
    Parameters: (μ, σ²)
    Metric: diag(1/σ², 1/(2σ⁴))
    
    This IS curved (hyperbolic), but in a "separable" way.
    """
    def metric_fn(coords):
        mu, sigma_sq = coords
        sigma_sq = max(sigma_sq, 0.01)  # Prevent singularity
        return np.array([
            [1.0 / sigma_sq, 0.0],
            [0.0, 1.0 / (2.0 * sigma_sq**2)]
        ])
    
    return StatisticalManifold(
        metric_fn=metric_fn,
        param_names=('μ', 'σ²'),
        is_self_referential=False
    )


def create_self_ref_manifold(tau: float = 0.5) -> StatisticalManifold:
    """
    Create manifold for self-referential Gaussian.
    
    Parameters: (μ, σ²)  [τ is fixed for simplicity]
    Metric: diag(1/σ², 1/(2σ⁴) + 1/τ)
    
    The 1/τ term creates COUPLING between geometry and self-model.
    """
    def metric_fn(coords):
        mu, sigma_sq = coords
        sigma_sq = max(sigma_sq, 0.01)
        
        # THE COUPLING: self-model contributes 1/τ
        world_term = 1.0 / (2.0 * sigma_sq**2)
        self_term = 1.0 / tau
        
        return np.array([
            [1.0 / sigma_sq, 0.0],
            [0.0, world_term + self_term]  # COUPLED
        ])
    
    return StatisticalManifold(
        metric_fn=metric_fn,
        param_names=('μ', 'σ²'),
        is_self_referential=True
    )


# =============================================================================
# DEMONSTRATION
# =============================================================================

def demo_parallel_transport():
    """Demonstrate Level 2: path-dependent parallel transport."""
    
    print("=" * 60)
    print("LEVEL 2: CURVATURE AND PARALLEL TRANSPORT")
    print("=" * 60)
    print()
    print("On curved manifolds, parallel transport is PATH-DEPENDENT.")
    print("Moving a vector from A to B along different paths → different results.")
    print()
    print("This is the geometric foundation of 'hold-and-check':")
    print("maintaining a value while moving through belief space is NON-TRIVIAL.")
    print()
    
    # Create manifolds
    flat = create_flat_manifold()
    non_self_ref = create_non_self_ref_manifold()
    self_ref = create_self_ref_manifold(tau=0.5)
    
    # Define a test: transport a vector along two different paths
    print("-" * 60)
    print("TEST: Two Paths, Same Endpoints")
    print("-" * 60)
    print()
    print("Start: (0.5, 1.0)")
    print("End: (1.5, 2.0)")
    print("Path 1: → then ↑ (horizontal first)")
    print("Path 2: ↑ then → (vertical first)")
    print()
    
    start = np.array([0.5, 1.0])
    end = np.array([1.5, 2.0])
    corner1 = np.array([1.5, 1.0])  # horizontal first
    corner2 = np.array([0.5, 2.0])  # vertical first
    
    path1 = [start, corner1, end]
    path2 = [start, corner2, end]
    
    # Initial vector
    initial_vector = TangentVector(
        components=np.array([1.0, 0.0]),
        base_point=ManifoldPoint(start, ('x', 'y'))
    )
    
    # Test 1: Flat manifold
    print("FLAT MANIFOLD (Euclidean):")
    v1_flat = flat.parallel_transport(initial_vector, path1)
    v2_flat = flat.parallel_transport(initial_vector, path2)
    diff_flat = np.linalg.norm(v1_flat.components - v2_flat.components)
    print(f"  Path 1 result: {v1_flat.components}")
    print(f"  Path 2 result: {v2_flat.components}")
    print(f"  Difference: {diff_flat:.6f}")
    print(f"  → {'PATH-INDEPENDENT ✓' if diff_flat < 0.01 else 'path-dependent'}")
    print()
    
    # Test 2: Non-self-referential manifold
    print("NON-SELF-REFERENTIAL (Gaussian, no self-model):")
    
    initial_ns = TangentVector(
        components=np.array([1.0, 0.0]),
        base_point=ManifoldPoint(start, ('μ', 'σ²'))
    )
    
    v1_ns = non_self_ref.parallel_transport(initial_ns, path1)
    v2_ns = non_self_ref.parallel_transport(initial_ns, path2)
    diff_ns = np.linalg.norm(v1_ns.components - v2_ns.components)
    print(f"  Path 1 result: {v1_ns.components}")
    print(f"  Path 2 result: {v2_ns.components}")
    print(f"  Difference: {diff_ns:.6f}")
    print(f"  → {'path-independent' if diff_ns < 0.01 else 'PATH-DEPENDENT'}")
    print()
    
    # Test 3: Self-referential manifold
    print("SELF-REFERENTIAL (Gaussian + self-model, τ=0.5):")
    
    initial_sr = TangentVector(
        components=np.array([1.0, 0.0]),
        base_point=ManifoldPoint(start, ('μ', 'σ²'))
    )
    
    v1_sr = self_ref.parallel_transport(initial_sr, path1)
    v2_sr = self_ref.parallel_transport(initial_sr, path2)
    diff_sr = np.linalg.norm(v1_sr.components - v2_sr.components)
    print(f"  Path 1 result: {v1_sr.components}")
    print(f"  Path 2 result: {v2_sr.components}")
    print(f"  Difference: {diff_sr:.6f}")
    print(f"  → {'path-independent' if diff_sr < 0.01 else 'PATH-DEPENDENT'}")
    print()
    
    # Holonomy test
    print("-" * 60)
    print("HOLONOMY: Transport Around a Closed Loop")
    print("-" * 60)
    print()
    print("If we transport a vector around a closed loop:")
    print("  Flat manifold: returns unchanged")
    print("  Curved manifold: rotates (measures enclosed curvature)")
    print()
    
    # Define a small loop
    center = np.array([1.0, 1.5])
    delta = 0.3
    loop = [
        center + np.array([-delta, -delta]),
        center + np.array([delta, -delta]),
        center + np.array([delta, delta]),
        center + np.array([-delta, delta]),
    ]
    
    loop_vector = TangentVector(
        components=np.array([1.0, 0.0]),
        base_point=ManifoldPoint(loop[0], ('μ', 'σ²'))
    )
    
    _, angle_flat = flat.holonomy(loop_vector, loop)
    _, angle_ns = non_self_ref.holonomy(loop_vector, loop)
    _, angle_sr = self_ref.holonomy(loop_vector, loop)
    
    print(f"  Flat:              holonomy = {np.degrees(angle_flat):.2f}°")
    print(f"  Non-self-ref:      holonomy = {np.degrees(angle_ns):.2f}°")
    print(f"  Self-referential:  holonomy = {np.degrees(angle_sr):.2f}°")
    print()
    
    # Effect of tau
    print("-" * 60)
    print("EFFECT OF SELF-MODEL PRECISION (τ)")
    print("-" * 60)
    print()
    print("As τ decreases (self-model more precise), coupling strengthens:")
    print()
    
    for tau in [2.0, 1.0, 0.5, 0.25, 0.1]:
        sr = create_self_ref_manifold(tau=tau)
        _, angle = sr.holonomy(loop_vector, loop)
        print(f"  τ = {tau:.2f}: holonomy = {np.degrees(angle):.2f}°")
    
    print()
    print("=" * 60)
    print("KEY INSIGHT:")
    print()
    print("Self-referential models have curved geometry.")
    print("On curved manifolds, parallel transport is path-dependent.")
    print()
    print("If inference = movement on the manifold,")
    print("and holding a value = parallel transport,")
    print("then hold-and-check requires active tracking of curvature effects.")
    print()
    print("This is mathematics. Whether cognitive systems actually DO this")
    print("is the Level 3 hypothesis.")
    print("=" * 60)


if __name__ == "__main__":
    demo_parallel_transport()
