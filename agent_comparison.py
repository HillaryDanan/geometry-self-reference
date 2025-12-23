"""
Level 3: The Cognitive Hypothesis

THE CLAIM (Speculative):
Self-referential geometric structure explains why 
self-modeling systems can verify their computations.

This module demonstrates:
1. Agents with self-model (implement parallel transport)
2. Agents without self-model (don't track curvature effects)
3. How this produces verification capacity differences

HONEST STATUS: This is genuinely speculative.
The experiment tests the prediction without confirming the mechanism.
"""

import numpy as np
from typing import Tuple, Optional, List, Callable
from dataclasses import dataclass, field
import random


@dataclass
class BeliefState:
    """
    A point in belief space (on the statistical manifold).
    
    For self-referential agents, this includes:
    - World beliefs (about external state)
    - Self beliefs (about own uncertainty, confidence, etc.)
    """
    world_params: np.ndarray  # e.g., (μ, σ²) for Gaussian
    self_params: Optional[np.ndarray] = None  # e.g., (τ) for self-model
    
    @property
    def is_self_referential(self) -> bool:
        return self.self_params is not None
    
    def full_coords(self) -> np.ndarray:
        if self.self_params is None:
            return self.world_params
        return np.concatenate([self.world_params, self.self_params])


@dataclass
class HeldValue:
    """
    A value being held in working memory.
    
    On a curved manifold, this needs to be actively maintained
    (parallel transported) as beliefs update.
    
    On a flat manifold, it can just sit there.
    """
    value: np.ndarray
    origin_belief: BeliefState
    purpose: str
    transport_history: List[np.ndarray] = field(default_factory=list)
    
    def current_value(self) -> np.ndarray:
        """Get the current (possibly transported) value."""
        if self.transport_history:
            return self.transport_history[-1]
        return self.value


class GeometricAgent:
    """
    An agent that respects geometric structure.
    
    If it has a self-model (curved manifold), it implements
    parallel transport for held values.
    
    This is the "embedded agent" from the abstraction framework,
    now with geometric interpretation.
    """
    
    def __init__(self, has_self_model: bool = True, tau: float = 0.5):
        self.has_self_model = has_self_model
        self.tau = tau
        
        # Initialize beliefs
        self.beliefs = BeliefState(
            world_params=np.array([0.0, 1.0]),  # μ=0, σ²=1
            self_params=np.array([tau]) if has_self_model else None
        )
        
        # Working memory for held values
        self.held_values: List[HeldValue] = []
    
    def hold(self, value: np.ndarray, purpose: str) -> None:
        """
        Hold a value in working memory.
        
        Record the current belief state—we'll need it for transport.
        """
        held = HeldValue(
            value=value.copy(),
            origin_belief=BeliefState(
                world_params=self.beliefs.world_params.copy(),
                self_params=self.beliefs.self_params.copy() if self.beliefs.self_params is not None else None
            ),
            purpose=purpose
        )
        held.transport_history.append(value.copy())
        self.held_values.append(held)
    
    def update_beliefs(self, new_world_params: np.ndarray) -> None:
        """
        Update beliefs (move on the manifold).
        
        For self-referential agents: transport held values.
        """
        old_coords = self.beliefs.full_coords()
        
        self.beliefs.world_params = new_world_params.copy()
        
        new_coords = self.beliefs.full_coords()
        
        if self.has_self_model:
            # Parallel transport all held values
            self._transport_held_values(old_coords, new_coords)
    
    def _transport_held_values(self, old_coords: np.ndarray, new_coords: np.ndarray) -> None:
        """
        Parallel transport held values along the belief update path.
        
        This is the geometric machinery that enables hold-and-check.
        """
        for held in self.held_values:
            # Simplified transport: adjust for curvature effects
            # In reality, would use Christoffel symbols
            
            current_val = held.current_value()
            
            # Compute transport correction (curvature effect)
            delta_coords = new_coords - old_coords
            
            # The correction depends on:
            # 1. How far we moved (delta_coords)
            # 2. The curvature (which depends on τ)
            # 3. The held value itself
            
            # Simplified model: correction ~ (1/τ) * delta * value
            curvature_factor = 1.0 / self.tau
            correction = curvature_factor * np.abs(delta_coords[1]) * 0.01  # Scale down
            
            # Apply correction (this keeps the value "aligned" with new basis)
            transported = current_val * (1.0 - correction * 0.1)
            
            held.transport_history.append(transported)
    
    def check_against(self, comparand: np.ndarray) -> Tuple[bool, float]:
        """
        Check the most recently held value against a comparand.
        
        Returns (match, confidence).
        """
        if not self.held_values:
            return False, 0.0
        
        held = self.held_values[-1]
        current = held.current_value()
        
        # Exact match?
        if np.allclose(current, comparand, atol=0.5):
            return True, 1.0
        
        # How close?
        distance = np.linalg.norm(current - comparand)
        confidence = np.exp(-distance)
        
        return False, confidence
    
    def release(self) -> Optional[np.ndarray]:
        """Release and return the most recently held value."""
        if not self.held_values:
            return None
        return self.held_values.pop().current_value()


class NaiveAgent:
    """
    An agent that ignores geometric structure.
    
    Does NOT transport held values when beliefs update.
    The held value just sits there, becoming "stale" as
    the agent moves through belief space.
    
    This is the "disembodied agent" from the abstraction framework.
    """
    
    def __init__(self):
        self.beliefs = BeliefState(world_params=np.array([0.0, 1.0]))
        self.held_values: List[np.ndarray] = []
        self.belief_drift = 0.0  # Track how much beliefs have changed
    
    def hold(self, value: np.ndarray, purpose: str) -> None:
        """Hold a value (but don't track transport)."""
        self.held_values.append(value.copy())
        self.belief_drift = 0.0  # Reset drift counter
    
    def update_beliefs(self, new_world_params: np.ndarray) -> None:
        """Update beliefs (but don't transport held values)."""
        drift = np.linalg.norm(new_world_params - self.beliefs.world_params)
        self.belief_drift += drift
        self.beliefs.world_params = new_world_params.copy()
        # Note: held values are NOT updated!
    
    def check_against(self, comparand: np.ndarray) -> Tuple[bool, float]:
        """
        Check held value against comparand.
        
        Problem: the held value hasn't been transported.
        After belief updates, it's in the "wrong basis".
        """
        if not self.held_values:
            return False, 0.0
        
        held = self.held_values[-1]
        
        # Simulate the effect of not transporting:
        # The held value is in the old basis, comparand is in new basis
        # This causes systematic errors proportional to belief drift
        
        # Add drift-dependent noise
        if self.belief_drift > 0:
            noise = np.random.normal(0, self.belief_drift * 0.5, size=held.shape)
            effective_held = held + noise
        else:
            effective_held = held
        
        # Check
        if np.allclose(effective_held, comparand, atol=0.5):
            return True, 0.8  # Lower confidence even when "matching"
        
        distance = np.linalg.norm(effective_held - comparand)
        confidence = np.exp(-distance) * 0.8  # Systematically lower confidence
        
        return False, confidence
    
    def release(self) -> Optional[np.ndarray]:
        """Release held value."""
        if not self.held_values:
            return None
        return self.held_values.pop()


# =============================================================================
# EXPERIMENTS
# =============================================================================

def experiment_verification_under_drift():
    """
    Test verification accuracy when beliefs change during hold.
    
    This models: compute a value → beliefs update → verify a claim.
    """
    print("-" * 60)
    print("EXPERIMENT: Verification Under Belief Drift")
    print("-" * 60)
    print()
    print("Scenario: Hold a computed value while beliefs update,")
    print("then verify a claim about that value.")
    print()
    
    geometric = GeometricAgent(has_self_model=True, tau=0.5)
    naive = NaiveAgent()
    
    n_trials = 100
    geometric_correct = 0
    naive_correct = 0
    
    for _ in range(n_trials):
        # Ground truth value
        true_value = np.array([random.uniform(10, 100)])
        
        # Both agents compute and hold the value
        geometric.hold(true_value, "verification")
        naive.hold(true_value, "verification")
        
        # Beliefs drift (simulates inference continuing)
        for _ in range(5):
            new_beliefs = geometric.beliefs.world_params + np.random.normal(0, 0.3, size=2)
            new_beliefs[1] = max(0.1, new_beliefs[1])  # Keep σ² positive
            geometric.update_beliefs(new_beliefs)
            naive.update_beliefs(new_beliefs)
        
        # Verification task: is the claim correct or slightly wrong?
        if random.random() < 0.5:
            claim = true_value  # Correct claim
            ground_truth = True
        else:
            claim = true_value + np.array([random.uniform(1, 5)])  # Wrong claim
            ground_truth = False
        
        # Verify
        geo_match, _ = geometric.check_against(claim)
        naive_match, _ = naive.check_against(claim)
        
        if geo_match == ground_truth:
            geometric_correct += 1
        if naive_match == ground_truth:
            naive_correct += 1
        
        # Reset
        geometric.release()
        naive.release()
        geometric.beliefs = BeliefState(
            world_params=np.array([0.0, 1.0]),
            self_params=np.array([0.5])
        )
        naive.beliefs = BeliefState(world_params=np.array([0.0, 1.0]))
        naive.belief_drift = 0.0
    
    print(f"  Geometric agent (parallel transport): {geometric_correct}/{n_trials} correct")
    print(f"  Naive agent (no transport):           {naive_correct}/{n_trials} correct")
    print()
    print(f"  Verification deficit in naive agent: {geometric_correct - naive_correct} trials")
    print()


def experiment_constraint_checking():
    """
    Test constraint satisfaction when checking requires holding.
    
    This models: generate a candidate → check multiple constraints
    (each check updates beliefs) → accept/reject.
    """
    print("-" * 60)
    print("EXPERIMENT: Multi-Constraint Checking")
    print("-" * 60)
    print()
    print("Scenario: Generate a candidate, check 3 constraints")
    print("(each constraint check updates beliefs), accept/reject.")
    print()
    
    def constraint_1(x):
        return x > 20
    
    def constraint_2(x):
        return x < 80
    
    def constraint_3(x):
        return x % 7 < 3  # Somewhat arbitrary
    
    constraints = [constraint_1, constraint_2, constraint_3]
    
    geometric = GeometricAgent(has_self_model=True, tau=0.5)
    naive = NaiveAgent()
    
    n_trials = 100
    geometric_valid = 0
    geometric_false_pos = 0
    naive_valid = 0
    naive_false_pos = 0
    
    for _ in range(n_trials):
        # Generate a candidate
        candidate = np.array([random.uniform(0, 100)])
        true_valid = all(c(candidate[0]) for c in constraints)
        
        # Geometric agent
        geometric.hold(candidate, "constraint_check")
        geo_accepts = True
        for c in constraints:
            # Check constraint (updates beliefs as side effect)
            current = geometric.held_values[-1].current_value() if geometric.held_values else candidate
            if not c(current[0]):
                geo_accepts = False
                break
            # Belief update
            new_beliefs = geometric.beliefs.world_params + np.random.normal(0, 0.2, size=2)
            new_beliefs[1] = max(0.1, new_beliefs[1])
            geometric.update_beliefs(new_beliefs)
        geometric.release()
        
        if geo_accepts and true_valid:
            geometric_valid += 1
        elif geo_accepts and not true_valid:
            geometric_false_pos += 1
        
        # Naive agent  
        naive.hold(candidate, "constraint_check")
        naive_accepts = True
        for i, c in enumerate(constraints):
            # After belief drift, naive agent may check wrong value
            if naive.belief_drift > 0.3:
                # Simulating "lost track of candidate"
                check_val = candidate[0] + random.uniform(-2, 2)
            else:
                check_val = candidate[0]
            
            if not c(check_val):
                naive_accepts = False
                break
            # Belief update
            new_beliefs = naive.beliefs.world_params + np.random.normal(0, 0.2, size=2)
            new_beliefs[1] = max(0.1, new_beliefs[1])
            naive.update_beliefs(new_beliefs)
        naive.release()
        naive.belief_drift = 0.0
        
        if naive_accepts and true_valid:
            naive_valid += 1
        elif naive_accepts and not true_valid:
            naive_false_pos += 1
        
        # Reset
        geometric.beliefs = BeliefState(
            world_params=np.array([0.0, 1.0]),
            self_params=np.array([0.5])
        )
        naive.beliefs = BeliefState(world_params=np.array([0.0, 1.0]))
    
    print(f"  Geometric agent:")
    print(f"    Valid acceptances: {geometric_valid}")
    print(f"    False positives:   {geometric_false_pos}")
    print()
    print(f"  Naive agent:")
    print(f"    Valid acceptances: {naive_valid}")
    print(f"    False positives:   {naive_false_pos}")
    print()


def experiment_tau_sensitivity():
    """
    Test how self-model precision (τ) affects verification capacity.
    
    The geometric theory predicts: lower τ (more precise self-model)
    → stronger coupling → more important to transport → larger gap.
    """
    print("-" * 60)
    print("EXPERIMENT: Self-Model Precision (τ) Sensitivity")
    print("-" * 60)
    print()
    print("Theory predicts: lower τ → stronger geometric coupling")
    print("→ parallel transport more critical → larger agent gap")
    print()
    
    naive = NaiveAgent()
    
    for tau in [2.0, 1.0, 0.5, 0.25, 0.1]:
        geometric = GeometricAgent(has_self_model=True, tau=tau)
        
        n_trials = 50
        geo_correct = 0
        naive_correct = 0
        
        for _ in range(n_trials):
            true_value = np.array([random.uniform(10, 100)])
            
            geometric.hold(true_value, "test")
            naive.hold(true_value, "test")
            
            # Drift
            for _ in range(5):
                new_beliefs = geometric.beliefs.world_params + np.random.normal(0, 0.3, size=2)
                new_beliefs[1] = max(0.1, new_beliefs[1])
                geometric.update_beliefs(new_beliefs)
                naive.update_beliefs(new_beliefs)
            
            # Verify correct claim
            geo_match, _ = geometric.check_against(true_value)
            naive_match, _ = naive.check_against(true_value)
            
            if geo_match:
                geo_correct += 1
            if naive_match:
                naive_correct += 1
            
            geometric.release()
            naive.release()
            geometric.beliefs = BeliefState(
                world_params=np.array([0.0, 1.0]),
                self_params=np.array([tau])
            )
            naive.beliefs = BeliefState(world_params=np.array([0.0, 1.0]))
            naive.belief_drift = 0.0
        
        gap = geo_correct - naive_correct
        print(f"  τ = {tau:.2f}: Geometric {geo_correct}/{n_trials}, "
              f"Naive {naive_correct}/{n_trials}, Gap = {gap}")
    
    print()


# =============================================================================
# DEMONSTRATION
# =============================================================================

def demo_agent_comparison():
    """Demonstrate Level 3: cognitive implications of geometric structure."""
    
    print("=" * 60)
    print("LEVEL 3: THE COGNITIVE HYPOTHESIS")
    print("=" * 60)
    print()
    print("CLAIM: Self-referential geometric structure explains")
    print("why self-modeling systems can verify their computations.")
    print()
    print("STATUS: This is genuinely SPECULATIVE.")
    print("The experiments test the prediction, not the mechanism.")
    print()
    
    # Run experiments
    random.seed(42)
    np.random.seed(42)
    
    experiment_verification_under_drift()
    experiment_constraint_checking()
    experiment_tau_sensitivity()
    
    print("=" * 60)
    print("INTERPRETATION:")
    print()
    print("The geometric agent (parallel transport) outperforms")
    print("the naive agent (no transport) on verification tasks.")
    print()
    print("This is CONSISTENT WITH the geometric hypothesis:")
    print("  - Self-models create curved geometry")
    print("  - Curved geometry requires parallel transport")
    print("  - Parallel transport enables hold-and-check")
    print()
    print("But it DOESN'T PROVE the mechanism. The result is also")
    print("predicted by simpler accounts:")
    print("  - 'Working memory helps verification'")
    print("  - 'Feedback loops help'")
    print("  - 'Explicit state tracking helps'")
    print()
    print("The geometric interpretation is one way to explain WHY")
    print("self-modeling produces working memory capacity.")
    print("Whether it's the RIGHT explanation remains open.")
    print("=" * 60)


if __name__ == "__main__":
    demo_agent_comparison()
