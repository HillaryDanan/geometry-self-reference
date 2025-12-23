# Geometry of Self-Reference

**Computational demonstration of information-geometric foundations for self-state.**

This repo contains runnable Python code that demonstrates how self-referential statistical models have fundamentally different geometry—and why this matters for verification capacity.

## Part of the Abstraction-Intelligence Framework

👉 **[Main Repository: Abstraction-Intelligence](https://github.com/HillaryDanan/abstraction-intelligence)**

This demonstrates concepts from: *The Geometry of Self-Reference: Information-Theoretic Foundations for Self-State and Metacognitive Capacity* (Danan, 2025)

## The Three Levels

| Level | Status | File | What It Shows |
|-------|--------|------|---------------|
| 1. Mathematical | Demonstrated | `fisher_info.py` | Self-reference creates metric coupling |
| 2. Geometric | Theoretical | `parallel_transport.py` | Coupling → curvature → path-dependence |
| 3. Cognitive | Hypothesis | `agent_comparison.py` | This explains verification capacity |

**The core finding:** Self-referential models have Fisher information with coupling: `I_θθ = I^world + 1/τ`. This changes the geometry. On curved manifolds, parallel transport is path-dependent—maintaining a "held value" during inference requires active tracking.

## Run

```bash
pip install numpy matplotlib

python main.py              # Full walkthrough
python main.py --fisher     # Level 1: Fisher information coupling
python main.py --transport  # Level 2: Parallel transport demo
python main.py --agents     # Level 3: Agent comparison
python main.py --visualize  # Generate plots
```

## Related

- [abstraction-stages](https://github.com/HillaryDanan/abstraction-stages) — Developmental stages of abstraction demo

---

*Based on the Abstraction-Intelligence framework by Hillary Danan, PhD*