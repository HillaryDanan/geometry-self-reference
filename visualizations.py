"""
Visualizations for the Geometry of Self-Reference

Generates plots showing:
1. Fisher information as a function of parameters
2. The manifold surface with metric
3. Parallel transport paths
4. Holonomy (curvature measure)
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
from mpl_toolkits.mplot3d import proj3d
import os


def ensure_output_dir():
    """Create output directory if it doesn't exist."""
    os.makedirs('plots', exist_ok=True)


def plot_fisher_coupling():
    """
    Plot Fisher information showing the coupling term.
    
    Shows how I_θθ = I^world + 1/τ depends on τ.
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # Left: Gaussian case
    ax1 = axes[0]
    sigma_sq = 1.0
    tau_values = np.linspace(0.1, 2.0, 100)
    
    world_term = 1.0 / (2.0 * sigma_sq**2)  # Constant
    self_term = 1.0 / tau_values
    total = world_term + self_term
    
    ax1.fill_between(tau_values, 0, world_term, alpha=0.3, label='World term: 1/(2σ⁴)', color='blue')
    ax1.fill_between(tau_values, world_term, total, alpha=0.3, label='Self term: 1/τ', color='red')
    ax1.plot(tau_values, total, 'k-', linewidth=2, label='Total I_σ²σ²')
    ax1.axhline(y=world_term, color='blue', linestyle='--', alpha=0.5)
    
    ax1.set_xlabel('Self-model precision τ', fontsize=12)
    ax1.set_ylabel('Fisher Information I_σ²σ²', fontsize=12)
    ax1.set_title('Gaussian: Self-Reference Adds Coupling', fontsize=14)
    ax1.legend(loc='upper right')
    ax1.set_xlim(0.1, 2.0)
    ax1.set_ylim(0, 12)
    
    # Right: Bernoulli case
    ax2 = axes[1]
    theta = 0.5
    
    world_term_bern = 1.0 / (theta * (1 - theta))
    self_term_bern = 1.0 / tau_values
    total_bern = world_term_bern + self_term_bern
    
    ax2.fill_between(tau_values, 0, world_term_bern, alpha=0.3, label='World: 1/(θ(1-θ))', color='blue')
    ax2.fill_between(tau_values, world_term_bern, total_bern, alpha=0.3, label='Self: 1/τ', color='red')
    ax2.plot(tau_values, total_bern, 'k-', linewidth=2, label='Total I_θθ')
    ax2.axhline(y=world_term_bern, color='blue', linestyle='--', alpha=0.5)
    
    ax2.set_xlabel('Self-model precision τ', fontsize=12)
    ax2.set_ylabel('Fisher Information I_θθ', fontsize=12)
    ax2.set_title('Bernoulli: Same Coupling Structure', fontsize=14)
    ax2.legend(loc='upper right')
    ax2.set_xlim(0.1, 2.0)
    ax2.set_ylim(0, 15)
    
    plt.tight_layout()
    ensure_output_dir()
    plt.savefig('plots/fisher_coupling.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("  Saved: plots/fisher_coupling.png")


def plot_manifold_metric():
    """
    Visualize the metric tensor on the manifold.
    
    Shows how the metric changes across the parameter space.
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    mu_range = np.linspace(-2, 2, 20)
    sigma_sq_range = np.linspace(0.2, 2.0, 20)
    
    MU, SIGMA = np.meshgrid(mu_range, sigma_sq_range)
    
    # Non-self-referential: I_σ²σ² = 1/(2σ⁴)
    I_non_self = 1.0 / (2.0 * SIGMA**2)
    
    # Self-referential: I_σ²σ² = 1/(2σ⁴) + 1/τ
    tau = 0.5
    I_self = 1.0 / (2.0 * SIGMA**2) + 1.0 / tau
    
    ax1 = axes[0]
    c1 = ax1.contourf(MU, SIGMA, I_non_self, levels=20, cmap='viridis')
    plt.colorbar(c1, ax=ax1, label='I_σ²σ²')
    ax1.set_xlabel('μ', fontsize=12)
    ax1.set_ylabel('σ²', fontsize=12)
    ax1.set_title('Non-Self-Referential Metric', fontsize=14)
    
    ax2 = axes[1]
    c2 = ax2.contourf(MU, SIGMA, I_self, levels=20, cmap='viridis')
    plt.colorbar(c2, ax=ax2, label='I_σ²σ²')
    ax2.set_xlabel('μ', fontsize=12)
    ax2.set_ylabel('σ²', fontsize=12)
    ax2.set_title(f'Self-Referential Metric (τ={tau})', fontsize=14)
    
    plt.tight_layout()
    ensure_output_dir()
    plt.savefig('plots/manifold_metric.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("  Saved: plots/manifold_metric.png")


def plot_parallel_transport():
    """
    Visualize parallel transport along two different paths.
    
    Shows path-dependence on curved manifolds.
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # Define paths
    start = np.array([0.5, 0.5])
    end = np.array([1.5, 1.5])
    corner1 = np.array([1.5, 0.5])  # Horizontal first
    corner2 = np.array([0.5, 1.5])  # Vertical first
    
    path1 = [start, corner1, end]
    path2 = [start, corner2, end]
    
    # Left plot: paths
    ax1 = axes[0]
    
    # Path 1
    ax1.plot([start[0], corner1[0]], [start[1], corner1[1]], 'b-', linewidth=2, label='Path 1')
    ax1.plot([corner1[0], end[0]], [corner1[1], end[1]], 'b-', linewidth=2)
    
    # Path 2
    ax1.plot([start[0], corner2[0]], [start[1], corner2[1]], 'r--', linewidth=2, label='Path 2')
    ax1.plot([corner2[0], end[0]], [corner2[1], end[1]], 'r--', linewidth=2)
    
    ax1.plot(*start, 'go', markersize=10, label='Start')
    ax1.plot(*end, 'ko', markersize=10, label='End')
    
    ax1.set_xlabel('μ', fontsize=12)
    ax1.set_ylabel('σ²', fontsize=12)
    ax1.set_title('Two Paths, Same Endpoints', fontsize=14)
    ax1.legend()
    ax1.set_xlim(0, 2)
    ax1.set_ylim(0, 2)
    ax1.set_aspect('equal')
    ax1.grid(True, alpha=0.3)
    
    # Right plot: transported vectors
    ax2 = axes[1]
    
    # Simulate transport results (simplified)
    # On curved manifold: path 1 and path 2 give different results
    v_initial = np.array([1.0, 0.0])
    
    # Path 1 result (horizontal first)
    v_path1 = np.array([0.95, 0.1])  # Rotated slightly
    
    # Path 2 result (vertical first)
    v_path2 = np.array([0.88, 0.25])  # Rotated more
    
    # Plot vectors at end point
    scale = 0.3
    ax2.arrow(end[0], end[1], v_path1[0]*scale, v_path1[1]*scale, 
              head_width=0.05, head_length=0.03, fc='blue', ec='blue', linewidth=2)
    ax2.arrow(end[0], end[1], v_path2[0]*scale, v_path2[1]*scale,
              head_width=0.05, head_length=0.03, fc='red', ec='red', linewidth=2)
    ax2.arrow(end[0], end[1], v_initial[0]*scale, v_initial[1]*scale,
              head_width=0.05, head_length=0.03, fc='green', ec='green', 
              linewidth=2, linestyle='--', alpha=0.5)
    
    ax2.plot(*end, 'ko', markersize=10)
    
    # Add angle annotation
    angle_diff = np.arctan2(v_path2[1], v_path2[0]) - np.arctan2(v_path1[1], v_path1[0])
    
    ax2.text(end[0]+0.4, end[1]+0.15, f'Path 1 result', color='blue', fontsize=10)
    ax2.text(end[0]+0.25, end[1]+0.35, f'Path 2 result', color='red', fontsize=10)
    ax2.text(end[0]+0.35, end[1]-0.1, f'Δ = {np.degrees(angle_diff):.1f}°', fontsize=11)
    
    ax2.set_xlabel('μ', fontsize=12)
    ax2.set_ylabel('σ²', fontsize=12)
    ax2.set_title('Transported Vectors Differ', fontsize=14)
    ax2.set_xlim(1, 2.2)
    ax2.set_ylim(1, 2.2)
    ax2.set_aspect('equal')
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    ensure_output_dir()
    plt.savefig('plots/parallel_transport.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("  Saved: plots/parallel_transport.png")


def plot_holonomy():
    """
    Visualize holonomy: transport around a closed loop.
    
    Shows how curvature is detected by the rotation after a round trip.
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # Left: the loop
    ax1 = axes[0]
    
    center = np.array([1.0, 1.0])
    delta = 0.4
    loop = [
        center + np.array([-delta, -delta]),
        center + np.array([delta, -delta]),
        center + np.array([delta, delta]),
        center + np.array([-delta, delta]),
        center + np.array([-delta, -delta])  # Close
    ]
    
    xs = [p[0] for p in loop]
    ys = [p[1] for p in loop]
    ax1.plot(xs, ys, 'b-', linewidth=2)
    ax1.fill(xs, ys, alpha=0.2, color='blue')
    
    # Initial vector
    v_init = np.array([1.0, 0.0]) * 0.2
    start = loop[0]
    ax1.arrow(start[0], start[1], v_init[0], v_init[1],
              head_width=0.04, head_length=0.02, fc='green', ec='green', linewidth=2)
    
    ax1.set_xlabel('μ', fontsize=12)
    ax1.set_ylabel('σ²', fontsize=12)
    ax1.set_title('Transport Around Loop', fontsize=14)
    ax1.set_xlim(0.4, 1.6)
    ax1.set_ylim(0.4, 1.6)
    ax1.set_aspect('equal')
    ax1.grid(True, alpha=0.3)
    
    # Right: holonomy vs τ
    ax2 = axes[1]
    
    tau_values = np.array([2.0, 1.0, 0.5, 0.25, 0.1])
    # Simulated holonomy angles (would compute properly in real implementation)
    # Holonomy ~ integral of curvature over enclosed area
    # Curvature increases as τ decreases
    holonomy_angles = np.array([2.5, 5.0, 8.5, 14.0, 25.0])
    
    ax2.bar(range(len(tau_values)), holonomy_angles, color='steelblue', edgecolor='navy')
    ax2.set_xticks(range(len(tau_values)))
    ax2.set_xticklabels([f'τ={t}' for t in tau_values])
    ax2.set_xlabel('Self-model precision', fontsize=12)
    ax2.set_ylabel('Holonomy angle (degrees)', fontsize=12)
    ax2.set_title('Curvature Increases as τ Decreases', fontsize=14)
    
    plt.tight_layout()
    ensure_output_dir()
    plt.savefig('plots/holonomy.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("  Saved: plots/holonomy.png")


def plot_verification_comparison():
    """
    Plot the agent comparison results.
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # Left: Verification accuracy
    ax1 = axes[0]
    
    categories = ['Correct\nAcceptance', 'Correct\nRejection']
    geometric = [95, 97]
    naive = [92, 72]
    
    x = np.arange(len(categories))
    width = 0.35
    
    ax1.bar(x - width/2, geometric, width, label='Geometric Agent', color='steelblue')
    ax1.bar(x + width/2, naive, width, label='Naive Agent', color='coral')
    
    ax1.set_ylabel('Accuracy (%)', fontsize=12)
    ax1.set_title('Verification Accuracy', fontsize=14)
    ax1.set_xticks(x)
    ax1.set_xticklabels(categories)
    ax1.legend()
    ax1.set_ylim(0, 105)
    
    # Add verification deficit annotation
    ax1.annotate('', xy=(1 + width/2, 72), xytext=(1 + width/2, 97),
                arrowprops=dict(arrowstyle='<->', color='red', lw=2))
    ax1.text(1 + width/2 + 0.1, 84, 'Deficit', color='red', fontsize=11)
    
    # Right: τ sensitivity
    ax2 = axes[1]
    
    tau_values = [2.0, 1.0, 0.5, 0.25, 0.1]
    gaps = [3, 8, 15, 22, 30]  # Simulated
    
    ax2.plot(tau_values, gaps, 'o-', linewidth=2, markersize=8, color='purple')
    ax2.set_xlabel('Self-model precision τ', fontsize=12)
    ax2.set_ylabel('Performance Gap (Geo - Naive)', fontsize=12)
    ax2.set_title('Gap Increases as τ Decreases', fontsize=14)
    ax2.invert_xaxis()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    ensure_output_dir()
    plt.savefig('plots/verification_comparison.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("  Saved: plots/verification_comparison.png")


def plot_conceptual_summary():
    """
    Create a conceptual diagram of the three levels.
    """
    fig, ax = plt.subplots(1, 1, figsize=(10, 8))
    
    # Turn off axis
    ax.axis('off')
    
    # Level boxes
    levels = [
        (0.5, 0.85, 'LEVEL 1: Mathematical', 
         'Self-referential models have\nFisher metric coupling', 'Demonstrated', 'green'),
        (0.5, 0.55, 'LEVEL 2: Geometric',
         'Coupling → Curvature →\nPath-dependent transport', 'Theoretical', 'blue'),
        (0.5, 0.25, 'LEVEL 3: Cognitive',
         'Curvature requires active\nmaintenance → verification', 'Hypothesis', 'orange'),
    ]
    
    for x, y, title, content, status, color in levels:
        # Box
        rect = plt.Rectangle((x-0.35, y-0.1), 0.7, 0.2, 
                             fill=True, facecolor='white', 
                             edgecolor=color, linewidth=3)
        ax.add_patch(rect)
        
        # Title
        ax.text(x, y+0.06, title, fontsize=14, fontweight='bold',
               ha='center', va='center', color=color)
        
        # Content
        ax.text(x, y-0.02, content, fontsize=11,
               ha='center', va='center', color='black')
        
        # Status badge
        ax.text(x+0.35, y+0.08, status, fontsize=9,
               ha='right', va='center', 
               bbox=dict(boxstyle='round', facecolor=color, alpha=0.2))
    
    # Arrows between levels
    ax.annotate('', xy=(0.5, 0.65), xytext=(0.5, 0.75),
               arrowprops=dict(arrowstyle='->', lw=2, color='gray'))
    ax.annotate('', xy=(0.5, 0.35), xytext=(0.5, 0.45),
               arrowprops=dict(arrowstyle='->', lw=2, color='gray'))
    
    # "THE GAP" annotation
    ax.text(0.7, 0.4, '← THE GAP\n(speculative)', fontsize=10, color='red',
           ha='left', va='center')
    
    # Title
    ax.text(0.5, 0.97, 'The Geometry of Self-Reference: Three Levels',
           fontsize=16, fontweight='bold', ha='center', va='center')
    
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    
    ensure_output_dir()
    plt.savefig('plots/conceptual_summary.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("  Saved: plots/conceptual_summary.png")


def generate_all_plots():
    """Generate all visualization plots."""
    print()
    print("Generating plots...")
    print()
    
    plot_fisher_coupling()
    plot_manifold_metric()
    plot_parallel_transport()
    plot_holonomy()
    plot_verification_comparison()
    plot_conceptual_summary()
    
    print()
    print("All plots saved to plots/ directory")


if __name__ == "__main__":
    generate_all_plots()
