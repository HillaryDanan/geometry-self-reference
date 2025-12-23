#!/usr/bin/env python3
"""
Geometry of Self-Reference: Computational Demonstration

A demonstration of information-geometric foundations for self-state.

Run:
    python main.py              # Full demo
    python main.py --fisher     # Level 1: Fisher information
    python main.py --transport  # Level 2: Parallel transport
    python main.py --agents     # Level 3: Agent comparison
    python main.py --visualize  # Generate plots

Based on: Danan, H. (2025). The Geometry of Self-Reference.
"""

import argparse
import sys


def print_banner():
    """Print the framework banner."""
    print()
    print("╔" + "═" * 62 + "╗")
    print("║" + " " * 62 + "║")
    print("║" + "  THE GEOMETRY OF SELF-REFERENCE".center(62) + "║")
    print("║" + " " * 62 + "║")
    print("║" + "  Information-Theoretic Foundations for Self-State".center(62) + "║")
    print("║" + " " * 62 + "║")
    print("╚" + "═" * 62 + "╝")
    print()


def print_framework_summary():
    """Print the three-level framework."""
    print("THE THREE-LEVEL STRUCTURE:")
    print("-" * 62)
    print()
    print("Level 1: MATHEMATICAL (Demonstrated)")
    print("  Self-referential models have Fisher information with")
    print("  metric coupling between self and world parameters.")
    print("  → I_θθ = I^world + 1/τ")
    print()
    print("Level 2: GEOMETRIC (Theoretical)")
    print("  Coupling produces curvature. On curved manifolds,")
    print("  parallel transport is path-dependent.")
    print("  → Maintaining held values requires active tracking")
    print()
    print("Level 3: COGNITIVE (Hypothesis)")
    print("  This geometric structure explains why self-modeling")
    print("  systems can verify their computations.")
    print("  → SPECULATIVE — the experiment tests prediction, not mechanism")
    print()
    print("THE KEY INSIGHT:")
    print("-" * 62)
    print()
    print("Self-referential statistics have different GEOMETRY.")
    print("The geometry of self-dimensions is entangled with world-dimensions.")
    print()
    print("On flat manifolds: hold a value, it stays constant.")
    print("On curved manifolds: hold a value, it must be actively transported.")
    print()
    print("If inference = movement on the manifold,")
    print("and holding = parallel transport,")
    print("then self-referential systems MUST do active maintenance.")
    print()
    print("This is the geometric foundation of hold-and-check.")
    print()


def main():
    parser = argparse.ArgumentParser(
        description="Geometry of Self-Reference Demonstration",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py              Run full demonstration
  python main.py --fisher     Level 1: Fisher information coupling
  python main.py --transport  Level 2: Parallel transport
  python main.py --agents     Level 3: Agent comparison  
  python main.py --visualize  Generate plots
  python main.py --summary    Framework summary only
        """
    )
    
    parser.add_argument('--fisher', action='store_true',
                        help='Level 1: Fisher information demo')
    parser.add_argument('--transport', action='store_true',
                        help='Level 2: Parallel transport demo')
    parser.add_argument('--agents', action='store_true',
                        help='Level 3: Agent comparison demo')
    parser.add_argument('--visualize', action='store_true',
                        help='Generate visualization plots')
    parser.add_argument('--summary', action='store_true',
                        help='Show framework summary')
    parser.add_argument('--all', action='store_true',
                        help='Run everything (default)')
    
    args = parser.parse_args()
    
    print_banner()
    
    # If no args, run all
    if len(sys.argv) == 1:
        args.all = True
    
    if args.summary:
        print_framework_summary()
        return
    
    if args.fisher:
        from fisher_info import demo_fisher_info
        demo_fisher_info()
        return
    
    if args.transport:
        from parallel_transport import demo_parallel_transport
        demo_parallel_transport()
        return
    
    if args.agents:
        from agent_comparison import demo_agent_comparison
        demo_agent_comparison()
        return
    
    if args.visualize:
        from visualizations import generate_all_plots
        generate_all_plots()
        return
    
    if args.all:
        print_framework_summary()
        
        print()
        input("Press Enter to continue to Level 1 (Fisher Information)...")
        print()
        
        from fisher_info import demo_fisher_info
        demo_fisher_info()
        
        print()
        input("Press Enter to continue to Level 2 (Parallel Transport)...")
        print()
        
        from parallel_transport import demo_parallel_transport
        demo_parallel_transport()
        
        print()
        input("Press Enter to continue to Level 3 (Agent Comparison)...")
        print()
        
        from agent_comparison import demo_agent_comparison
        demo_agent_comparison()
        
        print()
        print("Generate visualization plots? (y/n): ", end="")
        if input().lower() == 'y':
            from visualizations import generate_all_plots
            generate_all_plots()
        
        print()
        print("╔" + "═" * 62 + "╗")
        print("║" + " DEMONSTRATION COMPLETE ".center(62) + "║")
        print("╚" + "═" * 62 + "╝")
        print()
        print("Key takeaways:")
        print()
        print("1. Level 1 (Math): Self-reference creates metric coupling")
        print("   → Demonstrated for Gaussian and Bernoulli")
        print()
        print("2. Level 2 (Geometry): Coupling → curvature → path-dependent transport")
        print("   → Standard differential geometry")
        print()
        print("3. Level 3 (Cognitive): This explains verification capacity")
        print("   → HYPOTHESIS — requires experimental test")
        print()
        print("The math is solid. The cognitive connection is a leap.")
        print("The architectural experiment tests the prediction without")
        print("confirming the mechanism.")
        print()


if __name__ == "__main__":
    main()
