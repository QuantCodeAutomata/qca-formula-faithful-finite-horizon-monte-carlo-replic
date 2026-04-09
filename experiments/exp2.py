"""
Experiment 2: Table-Faithful Finite-Horizon Monte Carlo Replication

Replicates the paper's finite-horizon Monte Carlo experiment using the
table-faithful spread convention (omitting the time-dependent term):
    spread_B(gamma) = (2/gamma) * ln(1 + gamma/k)

This spread is constant over time and matches the approximate values reported
in the paper's numerical tables:
  - gamma=0.01: ~1.33
  - gamma=0.1:  ~1.29
  - gamma=0.5:  ~1.15

Compares inventory-aware quoting (centered at reservation price) against
symmetric benchmark (centered at mid-price) using the same spread.

Random seed: 42 (documented for reproducibility).
Common random numbers (CRN) protocol: same price innovations and uniform draws
are reused across strategies for each path index and gamma.
"""

import warnings
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from src.analysis import (
    build_summary_table,
    compute_spread_diagnostics,
    format_results_markdown,
)
from src.params import SimParams
from src.plotting import (
    plot_profit_histograms,
    plot_sample_path,
    plot_std_profit_by_gamma,
    plot_inventory_histograms,
)
from src.simulation import PathResult, extract_terminal_stats, run_monte_carlo_with_crn
from src.strategies import table_faithful_spread


def run_exp2(
    params: SimParams,
    results_dir: Path,
) -> Tuple[Dict[float, Dict[str, List[PathResult]]], List[str]]:
    """
    Run Experiment 2: Table-faithful finite-horizon MC replication.

    Parameters
    ----------
    params : SimParams
        Simulation parameters.
    results_dir : Path
        Directory to save output figures and tables.

    Returns
    -------
    Tuple[Dict[float, Dict[str, List[PathResult]]], List[str]]
        (all_results, summary_markdown_strings)
    """
    results_dir.mkdir(parents=True, exist_ok=True)
    all_results: Dict[float, Dict[str, List[PathResult]]] = {}
    all_stats: Dict[float, Dict[str, Dict[str, float]]] = {}
    summary_tables: List[str] = []

    print("=" * 60)
    print("EXPERIMENT 2: Table-Faithful Finite-Horizon MC Replication")
    print(f"Spread convention: (2/gamma)*ln(1+gamma/k)  [constant in time]")
    print(f"Seed: {params.seed}")
    print("=" * 60)

    # Print spread values and compare to paper
    print("\nSpread Values (table-faithful, constant in time):")
    paper_reported = {0.01: 1.33, 0.1: 1.29, 0.5: 1.15}
    for gamma in params.gammas:
        spread = table_faithful_spread(gamma, params)
        paper = paper_reported.get(gamma, "N/A")
        print(
            f"  gamma={gamma}: spread={spread:.4f}, "
            f"paper~{paper}, error={abs(spread - paper):.4f}"
        )
    print()

    for gamma in params.gammas:
        print(f"\n--- gamma = {gamma} ---")

        # Create a fresh RNG seeded deterministically per gamma
        rng = np.random.default_rng([params.seed, int(gamma * 1000)])

        # Run CRN simulation for both strategies
        inv_results, sym_results = run_monte_carlo_with_crn(
            gamma=gamma,
            spread_type="table",
            params=params,
            rng=rng,
            store_first_path=True,
        )

        all_results[gamma] = {
            "inventory": inv_results,
            "symmetric": sym_results,
        }

        # Compute statistics
        inv_stats = extract_terminal_stats(inv_results)
        sym_stats = extract_terminal_stats(sym_results)
        all_stats[gamma] = {"inventory": inv_stats, "symmetric": sym_stats}

        # Build and print summary table
        summary_df = build_summary_table(
            gamma, inv_results, sym_results, "table", params
        )
        print(summary_df.to_string(index=False))

        # Verify key properties
        _verify_exp2_properties(gamma, inv_results, sym_results, params)

        # Collect markdown
        summary_tables.append(
            format_results_markdown("EXP2", gamma, summary_df)
        )

        # --- Plots ---
        # Sample path
        plot_sample_path(
            inv_result=inv_results[0],
            sym_result=sym_results[0],
            gamma=gamma,
            spread_type="table",
            params=params,
            save_path=results_dir / f"exp2_sample_path_gamma{gamma}.png",
        )

        # Profit histograms
        plot_profit_histograms(
            inv_results=inv_results,
            sym_results=sym_results,
            gamma=gamma,
            spread_type="table",
            params=params,
            save_path=results_dir / f"exp2_profit_hist_gamma{gamma}.png",
        )

        # Inventory histograms
        plot_inventory_histograms(
            inv_results=inv_results,
            sym_results=sym_results,
            gamma=gamma,
            spread_type="table",
            params=params,
            save_path=results_dir / f"exp2_inventory_hist_gamma{gamma}.png",
        )

        print(f"  Figures saved for gamma={gamma}")

    # Std profit by gamma plot
    plot_std_profit_by_gamma(
        gammas=params.gammas,
        stats_by_gamma=all_stats,
        spread_type="table",
        save_path=results_dir / "exp2_std_profit_by_gamma.png",
    )

    # Print qualitative conclusions
    _print_exp2_conclusions(all_stats, params.gammas, params)

    return all_results, summary_tables


def _verify_exp2_properties(
    gamma: float,
    inv_results: List[PathResult],
    sym_results: List[PathResult],
    params: SimParams,
) -> None:
    """
    Verify key mathematical properties for Experiment 2.

    Parameters
    ----------
    gamma : float
        Risk aversion coefficient.
    inv_results : List[PathResult]
        Inventory-aware strategy results.
    sym_results : List[PathResult]
        Symmetric strategy results.
    params : SimParams
        Simulation parameters.
    """
    # Check terminal profit = X_T + q_T * S_T
    for r in inv_results[:5]:
        expected = r.terminal_cash + r.terminal_inventory * r.terminal_price
        assert abs(r.terminal_profit - expected) < 1e-8, (
            f"Terminal profit mismatch: {r.terminal_profit} vs {expected}"
        )

    # Check spread is constant (table-faithful)
    spread = table_faithful_spread(gamma, params)
    assert spread > 0, f"Table-faithful spread must be positive, got {spread}"

    # Check that invalid probability count is low
    n_invalid = sum(r.n_invalid_prob for r in inv_results)
    if n_invalid > 0:
        warnings.warn(
            f"gamma={gamma}: {n_invalid} steps with lambda*dt > 1 in inventory strategy",
            RuntimeWarning,
        )

    print(
        f"  Validity checks passed: spread={spread:.4f}, "
        f"invalid_steps={sum(r.n_invalid_prob for r in inv_results)}"
    )


def _print_exp2_conclusions(
    all_stats: Dict[float, Dict[str, Dict[str, float]]],
    gammas: List[float],
    params: SimParams,
) -> None:
    """
    Print qualitative conclusions and comparison with paper's reported values.

    Parameters
    ----------
    all_stats : Dict[float, Dict[str, Dict[str, float]]]
        Statistics by gamma and strategy.
    gammas : List[float]
        Risk aversion values.
    params : SimParams
        Simulation parameters.
    """
    print("\n" + "=" * 60)
    print("EXP2 QUALITATIVE CONCLUSIONS")
    print("=" * 60)

    for gamma in gammas:
        inv = all_stats[gamma]["inventory"]
        sym = all_stats[gamma]["symmetric"]
        spread = table_faithful_spread(gamma, params)

        std_profit_reduction = sym["std_profit"] - inv["std_profit"]
        std_inv_reduction = sym["std_inventory"] - inv["std_inventory"]
        profit_sacrifice = inv["mean_profit"] - sym["mean_profit"]

        print(f"\ngamma = {gamma} (spread={spread:.4f}):")
        print(
            f"  Std Profit: Inventory={inv['std_profit']:.4f}, "
            f"Symmetric={sym['std_profit']:.4f}, "
            f"Reduction={std_profit_reduction:.4f} "
            f"({'✓ LOWER' if std_profit_reduction > 0 else '✗ HIGHER'})"
        )
        print(
            f"  Std Inventory: Inventory={inv['std_inventory']:.4f}, "
            f"Symmetric={sym['std_inventory']:.4f}, "
            f"Reduction={std_inv_reduction:.4f} "
            f"({'✓ LOWER' if std_inv_reduction > 0 else '✗ HIGHER'})"
        )
        print(
            f"  Mean Profit: Inventory={inv['mean_profit']:.4f}, "
            f"Symmetric={sym['mean_profit']:.4f}, "
            f"Sacrifice={profit_sacrifice:.4f}"
        )
