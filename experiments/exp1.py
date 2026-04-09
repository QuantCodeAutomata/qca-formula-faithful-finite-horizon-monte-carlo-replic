"""
Experiment 1: Formula-Faithful Finite-Horizon Monte Carlo Replication

Replicates the paper's finite-horizon Monte Carlo experiment using the
formula-faithful spread convention:
    spread_A(t, gamma) = gamma * sigma^2 * (T-t) + (2/gamma) * ln(1 + gamma/k)

Compares inventory-aware quoting (centered at reservation price) against
symmetric benchmark (centered at mid-price) using the same spread.

Research objectives:
  1. Verify inventory-aware strategy reduces std of terminal profit.
  2. Verify inventory-aware strategy reduces std of terminal inventory.
  3. Verify quote center equals reservation price for inventory strategy.
  4. Assess that differences increase with gamma.
  5. Reproduce qualitative profit-risk tradeoff from the paper.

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
from src.strategies import formula_faithful_spread


def run_exp1(
    params: SimParams,
    results_dir: Path,
) -> Dict[float, Dict[str, object]]:
    """
    Run Experiment 1: Formula-faithful finite-horizon MC replication.

    Parameters
    ----------
    params : SimParams
        Simulation parameters.
    results_dir : Path
        Directory to save output figures and tables.

    Returns
    -------
    Dict[float, Dict[str, object]]
        Nested dict: results[gamma]['inventory'/'symmetric'] = List[PathResult].
    """
    results_dir.mkdir(parents=True, exist_ok=True)
    all_results: Dict[float, Dict[str, List[PathResult]]] = {}
    all_stats: Dict[float, Dict[str, Dict[str, float]]] = {}
    summary_tables: List[str] = []

    print("=" * 60)
    print("EXPERIMENT 1: Formula-Faithful Finite-Horizon MC Replication")
    print(f"Spread convention: gamma*sigma^2*(T-t) + (2/gamma)*ln(1+gamma/k)")
    print(f"Seed: {params.seed}")
    print("=" * 60)

    # Print spread diagnostics
    spread_diag = compute_spread_diagnostics(params.gammas, params)
    print("\nSpread Diagnostics (formula-faithful at t=0):")
    print(spread_diag.to_string(index=False))
    print()

    for gamma in params.gammas:
        print(f"\n--- gamma = {gamma} ---")

        # Create a fresh RNG seeded deterministically per gamma
        rng = np.random.default_rng([params.seed, int(gamma * 1000)])

        # Run CRN simulation for both strategies
        inv_results, sym_results = run_monte_carlo_with_crn(
            gamma=gamma,
            spread_type="formula",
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
            gamma, inv_results, sym_results, "formula", params
        )
        print(summary_df.to_string(index=False))

        # Verify key properties
        _verify_exp1_properties(gamma, inv_results, sym_results, params)

        # Collect markdown
        summary_tables.append(
            format_results_markdown("EXP1", gamma, summary_df)
        )

        # --- Plots ---
        # Sample path
        plot_sample_path(
            inv_result=inv_results[0],
            sym_result=sym_results[0],
            gamma=gamma,
            spread_type="formula",
            params=params,
            save_path=results_dir / f"exp1_sample_path_gamma{gamma}.png",
        )

        # Profit histograms
        plot_profit_histograms(
            inv_results=inv_results,
            sym_results=sym_results,
            gamma=gamma,
            spread_type="formula",
            params=params,
            save_path=results_dir / f"exp1_profit_hist_gamma{gamma}.png",
        )

        # Inventory histograms
        plot_inventory_histograms(
            inv_results=inv_results,
            sym_results=sym_results,
            gamma=gamma,
            spread_type="formula",
            params=params,
            save_path=results_dir / f"exp1_inventory_hist_gamma{gamma}.png",
        )

        print(f"  Figures saved for gamma={gamma}")

    # Std profit by gamma plot
    plot_std_profit_by_gamma(
        gammas=params.gammas,
        stats_by_gamma=all_stats,
        spread_type="formula",
        save_path=results_dir / "exp1_std_profit_by_gamma.png",
    )

    # Print qualitative conclusions
    _print_exp1_conclusions(all_stats, params.gammas)

    return all_results, summary_tables


def _verify_exp1_properties(
    gamma: float,
    inv_results: List[PathResult],
    sym_results: List[PathResult],
    params: SimParams,
) -> None:
    """
    Verify key mathematical properties of the simulation.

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

    # Check spread at t=0 is positive
    spread_t0 = formula_faithful_spread(0.0, gamma, params)
    assert spread_t0 > 0, f"Spread at t=0 must be positive, got {spread_t0}"

    # Check spread at t=T-dt is smaller than at t=0 (time-dependent term shrinks)
    spread_tT = formula_faithful_spread(params.T - params.dt, gamma, params)
    assert spread_tT < spread_t0, (
        f"Formula-faithful spread should decrease over time: "
        f"t=0: {spread_t0:.4f}, t=T-dt: {spread_tT:.4f}"
    )

    # Check that invalid probability count is low
    n_invalid = sum(r.n_invalid_prob for r in inv_results)
    if n_invalid > 0:
        warnings.warn(
            f"gamma={gamma}: {n_invalid} steps with lambda*dt > 1 in inventory strategy",
            RuntimeWarning,
        )

    print(
        f"  Validity checks passed: spread(t=0)={spread_t0:.4f}, "
        f"spread(t=T-dt)={spread_tT:.4f}, "
        f"invalid_steps={sum(r.n_invalid_prob for r in inv_results)}"
    )


def _print_exp1_conclusions(
    all_stats: Dict[float, Dict[str, Dict[str, float]]],
    gammas: List[float],
) -> None:
    """
    Print qualitative conclusions comparing strategies across gamma values.

    Parameters
    ----------
    all_stats : Dict[float, Dict[str, Dict[str, float]]]
        Statistics by gamma and strategy.
    gammas : List[float]
        Risk aversion values.
    """
    print("\n" + "=" * 60)
    print("EXP1 QUALITATIVE CONCLUSIONS")
    print("=" * 60)

    for gamma in gammas:
        inv = all_stats[gamma]["inventory"]
        sym = all_stats[gamma]["symmetric"]

        std_profit_reduction = sym["std_profit"] - inv["std_profit"]
        std_inv_reduction = sym["std_inventory"] - inv["std_inventory"]
        profit_sacrifice = inv["mean_profit"] - sym["mean_profit"]

        print(f"\ngamma = {gamma}:")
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
