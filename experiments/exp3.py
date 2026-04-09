"""
Experiment 3: Methodology Comparison of Spread Conventions

Conducts a four-arm controlled comparison between:
  - Formula-faithful spread + Inventory-aware strategy
  - Formula-faithful spread + Symmetric benchmark
  - Table-faithful spread + Inventory-aware strategy
  - Table-faithful spread + Symmetric benchmark

All four arms use the same random numbers (CRN) to isolate the effect of
the spread convention on simulation outcomes.

Purpose: Determine which spread convention better reproduces the paper's
published numerical tables, and assess robustness of the main qualitative
claims to the spread ambiguity.

Random seed: 42 (documented for reproducibility).
"""

import warnings
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from src.analysis import (
    build_comparison_table,
    build_difference_table,
    compute_spread_diagnostics,
    format_results_markdown,
)
from src.params import SimParams
from src.plotting import (
    plot_four_arm_profit_histograms,
    plot_spread_comparison,
)
from src.simulation import PathResult, _simulate_single_path, extract_terminal_stats
from src.strategies import formula_faithful_spread, table_faithful_spread


def run_exp3(
    params: SimParams,
    results_dir: Path,
) -> Tuple[Dict[float, Dict[str, List[PathResult]]], List[str]]:
    """
    Run Experiment 3: Four-arm methodology comparison under matched random numbers.

    Parameters
    ----------
    params : SimParams
        Simulation parameters.
    results_dir : Path
        Directory to save output figures and tables.

    Returns
    -------
    Tuple[Dict[float, Dict[str, List[PathResult]]], List[str]]
        (all_results_by_gamma, summary_markdown_strings)
        all_results_by_gamma[gamma][config_key] = List[PathResult]
        config_key in {'formula_inventory', 'formula_symmetric',
                       'table_inventory', 'table_symmetric'}
    """
    results_dir.mkdir(parents=True, exist_ok=True)
    all_results: Dict[float, Dict[str, List[PathResult]]] = {}
    summary_tables: List[str] = []

    print("=" * 60)
    print("EXPERIMENT 3: Methodology Comparison of Spread Conventions")
    print("Four-arm simulation under Common Random Numbers (CRN)")
    print(f"Seed: {params.seed}")
    print("=" * 60)

    # Spread diagnostics
    spread_diag = compute_spread_diagnostics(params.gammas, params)
    print("\nSpread Diagnostics:")
    print(spread_diag.to_string(index=False))
    print()

    # Spread comparison plot
    formula_spreads = [formula_faithful_spread(0.0, g, params) for g in params.gammas]
    table_spreads = [table_faithful_spread(g, params) for g in params.gammas]
    paper_spreads = [1.33, 1.29, 1.15]  # approximate paper-reported values

    plot_spread_comparison(
        gammas=params.gammas,
        formula_spreads=formula_spreads,
        table_spreads=table_spreads,
        paper_spreads=paper_spreads,
        save_path=results_dir / "exp3_spread_comparison.png",
    )

    for gamma in params.gammas:
        print(f"\n--- gamma = {gamma} ---")

        # Create a fresh RNG seeded deterministically per gamma
        rng = np.random.default_rng([params.seed, int(gamma * 1000)])

        # Generate shared random numbers for all four arms (CRN)
        n_paths = params.n_paths
        n_steps = params.n_steps

        price_innovations = rng.choice(
            np.array([-1.0, 1.0]), size=(n_paths, n_steps)
        )
        uniform_ask = rng.uniform(0.0, 1.0, size=(n_paths, n_steps))
        uniform_bid = rng.uniform(0.0, 1.0, size=(n_paths, n_steps))

        # Run all four arms
        configs = [
            ("formula", "inventory"),
            ("formula", "symmetric"),
            ("table", "inventory"),
            ("table", "symmetric"),
        ]

        results_by_config: Dict[str, List[PathResult]] = {}

        for spread_type, strategy_type in configs:
            config_key = f"{spread_type}_{strategy_type}"
            path_results = []

            for i in range(n_paths):
                store = i == 0  # store path data for first path only
                result = _simulate_single_path(
                    gamma=gamma,
                    spread_type=spread_type,
                    strategy_type=strategy_type,
                    price_innovations=price_innovations[i],
                    uniform_ask=uniform_ask[i],
                    uniform_bid=uniform_bid[i],
                    params=params,
                    store_path=store,
                )
                path_results.append(result)

            results_by_config[config_key] = path_results

        all_results[gamma] = results_by_config

        # Verify all arms see identical price paths (first path check)
        _verify_crn_alignment(results_by_config, gamma)

        # Build comparison table
        comp_df = build_comparison_table(gamma, results_by_config, params)
        print(comp_df.to_string(index=False))

        # Build difference table
        diff_df = build_difference_table(gamma, results_by_config, params)
        print("\nDifference Table (Formula minus Table):")
        print(diff_df.to_string(index=False))

        # Collect markdown
        summary_tables.append(
            f"### EXP3 — gamma = {gamma}\n\n"
            f"**Comparison Table:**\n\n{comp_df.to_markdown(index=False)}\n\n"
            f"**Difference Table (Formula minus Table):**\n\n{diff_df.to_markdown(index=False)}\n"
        )

        # Four-arm profit histogram
        plot_four_arm_profit_histograms(
            results_by_config=results_by_config,
            gamma=gamma,
            params=params,
            save_path=results_dir / f"exp3_four_arm_profit_hist_gamma{gamma}.png",
        )

        print(f"  Figures saved for gamma={gamma}")

    # Print overall conclusions
    _print_exp3_conclusions(all_results, params.gammas, params)

    return all_results, summary_tables


def _verify_crn_alignment(
    results_by_config: Dict[str, List[PathResult]],
    gamma: float,
) -> None:
    """
    Verify that all four arms used the same random numbers by checking
    that terminal prices are identical across configurations.

    Parameters
    ----------
    results_by_config : Dict[str, List[PathResult]]
        Results for all four configurations.
    gamma : float
        Risk aversion coefficient (for error messages).
    """
    # Terminal prices should be identical across all arms (same price innovations)
    configs = list(results_by_config.keys())
    ref_prices = np.array([r.terminal_price for r in results_by_config[configs[0]]])

    for config_key in configs[1:]:
        prices = np.array([r.terminal_price for r in results_by_config[config_key]])
        max_diff = np.max(np.abs(prices - ref_prices))
        assert max_diff < 1e-10, (
            f"CRN alignment failed for gamma={gamma}: "
            f"terminal prices differ between {configs[0]} and {config_key} "
            f"by up to {max_diff:.2e}"
        )

    print(f"  CRN alignment verified: all four arms have identical price paths")


def _print_exp3_conclusions(
    all_results: Dict[float, Dict[str, List[PathResult]]],
    gammas: List[float],
    params: SimParams,
) -> None:
    """
    Print conclusions about which spread convention better matches the paper.

    Parameters
    ----------
    all_results : Dict[float, Dict[str, List[PathResult]]]
        Results by gamma and configuration.
    gammas : List[float]
        Risk aversion values.
    params : SimParams
        Simulation parameters.
    """
    paper_reported = {0.01: 1.33, 0.1: 1.29, 0.5: 1.15}

    print("\n" + "=" * 60)
    print("EXP3 CONCLUSIONS: Spread Convention Comparison")
    print("=" * 60)

    for gamma in gammas:
        formula_s = formula_faithful_spread(0.0, gamma, params)
        table_s = table_faithful_spread(gamma, params)
        paper_s = paper_reported.get(gamma, None)

        print(f"\ngamma = {gamma}:")
        print(f"  Formula spread (t=0): {formula_s:.4f}")
        print(f"  Table spread:         {table_s:.4f}")
        if paper_s:
            print(f"  Paper reported:       {paper_s:.4f}")
            print(
                f"  Closer to paper: "
                f"{'Table' if abs(table_s - paper_s) < abs(formula_s - paper_s) else 'Formula'}"
            )

        # Compare std profit reductions
        results = all_results[gamma]
        for spread_type in ["formula", "table"]:
            inv_stats = extract_terminal_stats(results[f"{spread_type}_inventory"])
            sym_stats = extract_terminal_stats(results[f"{spread_type}_symmetric"])
            reduction = sym_stats["std_profit"] - inv_stats["std_profit"]
            inv_reduction = sym_stats["std_inventory"] - inv_stats["std_inventory"]
            print(
                f"  [{spread_type.capitalize()}] Std Profit reduction: {reduction:.4f}, "
                f"Std Inventory reduction: {inv_reduction:.4f}"
            )
