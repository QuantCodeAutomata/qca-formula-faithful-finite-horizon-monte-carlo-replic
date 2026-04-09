"""
Analysis and reporting utilities for the market-making simulation experiments.

Provides functions to aggregate results, build summary tables, and compute
diagnostic statistics across gamma values and strategy types.
"""

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.params import SimParams
from src.simulation import PathResult, extract_terminal_stats
from src.strategies import formula_faithful_spread, table_faithful_spread


def build_summary_table(
    gamma: float,
    inventory_results: List[PathResult],
    symmetric_results: List[PathResult],
    spread_type: str,
    params: SimParams,
) -> pd.DataFrame:
    """
    Build a summary statistics table for a given gamma value.

    Parameters
    ----------
    gamma : float
        Risk aversion coefficient.
    inventory_results : List[PathResult]
        Results from the inventory-aware strategy.
    symmetric_results : List[PathResult]
        Results from the symmetric benchmark strategy.
    spread_type : str
        'formula' or 'table' (used to compute the spread value for display).
    params : SimParams
        Simulation parameters.

    Returns
    -------
    pd.DataFrame
        Summary table with columns: Strategy, Spread, Mean Profit, Std Profit,
        Mean Final Inventory, Std Final Inventory.
    """
    inv_stats = extract_terminal_stats(inventory_results)
    sym_stats = extract_terminal_stats(symmetric_results)

    # Compute representative spread (at t=0 for formula-faithful, constant for table)
    if spread_type == "formula":
        spread_val = formula_faithful_spread(0.0, gamma, params)
        spread_label = f"formula (t=0): {spread_val:.4f}"
    else:
        spread_val = table_faithful_spread(gamma, params)
        spread_label = f"table: {spread_val:.4f}"

    rows = [
        {
            "Strategy": "Inventory-Aware",
            "Spread": spread_label,
            "Mean Profit": round(inv_stats["mean_profit"], 4),
            "Std Profit": round(inv_stats["std_profit"], 4),
            "Mean Final Inventory": round(inv_stats["mean_inventory"], 4),
            "Std Final Inventory": round(inv_stats["std_inventory"], 4),
            "Mean Ask Fills": round(inv_stats["mean_ask_fills"], 2),
            "Mean Bid Fills": round(inv_stats["mean_bid_fills"], 2),
        },
        {
            "Strategy": "Symmetric Benchmark",
            "Spread": spread_label,
            "Mean Profit": round(sym_stats["mean_profit"], 4),
            "Std Profit": round(sym_stats["std_profit"], 4),
            "Mean Final Inventory": round(sym_stats["mean_inventory"], 4),
            "Std Final Inventory": round(sym_stats["std_inventory"], 4),
            "Mean Ask Fills": round(sym_stats["mean_ask_fills"], 2),
            "Mean Bid Fills": round(sym_stats["mean_bid_fills"], 2),
        },
    ]
    return pd.DataFrame(rows)


def build_comparison_table(
    gamma: float,
    results_by_config: Dict[str, List[PathResult]],
    params: SimParams,
) -> pd.DataFrame:
    """
    Build a comparison table for Exp 3 with all four configurations.

    Parameters
    ----------
    gamma : float
        Risk aversion coefficient.
    results_by_config : Dict[str, List[PathResult]]
        Keys are config names like 'formula_inventory', 'formula_symmetric',
        'table_inventory', 'table_symmetric'.
    params : SimParams
        Simulation parameters.

    Returns
    -------
    pd.DataFrame
        Comparison table indexed by configuration.
    """
    rows = []
    config_labels = {
        "formula_inventory": ("Formula-Faithful", "Inventory-Aware"),
        "formula_symmetric": ("Formula-Faithful", "Symmetric"),
        "table_inventory": ("Table-Faithful", "Inventory-Aware"),
        "table_symmetric": ("Table-Faithful", "Symmetric"),
    }

    spread_values = {
        "formula": formula_faithful_spread(0.0, gamma, params),
        "table": table_faithful_spread(gamma, params),
    }

    for config_key, (spread_label, strategy_label) in config_labels.items():
        spread_type = config_key.split("_")[0]
        stats = extract_terminal_stats(results_by_config[config_key])
        rows.append(
            {
                "Spread Method": spread_label,
                "Strategy": strategy_label,
                "Spread Value (t=0)": round(spread_values[spread_type], 4),
                "Mean Profit": round(stats["mean_profit"], 4),
                "Std Profit": round(stats["std_profit"], 4),
                "Mean Final Inventory": round(stats["mean_inventory"], 4),
                "Std Final Inventory": round(stats["std_inventory"], 4),
                "Mean Ask Fills": round(stats["mean_ask_fills"], 2),
                "Mean Bid Fills": round(stats["mean_bid_fills"], 2),
            }
        )
    return pd.DataFrame(rows)


def build_difference_table(
    gamma: float,
    results_by_config: Dict[str, List[PathResult]],
    params: SimParams,
) -> pd.DataFrame:
    """
    Build a difference table showing Method A minus Method B for each strategy.

    Parameters
    ----------
    gamma : float
        Risk aversion coefficient.
    results_by_config : Dict[str, List[PathResult]]
        Keys: 'formula_inventory', 'formula_symmetric', 'table_inventory', 'table_symmetric'.
    params : SimParams
        Simulation parameters.

    Returns
    -------
    pd.DataFrame
        Difference table (formula minus table) for each strategy.
    """
    metrics = ["mean_profit", "std_profit", "mean_inventory", "std_inventory"]
    rows = []

    for strategy in ["inventory", "symmetric"]:
        formula_stats = extract_terminal_stats(results_by_config[f"formula_{strategy}"])
        table_stats = extract_terminal_stats(results_by_config[f"table_{strategy}"])
        row = {
            "Strategy": "Inventory-Aware" if strategy == "inventory" else "Symmetric",
        }
        for m in metrics:
            row[f"Formula-Table ({m})"] = round(formula_stats[m] - table_stats[m], 4)
        rows.append(row)

    return pd.DataFrame(rows)


def compute_spread_diagnostics(
    gammas: List[float], params: SimParams
) -> pd.DataFrame:
    """
    Compute and compare spread values for both conventions across gamma values.

    Parameters
    ----------
    gammas : List[float]
        Risk aversion values.
    params : SimParams
        Simulation parameters.

    Returns
    -------
    pd.DataFrame
        Table with columns: gamma, formula_spread_t0, table_spread,
        difference, paper_reported (approximate).
    """
    paper_reported = {0.01: 1.33, 0.1: 1.29, 0.5: 1.15}
    rows = []
    for g in gammas:
        formula_s = formula_faithful_spread(0.0, g, params)
        table_s = table_faithful_spread(g, params)
        rows.append(
            {
                "gamma": g,
                "Formula Spread (t=0)": round(formula_s, 4),
                "Table Spread (constant)": round(table_s, 4),
                "Difference (Formula-Table at t=0)": round(formula_s - table_s, 4),
                "Paper Reported (approx)": paper_reported.get(g, "N/A"),
                "Table vs Paper Error": round(
                    abs(table_s - paper_reported.get(g, table_s)), 4
                ),
            }
        )
    return pd.DataFrame(rows)


def format_results_markdown(
    exp_id: str,
    gamma: float,
    summary_df: pd.DataFrame,
    extra_info: Optional[str] = None,
) -> str:
    """
    Format a summary table as a Markdown string for RESULTS.md.

    Parameters
    ----------
    exp_id : str
        Experiment identifier (e.g., 'exp1').
    gamma : float
        Risk aversion coefficient.
    summary_df : pd.DataFrame
        Summary statistics table.
    extra_info : Optional[str]
        Additional text to include.

    Returns
    -------
    str
        Markdown-formatted string.
    """
    lines = [
        f"### {exp_id.upper()} — gamma = {gamma}",
        "",
        summary_df.to_markdown(index=False),
        "",
    ]
    if extra_info:
        lines.append(extra_info)
        lines.append("")
    return "\n".join(lines)
