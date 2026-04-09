"""
Visualization utilities for the market-making simulation experiments.

Produces:
  - Sample path plots (mid-price, reservation price, bid, ask quotes)
  - Profit histograms comparing inventory-aware vs symmetric strategies
  - Bar charts of spread values by gamma and method
  - Inventory distribution plots
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for server environments
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import seaborn as sns

from src.params import SimParams
from src.simulation import PathResult

# Use a clean style
sns.set_theme(style="whitegrid", palette="muted")
COLORS = {
    "inventory": "#2196F3",   # blue
    "symmetric": "#FF5722",   # orange-red
    "formula": "#4CAF50",     # green
    "table": "#9C27B0",       # purple
}


def plot_sample_path(
    inv_result: PathResult,
    sym_result: PathResult,
    gamma: float,
    spread_type: str,
    params: SimParams,
    save_path: Optional[Path] = None,
) -> plt.Figure:
    """
    Plot one illustrative sample path showing mid-price, reservation price,
    bid and ask quotes for both strategies.

    Parameters
    ----------
    inv_result : PathResult
        Path result from inventory-aware strategy (must have path data stored).
    sym_result : PathResult
        Path result from symmetric strategy (must have path data stored).
    gamma : float
        Risk aversion coefficient.
    spread_type : str
        'formula' or 'table'.
    params : SimParams
        Simulation parameters.
    save_path : Optional[Path]
        If provided, save figure to this path.

    Returns
    -------
    plt.Figure
        The matplotlib figure.
    """
    assert inv_result.price_path is not None, "Path data not stored in inv_result"
    assert sym_result.price_path is not None, "Path data not stored in sym_result"

    n_steps = params.n_steps
    time_grid = np.linspace(0, params.T, n_steps + 1)

    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    spread_label = "Formula-Faithful" if spread_type == "formula" else "Table-Faithful"

    # --- Top panel: Inventory-aware strategy ---
    ax = axes[0]
    ax.plot(time_grid, inv_result.price_path, color="black", lw=1.5,
            label="Mid-price $S_t$", zorder=3)
    ax.plot(time_grid, inv_result.reservation_path, color=COLORS["inventory"],
            lw=1.5, linestyle="--", label="Reservation price $r_t$", zorder=3)
    ax.plot(time_grid[:-1], inv_result.ask_path[:-1], color="green",
            lw=0.8, linestyle=":", alpha=0.8, label="Ask $p^a_t$")
    ax.plot(time_grid[:-1], inv_result.bid_path[:-1], color="red",
            lw=0.8, linestyle=":", alpha=0.8, label="Bid $p^b_t$")
    ax.set_title(
        f"Inventory-Aware Strategy — {spread_label} Spread — $\\gamma={gamma}$",
        fontsize=11,
    )
    ax.set_ylabel("Price")
    ax.legend(loc="upper left", fontsize=8)

    # --- Bottom panel: Symmetric strategy ---
    ax = axes[1]
    ax.plot(time_grid, sym_result.price_path, color="black", lw=1.5,
            label="Mid-price $S_t$", zorder=3)
    ax.plot(time_grid[:-1], sym_result.ask_path[:-1], color="green",
            lw=0.8, linestyle=":", alpha=0.8, label="Ask $p^a_t$")
    ax.plot(time_grid[:-1], sym_result.bid_path[:-1], color="red",
            lw=0.8, linestyle=":", alpha=0.8, label="Bid $p^b_t$")
    ax.set_title(
        f"Symmetric Benchmark — {spread_label} Spread — $\\gamma={gamma}$",
        fontsize=11,
    )
    ax.set_xlabel("Time $t$")
    ax.set_ylabel("Price")
    ax.legend(loc="upper left", fontsize=8)

    fig.suptitle(
        f"Sample Path: Mid-price, Reservation Price, Bid & Ask Quotes\n"
        f"({spread_label} Spread, $\\gamma={gamma}$)",
        fontsize=12,
        y=1.01,
    )
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)

    return fig


def plot_profit_histograms(
    inv_results: List[PathResult],
    sym_results: List[PathResult],
    gamma: float,
    spread_type: str,
    params: SimParams,
    save_path: Optional[Path] = None,
) -> plt.Figure:
    """
    Plot overlaid profit histograms for inventory-aware vs symmetric strategies.

    Parameters
    ----------
    inv_results : List[PathResult]
        Results from inventory-aware strategy.
    sym_results : List[PathResult]
        Results from symmetric strategy.
    gamma : float
        Risk aversion coefficient.
    spread_type : str
        'formula' or 'table'.
    params : SimParams
        Simulation parameters.
    save_path : Optional[Path]
        If provided, save figure to this path.

    Returns
    -------
    plt.Figure
        The matplotlib figure.
    """
    inv_profits = np.array([r.terminal_profit for r in inv_results])
    sym_profits = np.array([r.terminal_profit for r in sym_results])

    spread_label = "Formula-Faithful" if spread_type == "formula" else "Table-Faithful"

    fig, ax = plt.subplots(figsize=(9, 5))

    bins = np.linspace(
        min(inv_profits.min(), sym_profits.min()),
        max(inv_profits.max(), sym_profits.max()),
        50,
    )

    ax.hist(
        inv_profits, bins=bins, alpha=0.55, color=COLORS["inventory"],
        label=f"Inventory-Aware (std={np.std(inv_profits, ddof=1):.2f})",
        density=True,
    )
    ax.hist(
        sym_profits, bins=bins, alpha=0.55, color=COLORS["symmetric"],
        label=f"Symmetric (std={np.std(sym_profits, ddof=1):.2f})",
        density=True,
    )

    ax.axvline(np.mean(inv_profits), color=COLORS["inventory"], lw=2,
               linestyle="--", label=f"Inv mean={np.mean(inv_profits):.2f}")
    ax.axvline(np.mean(sym_profits), color=COLORS["symmetric"], lw=2,
               linestyle="--", label=f"Sym mean={np.mean(sym_profits):.2f}")

    ax.set_title(
        f"Terminal Profit Distribution — {spread_label} Spread — $\\gamma={gamma}$",
        fontsize=11,
    )
    ax.set_xlabel("Terminal Profit $X_T + q_T S_T$")
    ax.set_ylabel("Density")
    ax.legend(fontsize=9)
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)

    return fig


def plot_inventory_histograms(
    inv_results: List[PathResult],
    sym_results: List[PathResult],
    gamma: float,
    spread_type: str,
    params: SimParams,
    save_path: Optional[Path] = None,
) -> plt.Figure:
    """
    Plot terminal inventory distributions for both strategies.

    Parameters
    ----------
    inv_results : List[PathResult]
        Results from inventory-aware strategy.
    sym_results : List[PathResult]
        Results from symmetric strategy.
    gamma : float
        Risk aversion coefficient.
    spread_type : str
        'formula' or 'table'.
    params : SimParams
        Simulation parameters.
    save_path : Optional[Path]
        If provided, save figure to this path.

    Returns
    -------
    plt.Figure
        The matplotlib figure.
    """
    inv_inv = np.array([r.terminal_inventory for r in inv_results])
    sym_inv = np.array([r.terminal_inventory for r in sym_results])

    spread_label = "Formula-Faithful" if spread_type == "formula" else "Table-Faithful"

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=False)

    for ax, data, label, color in [
        (axes[0], inv_inv, "Inventory-Aware", COLORS["inventory"]),
        (axes[1], sym_inv, "Symmetric", COLORS["symmetric"]),
    ]:
        unique, counts = np.unique(data, return_counts=True)
        ax.bar(unique, counts / len(data), color=color, alpha=0.7, width=0.6)
        ax.axvline(0, color="black", lw=1, linestyle="--")
        ax.set_title(
            f"{label}\nstd={np.std(data, ddof=1):.2f}, mean={np.mean(data):.2f}",
            fontsize=10,
        )
        ax.set_xlabel("Terminal Inventory $q_T$")
        ax.set_ylabel("Fraction of Paths")

    fig.suptitle(
        f"Terminal Inventory Distribution — {spread_label} Spread — $\\gamma={gamma}$",
        fontsize=11,
    )
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)

    return fig


def plot_spread_comparison(
    gammas: List[float],
    formula_spreads: List[float],
    table_spreads: List[float],
    paper_spreads: List[float],
    save_path: Optional[Path] = None,
) -> plt.Figure:
    """
    Bar chart comparing formula-faithful vs table-faithful spreads vs paper values.

    Parameters
    ----------
    gammas : List[float]
        Risk aversion values.
    formula_spreads : List[float]
        Formula-faithful spread values at t=0.
    table_spreads : List[float]
        Table-faithful spread values.
    paper_spreads : List[float]
        Approximate paper-reported spread values.
    save_path : Optional[Path]
        If provided, save figure to this path.

    Returns
    -------
    plt.Figure
        The matplotlib figure.
    """
    x = np.arange(len(gammas))
    width = 0.25

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(x - width, formula_spreads, width, label="Formula-Faithful (t=0)",
           color=COLORS["formula"], alpha=0.8)
    ax.bar(x, table_spreads, width, label="Table-Faithful (constant)",
           color=COLORS["table"], alpha=0.8)
    ax.bar(x + width, paper_spreads, width, label="Paper Reported (approx)",
           color="gray", alpha=0.8)

    ax.set_xticks(x)
    ax.set_xticklabels([f"$\\gamma={g}$" for g in gammas])
    ax.set_ylabel("Total Spread")
    ax.set_title("Spread Convention Comparison: Formula vs Table vs Paper")
    ax.legend()
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)

    return fig


def plot_four_arm_profit_histograms(
    results_by_config: Dict[str, List[PathResult]],
    gamma: float,
    params: SimParams,
    save_path: Optional[Path] = None,
) -> plt.Figure:
    """
    Plot profit histograms for all four configurations in Exp 3.

    Parameters
    ----------
    results_by_config : Dict[str, List[PathResult]]
        Keys: 'formula_inventory', 'formula_symmetric', 'table_inventory', 'table_symmetric'.
    gamma : float
        Risk aversion coefficient.
    params : SimParams
        Simulation parameters.
    save_path : Optional[Path]
        If provided, save figure to this path.

    Returns
    -------
    plt.Figure
        The matplotlib figure.
    """
    config_info = {
        "formula_inventory": ("Formula + Inventory", COLORS["formula"], "-"),
        "formula_symmetric": ("Formula + Symmetric", COLORS["formula"], "--"),
        "table_inventory": ("Table + Inventory", COLORS["table"], "-"),
        "table_symmetric": ("Table + Symmetric", COLORS["table"], "--"),
    }

    all_profits = np.concatenate(
        [np.array([r.terminal_profit for r in v]) for v in results_by_config.values()]
    )
    bins = np.linspace(all_profits.min(), all_profits.max(), 60)

    fig, ax = plt.subplots(figsize=(10, 5))

    for config_key, (label, color, ls) in config_info.items():
        profits = np.array([r.terminal_profit for r in results_by_config[config_key]])
        ax.hist(
            profits, bins=bins, alpha=0.4, color=color, linestyle=ls,
            label=f"{label} (std={np.std(profits, ddof=1):.2f})",
            density=True, histtype="stepfilled",
        )

    ax.set_title(
        f"Terminal Profit — All Four Configurations — $\\gamma={gamma}$",
        fontsize=11,
    )
    ax.set_xlabel("Terminal Profit $X_T + q_T S_T$")
    ax.set_ylabel("Density")
    ax.legend(fontsize=8)
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)

    return fig


def plot_std_profit_by_gamma(
    gammas: List[float],
    stats_by_gamma: Dict[float, Dict[str, Dict[str, float]]],
    spread_type: str,
    save_path: Optional[Path] = None,
) -> plt.Figure:
    """
    Plot standard deviation of terminal profit by gamma for both strategies.

    Parameters
    ----------
    gammas : List[float]
        Risk aversion values.
    stats_by_gamma : Dict[float, Dict[str, Dict[str, float]]]
        Nested dict: stats_by_gamma[gamma]['inventory'/'symmetric']['std_profit'].
    spread_type : str
        'formula' or 'table'.
    save_path : Optional[Path]
        If provided, save figure to this path.

    Returns
    -------
    plt.Figure
        The matplotlib figure.
    """
    spread_label = "Formula-Faithful" if spread_type == "formula" else "Table-Faithful"

    inv_stds = [stats_by_gamma[g]["inventory"]["std_profit"] for g in gammas]
    sym_stds = [stats_by_gamma[g]["symmetric"]["std_profit"] for g in gammas]

    fig, ax = plt.subplots(figsize=(7, 5))
    x = np.arange(len(gammas))
    width = 0.35

    ax.bar(x - width / 2, inv_stds, width, label="Inventory-Aware",
           color=COLORS["inventory"], alpha=0.8)
    ax.bar(x + width / 2, sym_stds, width, label="Symmetric",
           color=COLORS["symmetric"], alpha=0.8)

    ax.set_xticks(x)
    ax.set_xticklabels([f"$\\gamma={g}$" for g in gammas])
    ax.set_ylabel("Std Dev of Terminal Profit")
    ax.set_title(f"Profit Volatility by Risk Aversion — {spread_label} Spread")
    ax.legend()
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)

    return fig
