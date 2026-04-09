"""
Core Monte Carlo simulation engine for the Avellaneda-Stoikov finite-horizon
market-making model.

Simulation convention (documented explicitly per methodology):
  - Event ordering within each dt: compute quotes from state at time t,
    simulate executions over [t, t+dt], then update price to S_{t+dt}.
  - Simultaneous fills: allowed via two independent Bernoulli draws per step
    (one for ask, one for bid). This is consistent with treating arrivals on
    each side as independent Poisson approximations.
  - Common random numbers: the same price innovations and uniform draws are
    reused across strategies for a given path index and gamma to reduce
    Monte Carlo noise in strategy comparisons.

Custom implementation — Context7 found no library equivalent for this specific
Avellaneda-Stoikov finite-horizon simulation (paper Eq. 3.18).
"""

import warnings
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from src.params import SimParams
from src.strategies import (
    arrival_intensity,
    compute_quotes_inventory_aware,
    compute_quotes_symmetric,
    formula_faithful_spread,
    table_faithful_spread,
)


@dataclass
class PathResult:
    """
    Stores the terminal and diagnostic results for a single simulated path.

    Attributes
    ----------
    terminal_profit : float
        X_T + q_T * S_T (marked-to-market terminal P&L).
    terminal_inventory : int
        q_T (inventory at end of horizon).
    terminal_cash : float
        X_T (cash at end of horizon).
    terminal_price : float
        S_T (mid-price at end of horizon).
    n_ask_fills : int
        Total number of ask-side fills.
    n_bid_fills : int
        Total number of bid-side fills.
    n_simultaneous_fills : int
        Number of steps with both bid and ask filled simultaneously.
    n_invalid_prob : int
        Number of steps where lambda*dt > 1 (Bernoulli approximation violated).
    price_path : Optional[np.ndarray]
        Full price path (only stored if requested).
    inventory_path : Optional[np.ndarray]
        Full inventory path (only stored if requested).
    reservation_path : Optional[np.ndarray]
        Full reservation price path (only stored if requested).
    ask_path : Optional[np.ndarray]
        Full ask quote path (only stored if requested).
    bid_path : Optional[np.ndarray]
        Full bid quote path (only stored if requested).
    """

    terminal_profit: float = 0.0
    terminal_inventory: int = 0
    terminal_cash: float = 0.0
    terminal_price: float = 0.0
    n_ask_fills: int = 0
    n_bid_fills: int = 0
    n_simultaneous_fills: int = 0
    n_invalid_prob: int = 0
    price_path: Optional[np.ndarray] = None
    inventory_path: Optional[np.ndarray] = None
    reservation_path: Optional[np.ndarray] = None
    ask_path: Optional[np.ndarray] = None
    bid_path: Optional[np.ndarray] = None


def _simulate_single_path(
    gamma: float,
    spread_type: str,
    strategy_type: str,
    price_innovations: np.ndarray,
    uniform_ask: np.ndarray,
    uniform_bid: np.ndarray,
    params: SimParams,
    store_path: bool = False,
) -> PathResult:
    """
    Simulate a single market-making path.

    Parameters
    ----------
    gamma : float
        Risk aversion coefficient.
    spread_type : str
        'formula' for formula-faithful spread, 'table' for table-faithful spread.
    strategy_type : str
        'inventory' for inventory-aware strategy, 'symmetric' for symmetric benchmark.
    price_innovations : np.ndarray
        Array of +1/-1 price innovations of shape (n_steps,).
    uniform_ask : np.ndarray
        Uniform random draws for ask execution of shape (n_steps,).
    uniform_bid : np.ndarray
        Uniform random draws for bid execution of shape (n_steps,).
    params : SimParams
        Simulation parameters.
    store_path : bool
        If True, store full time series of price, inventory, reservation price,
        ask, and bid quotes.

    Returns
    -------
    PathResult
        Terminal and diagnostic results for this path.
    """
    n_steps = params.n_steps
    price_inc = params.price_increment

    # Initialize state
    S = params.S0
    X = params.X0
    q = params.q0

    n_ask_fills = 0
    n_bid_fills = 0
    n_simultaneous = 0
    n_invalid = 0

    if store_path:
        price_arr = np.empty(n_steps + 1)
        inv_arr = np.empty(n_steps + 1, dtype=int)
        res_arr = np.empty(n_steps + 1)
        ask_arr = np.empty(n_steps + 1)
        bid_arr = np.empty(n_steps + 1)
        price_arr[0] = S
        inv_arr[0] = q

    for step in range(n_steps):
        t = step * params.dt

        # --- Compute spread ---
        if spread_type == "formula":
            spread = formula_faithful_spread(t, gamma, params)
        else:
            spread = table_faithful_spread(gamma, params)

        # --- Compute quotes ---
        if strategy_type == "inventory":
            ask_price, bid_price, delta_ask, delta_bid = compute_quotes_inventory_aware(
                S, q, t, gamma, spread, params
            )
        else:
            ask_price, bid_price, delta_ask, delta_bid = compute_quotes_symmetric(
                S, q, t, gamma, spread, params
            )

        # --- Compute execution probabilities ---
        lam_ask = arrival_intensity(delta_ask, params)
        lam_bid = arrival_intensity(delta_bid, params)
        p_ask = lam_ask * params.dt
        p_bid = lam_bid * params.dt

        # Monitor Bernoulli validity
        if p_ask > 1.0 or p_bid > 1.0:
            n_invalid += 1
            p_ask = min(p_ask, 1.0)
            p_bid = min(p_bid, 1.0)

        # --- Simulate executions using common random numbers ---
        ask_filled = uniform_ask[step] < p_ask
        bid_filled = uniform_bid[step] < p_bid

        if ask_filled and bid_filled:
            n_simultaneous += 1

        # --- Update cash and inventory ---
        if ask_filled:
            X += ask_price
            q -= 1
            n_ask_fills += 1

        if bid_filled:
            X -= bid_price
            q += 1
            n_bid_fills += 1

        # --- Store path data before price update ---
        if store_path:
            from src.strategies import reservation_price as res_price_fn
            res_arr[step] = res_price_fn(S, q, t, gamma, params)
            ask_arr[step] = ask_price
            bid_arr[step] = bid_price

        # --- Update mid-price (after executions) ---
        S += price_innovations[step] * price_inc

        if store_path:
            price_arr[step + 1] = S
            inv_arr[step + 1] = q

    # Terminal valuation
    terminal_profit = X + q * S

    result = PathResult(
        terminal_profit=terminal_profit,
        terminal_inventory=q,
        terminal_cash=X,
        terminal_price=S,
        n_ask_fills=n_ask_fills,
        n_bid_fills=n_bid_fills,
        n_simultaneous_fills=n_simultaneous,
        n_invalid_prob=n_invalid,
    )

    if store_path:
        # Fill last step reservation/ask/bid (at T, tau=0)
        res_arr[n_steps] = S  # r_T = S_T when tau=0
        ask_arr[n_steps] = S
        bid_arr[n_steps] = S
        result.price_path = price_arr
        result.inventory_path = inv_arr
        result.reservation_path = res_arr
        result.ask_path = ask_arr
        result.bid_path = bid_arr

    return result


def run_monte_carlo(
    gamma: float,
    spread_type: str,
    strategy_type: str,
    params: SimParams,
    rng: np.random.Generator,
    store_first_path: bool = True,
) -> Tuple[List[PathResult], np.ndarray, np.ndarray, np.ndarray]:
    """
    Run Monte Carlo simulation for a given gamma, spread type, and strategy.

    Returns results along with the random arrays used, so they can be reused
    for the comparison strategy (common random numbers protocol).

    Parameters
    ----------
    gamma : float
        Risk aversion coefficient.
    spread_type : str
        'formula' or 'table'.
    strategy_type : str
        'inventory' or 'symmetric'.
    params : SimParams
        Simulation parameters.
    rng : np.random.Generator
        Random number generator (pre-seeded for reproducibility).
    store_first_path : bool
        If True, store full path data for the first path (for plotting).

    Returns
    -------
    Tuple[List[PathResult], np.ndarray, np.ndarray, np.ndarray]
        (results, price_innovations, uniform_ask, uniform_bid)
        The random arrays have shape (n_paths, n_steps).
    """
    n_paths = params.n_paths
    n_steps = params.n_steps

    # Generate all random numbers upfront for reproducibility and CRN
    price_innovations = rng.choice(
        np.array([-1.0, 1.0]), size=(n_paths, n_steps)
    )
    uniform_ask = rng.uniform(0.0, 1.0, size=(n_paths, n_steps))
    uniform_bid = rng.uniform(0.0, 1.0, size=(n_paths, n_steps))

    results = []
    for i in range(n_paths):
        store = store_first_path and (i == 0)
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
        results.append(result)

    return results, price_innovations, uniform_ask, uniform_bid


def run_monte_carlo_with_crn(
    gamma: float,
    spread_type: str,
    params: SimParams,
    rng: np.random.Generator,
    store_first_path: bool = True,
) -> Tuple[List[PathResult], List[PathResult]]:
    """
    Run Monte Carlo for both inventory-aware and symmetric strategies using
    Common Random Numbers (CRN) to reduce comparison noise.

    The same price innovations and uniform draws are used for both strategies.
    Strategy-specific fill outcomes arise because execution probabilities differ.

    Parameters
    ----------
    gamma : float
        Risk aversion coefficient.
    spread_type : str
        'formula' or 'table'.
    params : SimParams
        Simulation parameters.
    rng : np.random.Generator
        Random number generator (pre-seeded).
    store_first_path : bool
        If True, store full path data for the first path.

    Returns
    -------
    Tuple[List[PathResult], List[PathResult]]
        (inventory_results, symmetric_results)
    """
    n_paths = params.n_paths
    n_steps = params.n_steps

    # Generate shared random numbers for CRN
    price_innovations = rng.choice(
        np.array([-1.0, 1.0]), size=(n_paths, n_steps)
    )
    uniform_ask = rng.uniform(0.0, 1.0, size=(n_paths, n_steps))
    uniform_bid = rng.uniform(0.0, 1.0, size=(n_paths, n_steps))

    inventory_results = []
    symmetric_results = []

    for i in range(n_paths):
        store = store_first_path and (i == 0)

        inv_result = _simulate_single_path(
            gamma=gamma,
            spread_type=spread_type,
            strategy_type="inventory",
            price_innovations=price_innovations[i],
            uniform_ask=uniform_ask[i],
            uniform_bid=uniform_bid[i],
            params=params,
            store_path=store,
        )

        sym_result = _simulate_single_path(
            gamma=gamma,
            spread_type=spread_type,
            strategy_type="symmetric",
            price_innovations=price_innovations[i],
            uniform_ask=uniform_ask[i],
            uniform_bid=uniform_bid[i],
            params=params,
            store_path=store,
        )

        inventory_results.append(inv_result)
        symmetric_results.append(sym_result)

    return inventory_results, symmetric_results


def extract_terminal_stats(results: List[PathResult]) -> Dict[str, float]:
    """
    Compute summary statistics from a list of path results.

    Parameters
    ----------
    results : List[PathResult]
        List of path simulation results.

    Returns
    -------
    Dict[str, float]
        Dictionary with keys: mean_profit, std_profit, mean_inventory,
        std_inventory, mean_ask_fills, mean_bid_fills, mean_simultaneous,
        fraction_invalid.
    """
    profits = np.array([r.terminal_profit for r in results])
    inventories = np.array([r.terminal_inventory for r in results])
    ask_fills = np.array([r.n_ask_fills for r in results])
    bid_fills = np.array([r.n_bid_fills for r in results])
    simultaneous = np.array([r.n_simultaneous_fills for r in results])
    invalid = np.array([r.n_invalid_prob for r in results])

    n_paths = len(results)
    n_steps = results[0].n_ask_fills + results[0].n_bid_fills  # approximate

    return {
        "mean_profit": float(np.mean(profits)),
        "std_profit": float(np.std(profits, ddof=1)),
        "mean_inventory": float(np.mean(inventories)),
        "std_inventory": float(np.std(inventories, ddof=1)),
        "mean_ask_fills": float(np.mean(ask_fills)),
        "mean_bid_fills": float(np.mean(bid_fills)),
        "mean_simultaneous": float(np.mean(simultaneous)),
        "fraction_invalid": float(np.sum(invalid)) / (n_paths * 200),
    }
