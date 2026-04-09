"""
Quoting strategies for the Avellaneda-Stoikov finite-horizon market-making model.

Two spread conventions are implemented:
  - Formula-faithful (Exp 1): spread = gamma*sigma^2*(T-t) + (2/gamma)*ln(1 + gamma/k)
  - Table-faithful (Exp 2):   spread = (2/gamma)*ln(1 + gamma/k)

Two centering strategies are implemented for each spread convention:
  - Inventory-aware: centered at reservation price r_t = S_t - q_t*gamma*sigma^2*(T-t)
  - Symmetric benchmark: centered at current mid-price S_t

Custom implementation — Context7 found no library equivalent for Avellaneda-Stoikov
finite-horizon quoting formulas (paper Eq. 3.18).
"""

import math
import numpy as np
from typing import Tuple

from src.params import SimParams


def reservation_price(S: float, q: int, t: float, gamma: float, params: SimParams) -> float:
    """
    Compute the reservation price (indifference price) at time t.

    r_t = S_t - q_t * gamma * sigma^2 * (T - t)

    Parameters
    ----------
    S : float
        Current mid-price.
    q : int
        Current inventory.
    t : float
        Current time.
    gamma : float
        Risk aversion coefficient.
    params : SimParams
        Simulation parameters.

    Returns
    -------
    float
        Reservation price r_t.
    """
    tau = params.T - t
    return S - q * gamma * params.sigma**2 * tau


def formula_faithful_spread(t: float, gamma: float, params: SimParams) -> float:
    """
    Compute the formula-faithful total spread from the finite-horizon formula (Eq. 3.18).

    spread_A(t, gamma) = gamma * sigma^2 * (T - t) + (2/gamma) * ln(1 + gamma/k)

    This includes the time-dependent term gamma*sigma^2*(T-t) as well as the
    logarithmic term. The spread widens earlier in the horizon.

    Parameters
    ----------
    t : float
        Current time.
    gamma : float
        Risk aversion coefficient.
    params : SimParams
        Simulation parameters.

    Returns
    -------
    float
        Total spread at time t.
    """
    tau = params.T - t
    log_term = (2.0 / gamma) * math.log(1.0 + gamma / params.k)
    time_term = gamma * params.sigma**2 * tau
    return time_term + log_term


def table_faithful_spread(gamma: float, params: SimParams) -> float:
    """
    Compute the table-faithful total spread (constant over time).

    spread_B(gamma) = (2/gamma) * ln(1 + gamma/k)

    This omits the time-dependent gamma*sigma^2*(T-t) term. It matches the
    approximate spread values reported in the paper's numerical tables:
    ~1.33 for gamma=0.01, ~1.29 for gamma=0.1, ~1.15 for gamma=0.5.

    Parameters
    ----------
    gamma : float
        Risk aversion coefficient.
    params : SimParams
        Simulation parameters.

    Returns
    -------
    float
        Total spread (constant in time).
    """
    return (2.0 / gamma) * math.log(1.0 + gamma / params.k)


def compute_quotes_inventory_aware(
    S: float,
    q: int,
    t: float,
    gamma: float,
    spread: float,
    params: SimParams,
) -> Tuple[float, float, float, float]:
    """
    Compute bid/ask quotes for the inventory-aware strategy.

    Quotes are centered at the reservation price r_t:
        p^a_t = r_t + 0.5 * spread
        p^b_t = r_t - 0.5 * spread

    Quote distances from mid-price:
        delta^a_t = p^a_t - S_t
        delta^b_t = S_t - p^b_t

    Parameters
    ----------
    S : float
        Current mid-price.
    q : int
        Current inventory.
    t : float
        Current time.
    gamma : float
        Risk aversion coefficient.
    spread : float
        Total spread (pre-computed by caller).
    params : SimParams
        Simulation parameters.

    Returns
    -------
    Tuple[float, float, float, float]
        (ask_price, bid_price, delta_ask, delta_bid)
    """
    r = reservation_price(S, q, t, gamma, params)
    half_spread = 0.5 * spread
    ask_price = r + half_spread
    bid_price = r - half_spread
    delta_ask = ask_price - S   # distance of ask above mid
    delta_bid = S - bid_price   # distance of bid below mid
    return ask_price, bid_price, delta_ask, delta_bid


def compute_quotes_symmetric(
    S: float,
    q: int,
    t: float,
    gamma: float,
    spread: float,
    params: SimParams,
) -> Tuple[float, float, float, float]:
    """
    Compute bid/ask quotes for the symmetric benchmark strategy.

    Quotes are centered at the current mid-price S_t (not the reservation price):
        p^a_t = S_t + 0.5 * spread
        p^b_t = S_t - 0.5 * spread

    Both quote distances are equal: delta^a = delta^b = 0.5 * spread.

    Parameters
    ----------
    S : float
        Current mid-price.
    q : int
        Current inventory (unused for centering, kept for interface consistency).
    t : float
        Current time (unused for centering, kept for interface consistency).
    gamma : float
        Risk aversion coefficient (unused for centering, kept for interface consistency).
    spread : float
        Total spread (pre-computed by caller).
    params : SimParams
        Simulation parameters.

    Returns
    -------
    Tuple[float, float, float, float]
        (ask_price, bid_price, delta_ask, delta_bid)
    """
    half_spread = 0.5 * spread
    ask_price = S + half_spread
    bid_price = S - half_spread
    delta_ask = half_spread
    delta_bid = half_spread
    return ask_price, bid_price, delta_ask, delta_bid


def arrival_intensity(delta: float, params: SimParams) -> float:
    """
    Compute the arrival intensity for a quote at distance delta from mid-price.

    lambda(delta) = A * exp(-k * delta)

    Parameters
    ----------
    delta : float
        Quote distance from mid-price (positive = away from mid).
    params : SimParams
        Simulation parameters.

    Returns
    -------
    float
        Arrival intensity (events per unit time).
    """
    return params.A * math.exp(-params.k * delta)


def execution_probability(delta: float, params: SimParams) -> float:
    """
    Compute the Bernoulli execution probability for a quote at distance delta.

    p_exec = lambda(delta) * dt = A * exp(-k * delta) * dt

    This is the Poisson-to-Bernoulli approximation valid when lambda*dt << 1.

    Parameters
    ----------
    delta : float
        Quote distance from mid-price.
    params : SimParams
        Simulation parameters.

    Returns
    -------
    float
        Execution probability in [0, 1].
    """
    prob = arrival_intensity(delta, params) * params.dt
    if prob > 1.0:
        import warnings
        warnings.warn(
            f"Execution probability {prob:.4f} > 1 at delta={delta:.4f}. "
            "Bernoulli approximation is invalid. Clamping to 1.",
            RuntimeWarning,
            stacklevel=2,
        )
        prob = 1.0
    return prob
