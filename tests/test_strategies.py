"""
Tests for quoting strategy functions.

Validates:
  - Reservation price formula
  - Formula-faithful and table-faithful spread formulas
  - Quote construction for inventory-aware and symmetric strategies
  - Arrival intensity and execution probability functions
  - Mathematical properties (monotonicity, boundary conditions)
"""

import math
import warnings

import numpy as np
import pytest

from src.params import SimParams
from src.strategies import (
    arrival_intensity,
    compute_quotes_inventory_aware,
    compute_quotes_symmetric,
    execution_probability,
    formula_faithful_spread,
    reservation_price,
    table_faithful_spread,
)


@pytest.fixture
def params() -> SimParams:
    """Default simulation parameters."""
    return SimParams()


# --- Reservation Price Tests ---

def test_reservation_price_zero_inventory(params: SimParams) -> None:
    """At q=0, reservation price equals mid-price (paper property)."""
    S = 100.0
    t = 0.5
    gamma = 0.1
    r = reservation_price(S, q=0, t=t, gamma=gamma, params=params)
    assert abs(r - S) < 1e-12, f"r_t should equal S_t when q=0, got r={r}, S={S}"


def test_reservation_price_positive_inventory(params: SimParams) -> None:
    """Positive inventory shifts reservation price below mid-price."""
    S = 100.0
    t = 0.5
    gamma = 0.1
    r = reservation_price(S, q=5, t=t, gamma=gamma, params=params)
    assert r < S, f"Positive inventory should lower reservation price: r={r}, S={S}"


def test_reservation_price_negative_inventory(params: SimParams) -> None:
    """Negative inventory shifts reservation price above mid-price."""
    S = 100.0
    t = 0.5
    gamma = 0.1
    r = reservation_price(S, q=-5, t=t, gamma=gamma, params=params)
    assert r > S, f"Negative inventory should raise reservation price: r={r}, S={S}"


def test_reservation_price_at_terminal_time(params: SimParams) -> None:
    """At t=T, reservation price equals mid-price regardless of inventory."""
    S = 100.0
    gamma = 0.1
    for q in [-10, -1, 0, 1, 10]:
        r = reservation_price(S, q=q, t=params.T, gamma=gamma, params=params)
        assert abs(r - S) < 1e-12, (
            f"At t=T, r_t should equal S_t for any q, got r={r}, S={S}, q={q}"
        )


def test_reservation_price_formula(params: SimParams) -> None:
    """Verify reservation price formula: r = S - q*gamma*sigma^2*(T-t)."""
    S = 105.0
    q = 3
    t = 0.3
    gamma = 0.2
    tau = params.T - t
    expected = S - q * gamma * params.sigma**2 * tau
    r = reservation_price(S, q=q, t=t, gamma=gamma, params=params)
    assert abs(r - expected) < 1e-12


# --- Spread Formula Tests ---

def test_formula_faithful_spread_positive(params: SimParams) -> None:
    """Formula-faithful spread must be positive for all t in [0, T)."""
    for gamma in [0.01, 0.1, 0.5]:
        for t in [0.0, 0.25, 0.5, 0.75, 0.99]:
            spread = formula_faithful_spread(t, gamma, params)
            assert spread > 0, f"Spread must be positive: gamma={gamma}, t={t}, spread={spread}"


def test_formula_faithful_spread_decreasing_in_time(params: SimParams) -> None:
    """Formula-faithful spread decreases over time (time-dependent term shrinks)."""
    gamma = 0.1
    spread_t0 = formula_faithful_spread(0.0, gamma, params)
    spread_t1 = formula_faithful_spread(0.5, gamma, params)
    spread_tT = formula_faithful_spread(params.T - params.dt, gamma, params)
    assert spread_t0 > spread_t1 > spread_tT, (
        f"Spread should decrease: t=0: {spread_t0:.4f}, t=0.5: {spread_t1:.4f}, "
        f"t=T-dt: {spread_tT:.4f}"
    )


def test_formula_faithful_spread_at_terminal(params: SimParams) -> None:
    """At t=T, formula-faithful spread equals the log term only."""
    gamma = 0.1
    spread_tT = formula_faithful_spread(params.T, gamma, params)
    log_term = (2.0 / gamma) * math.log(1.0 + gamma / params.k)
    assert abs(spread_tT - log_term) < 1e-12


def test_table_faithful_spread_constant(params: SimParams) -> None:
    """Table-faithful spread is constant (independent of time)."""
    gamma = 0.1
    spread_t0 = table_faithful_spread(gamma, params)
    spread_t1 = table_faithful_spread(gamma, params)
    assert abs(spread_t0 - spread_t1) < 1e-12


def test_table_faithful_spread_matches_paper_values(params: SimParams) -> None:
    """Table-faithful spread should match approximate paper-reported values."""
    paper_values = {0.01: 1.33, 0.1: 1.29, 0.5: 1.15}
    for gamma, expected in paper_values.items():
        spread = table_faithful_spread(gamma, params)
        assert abs(spread - expected) < 0.05, (
            f"Table spread for gamma={gamma}: {spread:.4f}, paper~{expected}"
        )


def test_spread_relationship(params: SimParams) -> None:
    """Formula spread at t=0 equals table spread plus gamma*sigma^2*T."""
    gamma = 0.1
    formula_s = formula_faithful_spread(0.0, gamma, params)
    table_s = table_faithful_spread(gamma, params)
    time_term = gamma * params.sigma**2 * params.T
    assert abs(formula_s - (table_s + time_term)) < 1e-12


def test_spread_decreasing_in_gamma(params: SimParams) -> None:
    """Table-faithful spread decreases as gamma increases (for k=1.5)."""
    spreads = [table_faithful_spread(g, params) for g in [0.01, 0.1, 0.5]]
    assert spreads[0] > spreads[1] > spreads[2], (
        f"Spread should decrease with gamma: {spreads}"
    )


# --- Quote Construction Tests ---

def test_inventory_aware_quotes_centered_at_reservation(params: SimParams) -> None:
    """Inventory-aware quotes are centered at reservation price."""
    S = 100.0
    q = 3
    t = 0.5
    gamma = 0.1
    spread = table_faithful_spread(gamma, params)
    ask, bid, delta_ask, delta_bid = compute_quotes_inventory_aware(
        S, q, t, gamma, spread, params
    )
    r = reservation_price(S, q, t, gamma, params)
    assert abs((ask + bid) / 2 - r) < 1e-12, (
        f"Midpoint of quotes should equal reservation price: "
        f"midpoint={(ask+bid)/2:.4f}, r={r:.4f}"
    )


def test_symmetric_quotes_centered_at_mid(params: SimParams) -> None:
    """Symmetric quotes are centered at mid-price."""
    S = 100.0
    q = 3
    t = 0.5
    gamma = 0.1
    spread = table_faithful_spread(gamma, params)
    ask, bid, delta_ask, delta_bid = compute_quotes_symmetric(
        S, q, t, gamma, spread, params
    )
    assert abs((ask + bid) / 2 - S) < 1e-12, (
        f"Midpoint of symmetric quotes should equal S: "
        f"midpoint={(ask+bid)/2:.4f}, S={S:.4f}"
    )


def test_symmetric_equal_distances(params: SimParams) -> None:
    """Symmetric strategy has equal bid and ask distances from mid."""
    S = 100.0
    q = 5
    t = 0.3
    gamma = 0.1
    spread = table_faithful_spread(gamma, params)
    ask, bid, delta_ask, delta_bid = compute_quotes_symmetric(
        S, q, t, gamma, spread, params
    )
    assert abs(delta_ask - delta_bid) < 1e-12, (
        f"Symmetric strategy should have equal distances: "
        f"delta_ask={delta_ask:.4f}, delta_bid={delta_bid:.4f}"
    )


def test_inventory_aware_zero_inventory_equals_symmetric(params: SimParams) -> None:
    """At q=0, inventory-aware quotes equal symmetric quotes."""
    S = 100.0
    q = 0
    t = 0.5
    gamma = 0.1
    spread = table_faithful_spread(gamma, params)
    inv_ask, inv_bid, inv_da, inv_db = compute_quotes_inventory_aware(
        S, q, t, gamma, spread, params
    )
    sym_ask, sym_bid, sym_da, sym_db = compute_quotes_symmetric(
        S, q, t, gamma, spread, params
    )
    assert abs(inv_ask - sym_ask) < 1e-12
    assert abs(inv_bid - sym_bid) < 1e-12


def test_quote_spread_equals_input_spread(params: SimParams) -> None:
    """Ask minus bid should equal the input spread for both strategies."""
    S = 100.0
    q = 2
    t = 0.4
    gamma = 0.1
    spread = table_faithful_spread(gamma, params)

    inv_ask, inv_bid, _, _ = compute_quotes_inventory_aware(S, q, t, gamma, spread, params)
    sym_ask, sym_bid, _, _ = compute_quotes_symmetric(S, q, t, gamma, spread, params)

    assert abs((inv_ask - inv_bid) - spread) < 1e-12
    assert abs((sym_ask - sym_bid) - spread) < 1e-12


# --- Arrival Intensity Tests ---

def test_arrival_intensity_positive(params: SimParams) -> None:
    """Arrival intensity must be positive for any delta."""
    for delta in [0.0, 0.5, 1.0, 2.0, 5.0]:
        lam = arrival_intensity(delta, params)
        assert lam > 0, f"Intensity must be positive: delta={delta}, lam={lam}"


def test_arrival_intensity_decreasing(params: SimParams) -> None:
    """Arrival intensity decreases with quote distance (lambda'(delta) < 0)."""
    deltas = [0.0, 0.5, 1.0, 2.0]
    intensities = [arrival_intensity(d, params) for d in deltas]
    for i in range(len(intensities) - 1):
        assert intensities[i] > intensities[i + 1], (
            f"Intensity should decrease: delta={deltas[i]}: {intensities[i]:.4f}, "
            f"delta={deltas[i+1]}: {intensities[i+1]:.4f}"
        )


def test_arrival_intensity_at_zero(params: SimParams) -> None:
    """At delta=0, intensity equals A."""
    lam = arrival_intensity(0.0, params)
    assert abs(lam - params.A) < 1e-12, f"At delta=0, lambda should equal A={params.A}"


def test_arrival_intensity_formula(params: SimParams) -> None:
    """Verify intensity formula: lambda = A * exp(-k * delta)."""
    delta = 0.7
    expected = params.A * math.exp(-params.k * delta)
    lam = arrival_intensity(delta, params)
    assert abs(lam - expected) < 1e-12


def test_execution_probability_range(params: SimParams) -> None:
    """Execution probability must be in [0, 1]."""
    for delta in [0.0, 0.5, 1.0, 2.0, 5.0]:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            prob = execution_probability(delta, params)
        assert 0.0 <= prob <= 1.0, f"Probability out of range: delta={delta}, prob={prob}"


def test_execution_probability_decreasing(params: SimParams) -> None:
    """Execution probability decreases with quote distance."""
    deltas = [0.5, 1.0, 2.0, 5.0]
    probs = []
    for d in deltas:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            probs.append(execution_probability(d, params))
    for i in range(len(probs) - 1):
        assert probs[i] >= probs[i + 1], (
            f"Probability should decrease: delta={deltas[i]}: {probs[i]:.4f}, "
            f"delta={deltas[i+1]}: {probs[i+1]:.4f}"
        )


def test_execution_probability_warns_when_exceeds_one(params: SimParams) -> None:
    """Execution probability warns when lambda*dt > 1."""
    # At delta=0, lambda = A = 140, dt = 0.005, so p = 0.7 < 1 (no warning)
    # Create params with very high A to trigger warning
    high_A_params = SimParams(A=10000.0)
    with pytest.warns(RuntimeWarning):
        prob = execution_probability(0.0, high_A_params)
    assert prob == 1.0  # clamped to 1
