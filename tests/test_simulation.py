"""
Tests for the Monte Carlo simulation engine.

Validates:
  - Terminal profit calculation: X_T + q_T * S_T
  - CRN alignment: same price paths across strategies
  - Path data storage
  - Statistical properties of simulation outputs
  - Bernoulli validity monitoring
  - Edge cases (single path, extreme gamma)
"""

import math
import warnings

import numpy as np
import pytest

from src.params import SimParams
from src.simulation import (
    PathResult,
    _simulate_single_path,
    extract_terminal_stats,
    run_monte_carlo_with_crn,
)


@pytest.fixture
def small_params() -> SimParams:
    """Small simulation parameters for fast tests."""
    return SimParams(n_paths=50, seed=42)


@pytest.fixture
def tiny_params() -> SimParams:
    """Tiny simulation parameters for edge case tests."""
    return SimParams(n_paths=5, seed=99)


def _make_rng(seed: int = 42) -> np.random.Generator:
    """Create a seeded random number generator."""
    return np.random.default_rng(seed)


# --- Terminal Profit Tests ---

def test_terminal_profit_equals_cash_plus_inventory_times_price(
    small_params: SimParams,
) -> None:
    """Terminal profit must equal X_T + q_T * S_T for all paths."""
    rng = _make_rng(42)
    inv_results, sym_results = run_monte_carlo_with_crn(
        gamma=0.1,
        spread_type="table",
        params=small_params,
        rng=rng,
        store_first_path=False,
    )
    for r in inv_results + sym_results:
        expected = r.terminal_cash + r.terminal_inventory * r.terminal_price
        assert abs(r.terminal_profit - expected) < 1e-8, (
            f"Terminal profit mismatch: {r.terminal_profit:.6f} vs {expected:.6f}"
        )


def test_terminal_profit_formula_spread(small_params: SimParams) -> None:
    """Terminal profit = X_T + q_T * S_T for formula-faithful spread."""
    rng = _make_rng(42)
    inv_results, sym_results = run_monte_carlo_with_crn(
        gamma=0.1,
        spread_type="formula",
        params=small_params,
        rng=rng,
        store_first_path=False,
    )
    for r in inv_results[:10]:
        expected = r.terminal_cash + r.terminal_inventory * r.terminal_price
        assert abs(r.terminal_profit - expected) < 1e-8


# --- CRN Alignment Tests ---

def test_crn_same_terminal_prices(small_params: SimParams) -> None:
    """Both strategies should have identical terminal prices (same price innovations)."""
    rng = _make_rng(42)
    inv_results, sym_results = run_monte_carlo_with_crn(
        gamma=0.1,
        spread_type="table",
        params=small_params,
        rng=rng,
        store_first_path=True,
    )
    for inv_r, sym_r in zip(inv_results, sym_results):
        assert abs(inv_r.terminal_price - sym_r.terminal_price) < 1e-10, (
            f"Terminal prices differ: inv={inv_r.terminal_price:.4f}, "
            f"sym={sym_r.terminal_price:.4f}"
        )


def test_crn_same_price_paths(small_params: SimParams) -> None:
    """First path price arrays should be identical across strategies."""
    rng = _make_rng(42)
    inv_results, sym_results = run_monte_carlo_with_crn(
        gamma=0.1,
        spread_type="table",
        params=small_params,
        rng=rng,
        store_first_path=True,
    )
    assert inv_results[0].price_path is not None
    assert sym_results[0].price_path is not None
    np.testing.assert_array_almost_equal(
        inv_results[0].price_path,
        sym_results[0].price_path,
        decimal=10,
        err_msg="Price paths should be identical under CRN",
    )


# --- Path Data Storage Tests ---

def test_path_data_stored_for_first_path(small_params: SimParams) -> None:
    """Path data should be stored for the first path when requested."""
    rng = _make_rng(42)
    inv_results, _ = run_monte_carlo_with_crn(
        gamma=0.1,
        spread_type="table",
        params=small_params,
        rng=rng,
        store_first_path=True,
    )
    r = inv_results[0]
    assert r.price_path is not None
    assert r.inventory_path is not None
    assert r.reservation_path is not None
    assert r.ask_path is not None
    assert r.bid_path is not None
    assert len(r.price_path) == small_params.n_steps + 1
    assert len(r.inventory_path) == small_params.n_steps + 1


def test_path_data_not_stored_for_other_paths(small_params: SimParams) -> None:
    """Path data should NOT be stored for paths after the first."""
    rng = _make_rng(42)
    inv_results, _ = run_monte_carlo_with_crn(
        gamma=0.1,
        spread_type="table",
        params=small_params,
        rng=rng,
        store_first_path=True,
    )
    for r in inv_results[1:]:
        assert r.price_path is None
        assert r.inventory_path is None


def test_price_path_starts_at_S0(small_params: SimParams) -> None:
    """Price path should start at S0."""
    rng = _make_rng(42)
    inv_results, _ = run_monte_carlo_with_crn(
        gamma=0.1,
        spread_type="table",
        params=small_params,
        rng=rng,
        store_first_path=True,
    )
    assert abs(inv_results[0].price_path[0] - small_params.S0) < 1e-12


def test_inventory_path_starts_at_q0(small_params: SimParams) -> None:
    """Inventory path should start at q0."""
    rng = _make_rng(42)
    inv_results, _ = run_monte_carlo_with_crn(
        gamma=0.1,
        spread_type="table",
        params=small_params,
        rng=rng,
        store_first_path=True,
    )
    assert inv_results[0].inventory_path[0] == small_params.q0


# --- Statistical Properties Tests ---

def test_mean_profit_positive(small_params: SimParams) -> None:
    """Mean terminal profit should be positive (market maker earns spread)."""
    rng = _make_rng(42)
    inv_results, sym_results = run_monte_carlo_with_crn(
        gamma=0.1,
        spread_type="table",
        params=small_params,
        rng=rng,
        store_first_path=False,
    )
    inv_stats = extract_terminal_stats(inv_results)
    sym_stats = extract_terminal_stats(sym_results)
    # Mean profit should be positive (market maker earns spread)
    assert inv_stats["mean_profit"] > 0, (
        f"Inventory strategy mean profit should be positive: {inv_stats['mean_profit']:.4f}"
    )
    assert sym_stats["mean_profit"] > 0, (
        f"Symmetric strategy mean profit should be positive: {sym_stats['mean_profit']:.4f}"
    )


def test_std_profit_positive(small_params: SimParams) -> None:
    """Standard deviation of terminal profit should be positive."""
    rng = _make_rng(42)
    inv_results, sym_results = run_monte_carlo_with_crn(
        gamma=0.1,
        spread_type="table",
        params=small_params,
        rng=rng,
        store_first_path=False,
    )
    inv_stats = extract_terminal_stats(inv_results)
    sym_stats = extract_terminal_stats(sym_results)
    assert inv_stats["std_profit"] > 0
    assert sym_stats["std_profit"] > 0


def test_fill_counts_non_negative(small_params: SimParams) -> None:
    """Fill counts should be non-negative."""
    rng = _make_rng(42)
    inv_results, _ = run_monte_carlo_with_crn(
        gamma=0.1,
        spread_type="table",
        params=small_params,
        rng=rng,
        store_first_path=False,
    )
    for r in inv_results:
        assert r.n_ask_fills >= 0
        assert r.n_bid_fills >= 0
        assert r.n_simultaneous_fills >= 0


def test_simultaneous_fills_bounded(small_params: SimParams) -> None:
    """Simultaneous fills cannot exceed total steps."""
    rng = _make_rng(42)
    inv_results, _ = run_monte_carlo_with_crn(
        gamma=0.1,
        spread_type="table",
        params=small_params,
        rng=rng,
        store_first_path=False,
    )
    for r in inv_results:
        assert r.n_simultaneous_fills <= small_params.n_steps


# --- Extract Stats Tests ---

def test_extract_stats_keys(small_params: SimParams) -> None:
    """extract_terminal_stats should return all required keys."""
    rng = _make_rng(42)
    inv_results, _ = run_monte_carlo_with_crn(
        gamma=0.1,
        spread_type="table",
        params=small_params,
        rng=rng,
        store_first_path=False,
    )
    stats = extract_terminal_stats(inv_results)
    required_keys = [
        "mean_profit", "std_profit", "mean_inventory", "std_inventory",
        "mean_ask_fills", "mean_bid_fills", "mean_simultaneous", "fraction_invalid",
    ]
    for key in required_keys:
        assert key in stats, f"Missing key: {key}"


def test_extract_stats_fraction_invalid_range(small_params: SimParams) -> None:
    """Fraction of invalid steps should be in [0, 1]."""
    rng = _make_rng(42)
    inv_results, _ = run_monte_carlo_with_crn(
        gamma=0.1,
        spread_type="table",
        params=small_params,
        rng=rng,
        store_first_path=False,
    )
    stats = extract_terminal_stats(inv_results)
    assert 0.0 <= stats["fraction_invalid"] <= 1.0


# --- Reproducibility Tests ---

def test_reproducibility_same_seed(small_params: SimParams) -> None:
    """Same seed should produce identical results."""
    rng1 = _make_rng(42)
    rng2 = _make_rng(42)

    inv1, sym1 = run_monte_carlo_with_crn(
        gamma=0.1, spread_type="table", params=small_params, rng=rng1
    )
    inv2, sym2 = run_monte_carlo_with_crn(
        gamma=0.1, spread_type="table", params=small_params, rng=rng2
    )

    profits1 = [r.terminal_profit for r in inv1]
    profits2 = [r.terminal_profit for r in inv2]
    np.testing.assert_array_equal(profits1, profits2)


def test_different_seeds_different_results(small_params: SimParams) -> None:
    """Different seeds should produce different results."""
    rng1 = _make_rng(42)
    rng2 = _make_rng(999)

    inv1, _ = run_monte_carlo_with_crn(
        gamma=0.1, spread_type="table", params=small_params, rng=rng1
    )
    inv2, _ = run_monte_carlo_with_crn(
        gamma=0.1, spread_type="table", params=small_params, rng=rng2
    )

    profits1 = np.array([r.terminal_profit for r in inv1])
    profits2 = np.array([r.terminal_profit for r in inv2])
    assert not np.allclose(profits1, profits2), "Different seeds should give different results"


# --- Edge Case Tests ---

def test_single_path_simulation() -> None:
    """Single path simulation should work without errors."""
    params = SimParams(n_paths=1, seed=42)
    rng = _make_rng(42)
    inv_results, sym_results = run_monte_carlo_with_crn(
        gamma=0.1, spread_type="table", params=params, rng=rng
    )
    assert len(inv_results) == 1
    assert len(sym_results) == 1


def test_very_small_gamma() -> None:
    """Very small gamma should not cause numerical errors."""
    params = SimParams(n_paths=10, gammas=[0.001], seed=42)
    rng = _make_rng(42)
    inv_results, sym_results = run_monte_carlo_with_crn(
        gamma=0.001, spread_type="table", params=params, rng=rng
    )
    for r in inv_results + sym_results:
        assert math.isfinite(r.terminal_profit)


def test_large_gamma() -> None:
    """Large gamma should not cause numerical errors."""
    params = SimParams(n_paths=10, gammas=[1.0], seed=42)
    rng = _make_rng(42)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        inv_results, sym_results = run_monte_carlo_with_crn(
            gamma=1.0, spread_type="table", params=params, rng=rng
        )
    for r in inv_results + sym_results:
        assert math.isfinite(r.terminal_profit)
