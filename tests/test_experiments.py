"""
Tests for experiment methodology adherence.

Validates that the experiments implement the paper's methodology correctly:
  - Exp1: Formula-faithful spread convention
  - Exp2: Table-faithful spread convention
  - Exp3: Four-arm comparison with CRN alignment
  - Cross-experiment: qualitative claims hold
"""

import math
import warnings
from typing import Dict, List

import numpy as np
import pytest

from src.params import SimParams
from src.simulation import (
    PathResult,
    _simulate_single_path,
    extract_terminal_stats,
    run_monte_carlo_with_crn,
)
from src.strategies import (
    formula_faithful_spread,
    reservation_price,
    table_faithful_spread,
)


@pytest.fixture
def fast_params() -> SimParams:
    """Fast simulation parameters for methodology tests."""
    return SimParams(n_paths=200, seed=42)


def _make_rng(seed: int = 42) -> np.random.Generator:
    return np.random.default_rng(seed)


# --- Exp1 Methodology Tests ---

class TestExp1Methodology:
    """Tests verifying Exp1 formula-faithful methodology."""

    def test_formula_spread_includes_time_dependent_term(self) -> None:
        """Formula-faithful spread must include gamma*sigma^2*(T-t) term."""
        params = SimParams()
        gamma = 0.1
        t = 0.0
        spread_formula = formula_faithful_spread(t, gamma, params)
        spread_table = table_faithful_spread(gamma, params)
        time_term = gamma * params.sigma**2 * (params.T - t)
        assert abs(spread_formula - spread_table - time_term) < 1e-12, (
            f"Formula spread should equal table spread + time term: "
            f"formula={spread_formula:.4f}, table={spread_table:.4f}, "
            f"time_term={time_term:.4f}"
        )

    def test_inventory_aware_quote_center_is_reservation_price(self) -> None:
        """Inventory-aware quote midpoint equals reservation price."""
        params = SimParams()
        gamma = 0.1
        S = 100.0
        q = 3
        t = 0.5
        spread = formula_faithful_spread(t, gamma, params)
        from src.strategies import compute_quotes_inventory_aware
        ask, bid, _, _ = compute_quotes_inventory_aware(S, q, t, gamma, spread, params)
        r = reservation_price(S, q, t, gamma, params)
        assert abs((ask + bid) / 2 - r) < 1e-12

    def test_symmetric_quote_center_is_mid_price(self) -> None:
        """Symmetric quote midpoint equals mid-price."""
        params = SimParams()
        gamma = 0.1
        S = 100.0
        q = 3
        t = 0.5
        spread = formula_faithful_spread(t, gamma, params)
        from src.strategies import compute_quotes_symmetric
        ask, bid, _, _ = compute_quotes_symmetric(S, q, t, gamma, spread, params)
        assert abs((ask + bid) / 2 - S) < 1e-12

    def test_inventory_aware_reduces_std_profit_gamma_01(
        self, fast_params: SimParams
    ) -> None:
        """Inventory-aware strategy should reduce std profit vs symmetric (gamma=0.1)."""
        rng = _make_rng(42)
        inv_results, sym_results = run_monte_carlo_with_crn(
            gamma=0.1, spread_type="formula", params=fast_params, rng=rng
        )
        inv_stats = extract_terminal_stats(inv_results)
        sym_stats = extract_terminal_stats(sym_results)
        assert inv_stats["std_profit"] <= sym_stats["std_profit"] * 1.05, (
            f"Inventory strategy should have lower or similar std profit: "
            f"inv={inv_stats['std_profit']:.4f}, sym={sym_stats['std_profit']:.4f}"
        )

    def test_inventory_aware_reduces_std_inventory_gamma_05(
        self, fast_params: SimParams
    ) -> None:
        """Inventory-aware strategy should reduce std inventory vs symmetric (gamma=0.5)."""
        rng = _make_rng(42)
        inv_results, sym_results = run_monte_carlo_with_crn(
            gamma=0.5, spread_type="formula", params=fast_params, rng=rng
        )
        inv_stats = extract_terminal_stats(inv_results)
        sym_stats = extract_terminal_stats(sym_results)
        assert inv_stats["std_inventory"] <= sym_stats["std_inventory"] * 1.05, (
            f"Inventory strategy should have lower or similar std inventory: "
            f"inv={inv_stats['std_inventory']:.4f}, sym={sym_stats['std_inventory']:.4f}"
        )


# --- Exp2 Methodology Tests ---

class TestExp2Methodology:
    """Tests verifying Exp2 table-faithful methodology."""

    def test_table_spread_matches_paper_gamma_001(self) -> None:
        """Table spread for gamma=0.01 should be close to paper's ~1.33."""
        params = SimParams()
        spread = table_faithful_spread(0.01, params)
        assert abs(spread - 1.33) < 0.05, (
            f"Table spread for gamma=0.01 should be ~1.33, got {spread:.4f}"
        )

    def test_table_spread_matches_paper_gamma_01(self) -> None:
        """Table spread for gamma=0.1 should be close to paper's ~1.29."""
        params = SimParams()
        spread = table_faithful_spread(0.1, params)
        assert abs(spread - 1.29) < 0.05, (
            f"Table spread for gamma=0.1 should be ~1.29, got {spread:.4f}"
        )

    def test_table_spread_matches_paper_gamma_05(self) -> None:
        """Table spread for gamma=0.5 should be close to paper's ~1.15."""
        params = SimParams()
        spread = table_faithful_spread(0.5, params)
        assert abs(spread - 1.15) < 0.05, (
            f"Table spread for gamma=0.5 should be ~1.15, got {spread:.4f}"
        )

    def test_table_spread_constant_over_time(self) -> None:
        """Table-faithful spread should be constant over time."""
        params = SimParams()
        gamma = 0.1
        spreads = [table_faithful_spread(gamma, params) for _ in range(10)]
        assert all(abs(s - spreads[0]) < 1e-12 for s in spreads)

    def test_inventory_aware_reduces_std_profit_all_gammas(
        self, fast_params: SimParams
    ) -> None:
        """Inventory-aware strategy should reduce std profit for all gamma values."""
        for gamma in [0.01, 0.1, 0.5]:
            rng = _make_rng(42)
            inv_results, sym_results = run_monte_carlo_with_crn(
                gamma=gamma, spread_type="table", params=fast_params, rng=rng
            )
            inv_stats = extract_terminal_stats(inv_results)
            sym_stats = extract_terminal_stats(sym_results)
            # Allow 5% tolerance for Monte Carlo noise
            assert inv_stats["std_profit"] <= sym_stats["std_profit"] * 1.05, (
                f"gamma={gamma}: Inventory std profit {inv_stats['std_profit']:.4f} "
                f"should be <= symmetric {sym_stats['std_profit']:.4f}"
            )


# --- Exp3 Methodology Tests ---

class TestExp3Methodology:
    """Tests verifying Exp3 four-arm comparison methodology."""

    def test_four_arm_crn_identical_prices(self, fast_params: SimParams) -> None:
        """All four arms should have identical terminal prices (CRN)."""
        gamma = 0.1
        rng = _make_rng(42)
        n_paths = fast_params.n_paths
        n_steps = fast_params.n_steps

        price_innovations = rng.choice(
            np.array([-1.0, 1.0]), size=(n_paths, n_steps)
        )
        uniform_ask = rng.uniform(0.0, 1.0, size=(n_paths, n_steps))
        uniform_bid = rng.uniform(0.0, 1.0, size=(n_paths, n_steps))

        configs = [
            ("formula", "inventory"),
            ("formula", "symmetric"),
            ("table", "inventory"),
            ("table", "symmetric"),
        ]

        all_terminal_prices = []
        for spread_type, strategy_type in configs:
            prices = []
            for i in range(n_paths):
                result = _simulate_single_path(
                    gamma=gamma,
                    spread_type=spread_type,
                    strategy_type=strategy_type,
                    price_innovations=price_innovations[i],
                    uniform_ask=uniform_ask[i],
                    uniform_bid=uniform_bid[i],
                    params=fast_params,
                    store_path=False,
                )
                prices.append(result.terminal_price)
            all_terminal_prices.append(np.array(prices))

        # All four arms should have identical terminal prices
        for i in range(1, len(all_terminal_prices)):
            np.testing.assert_array_almost_equal(
                all_terminal_prices[0],
                all_terminal_prices[i],
                decimal=10,
                err_msg=f"CRN: terminal prices differ between arm 0 and arm {i}",
            )

    def test_formula_spread_wider_than_table_at_t0(self) -> None:
        """Formula spread at t=0 should be wider than table spread."""
        params = SimParams()
        for gamma in [0.01, 0.1, 0.5]:
            formula_s = formula_faithful_spread(0.0, gamma, params)
            table_s = table_faithful_spread(gamma, params)
            assert formula_s > table_s, (
                f"gamma={gamma}: formula spread {formula_s:.4f} should be > "
                f"table spread {table_s:.4f}"
            )

    def test_table_spread_closer_to_paper_than_formula(self) -> None:
        """Table spread should be closer to paper-reported values than formula spread."""
        params = SimParams()
        paper_values = {0.01: 1.33, 0.1: 1.29, 0.5: 1.15}
        for gamma, paper_val in paper_values.items():
            formula_s = formula_faithful_spread(0.0, gamma, params)
            table_s = table_faithful_spread(gamma, params)
            assert abs(table_s - paper_val) < abs(formula_s - paper_val), (
                f"gamma={gamma}: table spread {table_s:.4f} should be closer to "
                f"paper {paper_val} than formula spread {formula_s:.4f}"
            )

    def test_qualitative_claims_robust_to_spread_convention(
        self, fast_params: SimParams
    ) -> None:
        """Main qualitative claim (inventory reduces risk) should hold under both conventions."""
        gamma = 0.5  # Use largest gamma for clearest effect
        for spread_type in ["formula", "table"]:
            rng = _make_rng(42)
            inv_results, sym_results = run_monte_carlo_with_crn(
                gamma=gamma, spread_type=spread_type, params=fast_params, rng=rng
            )
            inv_stats = extract_terminal_stats(inv_results)
            sym_stats = extract_terminal_stats(sym_results)
            # Allow 10% tolerance for Monte Carlo noise with small n_paths
            assert inv_stats["std_inventory"] <= sym_stats["std_inventory"] * 1.10, (
                f"spread={spread_type}, gamma={gamma}: "
                f"Inventory std_inventory {inv_stats['std_inventory']:.4f} "
                f"should be <= symmetric {sym_stats['std_inventory']:.4f}"
            )


# --- Cross-Experiment Regression Tests ---

class TestRegressionKnownValues:
    """Regression tests with known expected outcomes."""

    def test_table_spread_exact_values(self) -> None:
        """Verify exact table spread values for paper parameters."""
        params = SimParams()
        # (2/gamma) * ln(1 + gamma/k) with k=1.5
        expected = {
            0.01: (2.0 / 0.01) * math.log(1.0 + 0.01 / 1.5),
            0.1: (2.0 / 0.1) * math.log(1.0 + 0.1 / 1.5),
            0.5: (2.0 / 0.5) * math.log(1.0 + 0.5 / 1.5),
        }
        for gamma, exp_val in expected.items():
            computed = table_faithful_spread(gamma, params)
            assert abs(computed - exp_val) < 1e-12, (
                f"gamma={gamma}: expected {exp_val:.6f}, got {computed:.6f}"
            )

    def test_formula_spread_exact_at_t0(self) -> None:
        """Verify exact formula spread at t=0 for paper parameters."""
        params = SimParams()
        gamma = 0.1
        # gamma*sigma^2*T + (2/gamma)*ln(1+gamma/k)
        expected = (
            gamma * params.sigma**2 * params.T
            + (2.0 / gamma) * math.log(1.0 + gamma / params.k)
        )
        computed = formula_faithful_spread(0.0, gamma, params)
        assert abs(computed - expected) < 1e-12

    def test_reservation_price_exact(self) -> None:
        """Verify exact reservation price calculation."""
        params = SimParams()
        S = 100.0
        q = 5
        t = 0.5
        gamma = 0.1
        tau = params.T - t
        expected = S - q * gamma * params.sigma**2 * tau
        computed = reservation_price(S, q, t, gamma, params)
        assert abs(computed - expected) < 1e-12

    def test_price_path_uses_binomial_increments(self) -> None:
        """Price path should use binomial +/- sigma*sqrt(dt) increments."""
        params = SimParams(n_paths=1, seed=42)
        rng = _make_rng(42)
        inv_results, _ = run_monte_carlo_with_crn(
            gamma=0.1, spread_type="table", params=params, rng=rng,
            store_first_path=True
        )
        price_path = inv_results[0].price_path
        increments = np.diff(price_path)
        expected_inc = params.price_increment
        # Each increment should be +/- sigma*sqrt(dt)
        for inc in increments:
            assert abs(abs(inc) - expected_inc) < 1e-10, (
                f"Price increment {inc:.6f} should be +/- {expected_inc:.6f}"
            )
