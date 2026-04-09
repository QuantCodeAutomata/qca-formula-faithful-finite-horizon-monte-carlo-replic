"""
Tests for SimParams parameter container.

Validates parameter initialization, derived properties, and input validation.
"""

import math
import pytest

from src.params import SimParams


def test_default_params_valid() -> None:
    """Test that default parameters are valid and consistent."""
    params = SimParams()
    assert params.S0 == 100.0
    assert params.T == 1.0
    assert params.dt == 0.005
    assert params.sigma == 2.0
    assert params.A == 140.0
    assert params.k == 1.5
    assert params.X0 == 0.0
    assert params.q0 == 0
    assert params.n_paths == 1000
    assert params.gammas == [0.01, 0.1, 0.5]
    assert params.seed == 42


def test_n_steps_property() -> None:
    """Test that n_steps = T/dt = 200 for default parameters."""
    params = SimParams()
    assert params.n_steps == 200


def test_price_increment_property() -> None:
    """Test that price_increment = sigma * sqrt(dt)."""
    params = SimParams()
    expected = params.sigma * math.sqrt(params.dt)
    assert abs(params.price_increment - expected) < 1e-12


def test_price_increment_value() -> None:
    """Test price increment numerical value for default params."""
    params = SimParams()
    # sigma=2, dt=0.005 => increment = 2 * sqrt(0.005) ≈ 0.14142
    expected = 2.0 * math.sqrt(0.005)
    assert abs(params.price_increment - expected) < 1e-10


def test_invalid_T_dt_ratio() -> None:
    """Test that non-integer T/dt raises AssertionError."""
    with pytest.raises(AssertionError):
        SimParams(T=1.0, dt=0.003)  # 1/0.003 is not integer


def test_invalid_negative_S0() -> None:
    """Test that negative initial price raises AssertionError."""
    with pytest.raises(AssertionError):
        SimParams(S0=-100.0)


def test_invalid_zero_sigma() -> None:
    """Test that zero volatility raises AssertionError."""
    with pytest.raises(AssertionError):
        SimParams(sigma=0.0)


def test_invalid_negative_A() -> None:
    """Test that negative arrival intensity scale raises AssertionError."""
    with pytest.raises(AssertionError):
        SimParams(A=-1.0)


def test_invalid_zero_k() -> None:
    """Test that zero decay parameter raises AssertionError."""
    with pytest.raises(AssertionError):
        SimParams(k=0.0)


def test_invalid_zero_n_paths() -> None:
    """Test that zero paths raises AssertionError."""
    with pytest.raises(AssertionError):
        SimParams(n_paths=0)


def test_invalid_negative_gamma() -> None:
    """Test that negative gamma raises AssertionError."""
    with pytest.raises(AssertionError):
        SimParams(gammas=[-0.1, 0.5])


def test_custom_params() -> None:
    """Test custom parameter initialization."""
    params = SimParams(
        S0=50.0, T=2.0, dt=0.01, sigma=1.0, A=100.0, k=2.0,
        X0=10.0, q0=5, n_paths=500, gammas=[0.05, 0.2], seed=123
    )
    assert params.n_steps == 200
    assert params.S0 == 50.0
    assert params.gammas == [0.05, 0.2]
