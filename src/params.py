"""
Parameter container for the Avellaneda-Stoikov finite-horizon market-making simulation.

Model reference:
    Avellaneda, M., & Stoikov, S. (2008). High-frequency trading in a limit order book.
    Quantitative Finance, 8(3), 217-224.
"""

from dataclasses import dataclass, field
from typing import List


@dataclass
class SimParams:
    """
    Holds all simulation parameters for the finite-horizon market-making model.

    Attributes
    ----------
    S0 : float
        Initial mid-price.
    T : float
        Horizon (normalized to 1).
    dt : float
        Time step size. Must satisfy T/dt being an integer.
    sigma : float
        Volatility of the mid-price process.
    A : float
        Arrival intensity scale parameter (lambda = A * exp(-k * delta)).
    k : float
        Arrival intensity decay parameter.
    X0 : float
        Initial cash position.
    q0 : int
        Initial inventory.
    n_paths : int
        Number of Monte Carlo paths per gamma.
    gammas : List[float]
        Risk aversion values to test.
    seed : int
        Master random seed for reproducibility.
    """

    S0: float = 100.0
    T: float = 1.0
    dt: float = 0.005
    sigma: float = 2.0
    A: float = 140.0
    k: float = 1.5
    X0: float = 0.0
    q0: int = 0
    n_paths: int = 1000
    gammas: List[float] = field(default_factory=lambda: [0.01, 0.1, 0.5])
    seed: int = 42

    def __post_init__(self) -> None:
        """Validate parameters after initialization."""
        n_steps = self.T / self.dt
        assert abs(n_steps - round(n_steps)) < 1e-10, (
            f"T/dt must be an integer, got {n_steps}"
        )
        assert self.S0 > 0, "Initial price must be positive"
        assert self.sigma > 0, "Volatility must be positive"
        assert self.A > 0, "Arrival intensity scale must be positive"
        assert self.k > 0, "Arrival intensity decay must be positive"
        assert self.n_paths > 0, "Number of paths must be positive"
        assert all(g > 0 for g in self.gammas), "All gamma values must be positive"

    @property
    def n_steps(self) -> int:
        """Number of time steps per path."""
        return int(round(self.T / self.dt))

    @property
    def price_increment(self) -> float:
        """Binomial price increment magnitude: sigma * sqrt(dt)."""
        import math
        return self.sigma * math.sqrt(self.dt)
