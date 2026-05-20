"""
Brownian Motion
===============
Simulation of standard Brownian motion (Wiener process).

Mathematical foundation:
    A standard Brownian motion W(t) satisfies:
        - W(0) = 0
        - Independent increments
        - W(t) - W(s) ~ N(0, t-s) for 0 <= s < t
        - Continuous paths

Reference:
    Shreve, Stochastic Calculus for Finance II, Chapter 3
"""

import numpy as np
import matplotlib.pyplot as plt
from typing import Optional


class BrownianMotion:
    """
    Standard Brownian motion (Wiener process) simulator.

    Parameters
    ----------
    T : float
        Total time horizon.
    n_steps : int
        Number of discrete time steps.
    n_paths : int
        Number of independent paths to simulate.
    seed : Optional[int]
        Random seed for reproducibility.
    """
    def __init__(self, T: float, n_steps: int, n_paths: int, seed: Optional[int] = None) -> None:
        self.T = T
        self.n_steps = n_steps
        self.n_paths = n_paths
        self.seed = seed
        self.dt = T / n_steps
        self.time_grid = np.linspace(0, T, n_steps + 1)
        self.paths = None

    def simulate(self) -> np.ndarray:
        """
        Simulate Brownian motion paths.

        Returns
        -------
        np.ndarray
            Array of shape (n_paths, n_steps + 1) containing
            simulated paths. First column is always zero.
        """
        rng = np.random.default_rng(self.seed)

        dW = rng.normal(
            loc=0.0,
            scale=np.sqrt(self.dt),
            size=(self.n_paths, self.n_steps)
        )

        W = np.zeros((self.n_paths, self.n_steps + 1))
        W[:, 1:] = np.cumsum(dW, axis=1)

        self.paths = W
        return W
    
    def plot(self, title: str = "Brownian Motion", show: bool = True,) -> None:
        """
        Plot simulated Brownian motion paths.

        Parameters
        ----------
        title : str
            Plot title.
        show : bool
            Whether to call plt.show().
        """
        if self.paths is None:
            raise ValueError("No paths to plot. Call simulate() first.")

        fig, ax = plt.subplots(figsize=(10, 6))

        for i in range(self.n_paths):
            ax.plot(
                self.time_grid,
                self.paths[i],
                linewidth=0.8,
                alpha=0.6,
            )

        ax.axhline(y=0, color="black", linewidth=0.8, linestyle="--")
        ax.set_xlabel("Time $t$")
        ax.set_ylabel("$W(t)$")
        ax.set_title(title)
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        if show:
            plt.show()