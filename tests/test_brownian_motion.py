import numpy as np
import pytest
from derimo.processes import BrownianMotion


def test_paths_shape():
    bm = BrownianMotion(T=1.0, n_steps=252, n_paths=10, seed=42)
    bm.simulate()
    assert bm.paths.shape == (10, 253)


def test_paths_start_at_zero():
    bm = BrownianMotion(T=1.0, n_steps=100, n_paths=50, seed=0)
    bm.simulate()
    assert np.all(bm.paths[:, 0] == 0.0)


def test_reproducibility():
    bm1 = BrownianMotion(T=1.0, n_steps=100, n_paths=5, seed=42)
    bm2 = BrownianMotion(T=1.0, n_steps=100, n_paths=5, seed=42)
    bm1.simulate()
    bm2.simulate()
    assert np.allclose(bm1.paths, bm2.paths)


def test_different_seeds_differ():
    bm1 = BrownianMotion(T=1.0, n_steps=100, n_paths=5, seed=1)
    bm2 = BrownianMotion(T=1.0, n_steps=100, n_paths=5, seed=2)
    bm1.simulate()
    bm2.simulate()
    assert not np.allclose(bm1.paths, bm2.paths)


def test_simulate_before_plot_raises():
    bm = BrownianMotion(T=1.0, n_steps=100, n_paths=5, seed=42)
    with pytest.raises(ValueError):
        bm.plot(show=False)