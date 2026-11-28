import pandas as pd
import numpy as np
from src.catchpred.monitoring import calculate_psi


def test_psi_identical_distributions():
    """Identical distributions should have PSI approximately equal to 0.0."""
    np.random.seed(42)
    sample = pd.Series(np.random.normal(loc=50.0, scale=10.0, size=500))
    psi = calculate_psi(sample, sample)
    assert psi < 0.05


def test_psi_shifted_distribution():
    """A heavily drifted distribution must yield a large PSI (> 0.25)."""
    np.random.seed(42)
    train_data = pd.Series(np.random.normal(loc=20.0, scale=5.0, size=500))
    shifted_data = pd.Series(np.random.normal(loc=100.0, scale=5.0, size=500))
    psi = calculate_psi(train_data, shifted_data)
    assert psi > 0.25