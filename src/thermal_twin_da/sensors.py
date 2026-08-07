from __future__ import annotations

"""Synthetic industrial-temperature sensor imperfections.

The sensor model separates random measurement noise, missing packets, and a
slow calibration drift. Keeping these effects explicit makes later filter
robustness claims testable rather than anecdotal.
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class SensorConfig:
    noise_std: float = 0.5
    missing_probability: float = 0.05
    drift_rate: float = 0.002  # degC per minute
    initial_bias: float = 0.0


def observe_temperature(
    true_temperature: NDArray[np.float64],
    time_seconds: NDArray[np.float64],
    config: SensorConfig,
    seed: int,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return observed temperatures and their deterministic time-varying bias.

    Missing observations are represented as NaN, matching common tabular
    industrial historian exports.  The provided seed makes every experiment
    exactly reproducible.
    """
    if true_temperature.shape != time_seconds.shape:
        raise ValueError("true_temperature and time_seconds must have the same shape")
    if not 0.0 <= config.missing_probability < 1.0:
        raise ValueError("missing_probability must be in [0, 1)")

    generator = np.random.default_rng(seed)
    bias = config.initial_bias + config.drift_rate * time_seconds / 60.0
    observation = true_temperature + bias + generator.normal(0.0, config.noise_std, size=true_temperature.shape)
    observation[generator.random(true_temperature.shape) < config.missing_probability] = np.nan
    return observation, bias
