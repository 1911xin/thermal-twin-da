"""Small, auditable Kalman-filter baseline for the thermal twin."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass
class KalmanResult:
    state_mean: NDArray[np.float64]
    state_covariance: NDArray[np.float64]
    innovation: NDArray[np.float64]


def extended_kalman_filter(
    observations: NDArray[np.float64],
    transition_function,
    transition_jacobian,
    process_covariance: NDArray[np.float64],
    observation_matrix: NDArray[np.float64],
    observation_covariance: NDArray[np.float64],
    initial_mean: NDArray[np.float64],
    initial_covariance: NDArray[np.float64],
) -> KalmanResult:
    """Run an EKF with a nonlinear state transition and linear temperature sensors."""
    n_time, n_sensors = observations.shape
    n_state = initial_mean.size
    means = np.empty((n_time, n_state))
    covariances = np.empty((n_time, n_state, n_state))
    innovations = np.full((n_time, n_sensors), np.nan)
    mean, covariance = initial_mean.copy(), initial_covariance.copy()
    for index, observation in enumerate(observations):
        transition = transition_jacobian(mean, index)
        predicted_mean = transition_function(mean, index)
        predicted_covariance = transition @ covariance @ transition.T + process_covariance
        available = np.isfinite(observation)
        if np.any(available):
            h = observation_matrix[available]
            r = observation_covariance[np.ix_(available, available)]
            residual = observation[available] - h @ predicted_mean
            innovation_covariance = h @ predicted_covariance @ h.T + r
            gain = np.linalg.solve(innovation_covariance, h @ predicted_covariance).T
            mean = predicted_mean + gain @ residual
            identity = np.eye(n_state)
            covariance = (identity - gain @ h) @ predicted_covariance @ (identity - gain @ h).T + gain @ r @ gain.T
            innovations[index, available] = residual
        else:
            mean, covariance = predicted_mean, predicted_covariance
        means[index], covariances[index] = mean, covariance
    return KalmanResult(means, covariances, innovations)


def linear_kalman_filter(
    observations: NDArray[np.float64],
    transition: NDArray[np.float64],
    offsets: NDArray[np.float64],
    process_covariance: NDArray[np.float64],
    observation_matrix: NDArray[np.float64],
    observation_covariance: NDArray[np.float64],
    initial_mean: NDArray[np.float64],
    initial_covariance: NDArray[np.float64],
) -> KalmanResult:
    """Run a discrete linear KF, skipping sensor packets represented as NaN."""
    n_time, n_sensors = observations.shape
    n_state = initial_mean.size
    means = np.empty((n_time, n_state))
    covariances = np.empty((n_time, n_state, n_state))
    innovations = np.full((n_time, n_sensors), np.nan)
    mean, covariance = initial_mean.copy(), initial_covariance.copy()

    for index, observation in enumerate(observations):
        predicted_mean = transition @ mean + offsets[index]
        predicted_covariance = transition @ covariance @ transition.T + process_covariance
        available = np.isfinite(observation)
        if np.any(available):
            h = observation_matrix[available]
            r = observation_covariance[np.ix_(available, available)]
            residual = observation[available] - h @ predicted_mean
            innovation_covariance = h @ predicted_covariance @ h.T + r
            gain = np.linalg.solve(innovation_covariance, h @ predicted_covariance).T
            mean = predicted_mean + gain @ residual
            identity = np.eye(n_state)
            covariance = (identity - gain @ h) @ predicted_covariance @ (identity - gain @ h).T + gain @ r @ gain.T
            innovations[index, available] = residual
        else:
            mean, covariance = predicted_mean, predicted_covariance
        means[index], covariances[index] = mean, covariance
    return KalmanResult(means, covariances, innovations)
