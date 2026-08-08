"""Augmented-state model for online heat-transfer-capacity inversion."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from .model import HeatExchangerInputs, HeatExchangerParameters, rhs


def augmented_transition(
    augmented_state: np.ndarray,
    inputs: HeatExchangerInputs,
    base_parameters: HeatExchangerParameters,
    step_seconds: float,
) -> np.ndarray:
    """Euler transition for [Th, Tc, log(UA)], with log(UA) a random-walk state."""
    temperatures, log_ua = augmented_state[:2], augmented_state[2]
    parameters = replace(base_parameters, ua=float(np.exp(log_ua)))
    next_temperatures = temperatures + step_seconds * rhs(0.0, temperatures, inputs, parameters)
    return np.array([next_temperatures[0], next_temperatures[1], log_ua])


def augmented_transition_jacobian(
    augmented_state: np.ndarray,
    inputs: HeatExchangerInputs,
    base_parameters: HeatExchangerParameters,
    step_seconds: float,
) -> np.ndarray:
    """Analytical Jacobian of the augmented Euler transition.

    The log transform guarantees UA > 0 and makes multiplicative uncertainty
    (for example, ±30 percent) natural to represent with a Gaussian state.
    """
    hot_temperature, cold_temperature, log_ua = augmented_state
    ua = float(np.exp(log_ua))
    hot_flow_heat_capacity = inputs.hot_mass_flow * base_parameters.hot_cp
    cold_flow_heat_capacity = inputs.cold_mass_flow * base_parameters.cold_cp
    a = np.array([
        [-(hot_flow_heat_capacity + ua) / base_parameters.hot_heat_capacity, ua / base_parameters.hot_heat_capacity],
        [ua / base_parameters.cold_heat_capacity, -(cold_flow_heat_capacity + ua) / base_parameters.cold_heat_capacity],
    ])
    # d f / d log(UA) = d f / d UA * d UA / d log(UA) = d f / d UA * UA.
    temperature_difference = hot_temperature - cold_temperature
    parameter_column = np.array([
        -step_seconds * ua * temperature_difference / base_parameters.hot_heat_capacity,
        step_seconds * ua * temperature_difference / base_parameters.cold_heat_capacity,
    ])
    return np.block([
        [np.eye(2) + step_seconds * a, parameter_column[:, None]],
        [np.zeros((1, 2)), np.ones((1, 1))],
    ])
