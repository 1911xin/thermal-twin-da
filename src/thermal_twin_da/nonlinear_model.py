"""Nonlinear exchanger model with a temperature-dependent effective UA.

This is an explicit engineering approximation for a portfolio experiment, not
a universal heat-transfer correlation for every exchanger geometry.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .model import HeatExchangerInputs, HeatExchangerParameters


@dataclass(frozen=True)
class NonlinearUAConfig:
    sensitivity: float = 0.35
    reference_temperature: float = 70.0  # degC
    temperature_scale: float = 30.0  # K


def effective_ua(state: np.ndarray, parameters: HeatExchangerParameters, config: NonlinearUAConfig) -> float:
    """Bounded positive effective UA as a function of mean fluid temperature."""
    mean_temperature = 0.5 * (state[0] + state[1])
    scaled_temperature = (mean_temperature - config.reference_temperature) / config.temperature_scale
    return parameters.ua * (1.0 + config.sensitivity * np.tanh(scaled_temperature))


def rhs(
    time: float,
    state: np.ndarray,
    inputs: HeatExchangerInputs,
    parameters: HeatExchangerParameters,
    config: NonlinearUAConfig,
) -> np.ndarray:
    """Nonlinear state derivative obtained from the same energy balances."""
    del time
    hot_temperature, cold_temperature = state
    ua = effective_ua(state, parameters, config)
    heat_transfer = ua * (hot_temperature - cold_temperature)
    hot_convection = inputs.hot_mass_flow * parameters.hot_cp * (inputs.hot_inlet_temperature - hot_temperature)
    cold_convection = inputs.cold_mass_flow * parameters.cold_cp * (inputs.cold_inlet_temperature - cold_temperature)
    return np.array([
        (hot_convection - heat_transfer) / parameters.hot_heat_capacity,
        (cold_convection + heat_transfer) / parameters.cold_heat_capacity,
    ])


def jacobian(state: np.ndarray, inputs: HeatExchangerInputs, parameters: HeatExchangerParameters, config: NonlinearUAConfig) -> np.ndarray:
    """Analytical Jacobian ∂rhs/∂state used by the EKF covariance update."""
    hot_temperature, cold_temperature = state
    delta_temperature = hot_temperature - cold_temperature
    mean_temperature = 0.5 * (hot_temperature + cold_temperature)
    scaled_temperature = (mean_temperature - config.reference_temperature) / config.temperature_scale
    ua = effective_ua(state, parameters, config)
    # dUA/dTh = dUA/dTc because UA depends on the mean temperature.
    ua_derivative = parameters.ua * config.sensitivity * (1.0 - np.tanh(scaled_temperature) ** 2) / (2.0 * config.temperature_scale)
    hot_flow_heat_capacity = inputs.hot_mass_flow * parameters.hot_cp
    cold_flow_heat_capacity = inputs.cold_mass_flow * parameters.cold_cp
    return np.array([
        [(-hot_flow_heat_capacity - ua_derivative * delta_temperature - ua) / parameters.hot_heat_capacity,
         (-ua_derivative * delta_temperature + ua) / parameters.hot_heat_capacity],
        [(ua_derivative * delta_temperature + ua) / parameters.cold_heat_capacity,
         (ua_derivative * delta_temperature - ua - cold_flow_heat_capacity) / parameters.cold_heat_capacity],
    ])
