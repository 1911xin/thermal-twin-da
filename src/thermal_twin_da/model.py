"""Lumped dynamic counter-flow heat-exchanger model.

The two state variables are bulk hot- and cold-side outlet temperatures in degC.
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class HeatExchangerParameters:
    """Physical parameters in SI units except temperature (degC differences are K)."""

    hot_heat_capacity: float = 2.0e5  # J/K
    cold_heat_capacity: float = 2.5e5  # J/K
    ua: float = 8.0e3  # W/K
    hot_cp: float = 4.18e3  # J/(kg K)
    cold_cp: float = 4.18e3  # J/(kg K)


@dataclass(frozen=True)
class HeatExchangerInputs:
    """Known boundary conditions for one simulation instant."""

    hot_inlet_temperature: float
    cold_inlet_temperature: float
    hot_mass_flow: float
    cold_mass_flow: float


def rhs(
    time: float,
    state: NDArray[np.float64],
    inputs: HeatExchangerInputs,
    parameters: HeatExchangerParameters,
) -> NDArray[np.float64]:
    """Return d[hot_temperature, cold_temperature]/dt from energy conservation."""
    del time  # Kept for scipy.integrate.solve_ivp compatibility.
    hot_temperature, cold_temperature = state
    heat_transfer = parameters.ua * (hot_temperature - cold_temperature)
    hot_convection = inputs.hot_mass_flow * parameters.hot_cp * (
        inputs.hot_inlet_temperature - hot_temperature
    )
    cold_convection = inputs.cold_mass_flow * parameters.cold_cp * (
        inputs.cold_inlet_temperature - cold_temperature
    )
    return np.array(
        [
            (hot_convection - heat_transfer) / parameters.hot_heat_capacity,
            (cold_convection + heat_transfer) / parameters.cold_heat_capacity,
        ],
        dtype=float,
    )
