import numpy as np

from thermal_twin_da.model import HeatExchangerInputs, HeatExchangerParameters
from thermal_twin_da.nonlinear_model import NonlinearUAConfig, effective_ua, jacobian, rhs


def test_effective_ua_increases_with_mean_temperature() -> None:
    parameters, config = HeatExchangerParameters(), NonlinearUAConfig()
    assert effective_ua(np.array([100.0, 80.0]), parameters, config) > effective_ua(np.array([60.0, 40.0]), parameters, config)


def test_analytical_jacobian_matches_finite_difference() -> None:
    parameters, config = HeatExchangerParameters(), NonlinearUAConfig()
    inputs = HeatExchangerInputs(120.0, 25.0, 1.2, 1.0)
    state, step = np.array([85.0, 40.0]), 1e-5
    finite_difference = np.column_stack([
        (rhs(0.0, state + np.eye(2)[i] * step, inputs, parameters, config) - rhs(0.0, state - np.eye(2)[i] * step, inputs, parameters, config)) / (2.0 * step)
        for i in range(2)
    ])
    np.testing.assert_allclose(jacobian(state, inputs, parameters, config), finite_difference, rtol=1e-5, atol=1e-8)
