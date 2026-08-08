import numpy as np

from thermal_twin_da.model import HeatExchangerInputs, HeatExchangerParameters
from thermal_twin_da.parameter_estimation import augmented_transition, augmented_transition_jacobian


def test_augmented_jacobian_matches_finite_difference() -> None:
    parameters = HeatExchangerParameters()
    inputs = HeatExchangerInputs(120.0, 25.0, 1.2, 1.0)
    state, step = np.array([85.0, 40.0, np.log(8_000.0)]), 1e-5
    finite_difference = np.column_stack([
        (augmented_transition(state + np.eye(3)[i] * step, inputs, parameters, 2.0) - augmented_transition(state - np.eye(3)[i] * step, inputs, parameters, 2.0)) / (2.0 * step)
        for i in range(3)
    ])
    np.testing.assert_allclose(augmented_transition_jacobian(state, inputs, parameters, 2.0), finite_difference, rtol=1e-5, atol=1e-7)
