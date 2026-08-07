import numpy as np

from thermal_twin_da.model import HeatExchangerInputs, HeatExchangerParameters, rhs


def test_equal_temperature_has_no_interstream_heat_transfer() -> None:
    parameters = HeatExchangerParameters()
    inputs = HeatExchangerInputs(80.0, 30.0, 0.0, 0.0)
    derivative = rhs(0.0, np.array([50.0, 50.0]), inputs, parameters)
    np.testing.assert_allclose(derivative, [0.0, 0.0])


def test_heat_flows_from_hot_side_to_cold_side_without_inlet_flow() -> None:
    parameters = HeatExchangerParameters()
    inputs = HeatExchangerInputs(100.0, 20.0, 0.0, 0.0)
    derivative = rhs(0.0, np.array([80.0, 30.0]), inputs, parameters)
    assert derivative[0] < 0.0
    assert derivative[1] > 0.0
