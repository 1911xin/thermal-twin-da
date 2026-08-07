import numpy as np

from thermal_twin_da.sensors import SensorConfig, observe_temperature


def test_sensor_generation_is_reproducible() -> None:
    truth = np.array([10.0, 11.0, 12.0])
    time = np.array([0.0, 60.0, 120.0])
    config = SensorConfig(noise_std=0.3, missing_probability=0.0, drift_rate=0.1)
    first, first_bias = observe_temperature(truth, time, config, seed=7)
    second, second_bias = observe_temperature(truth, time, config, seed=7)
    np.testing.assert_allclose(first, second)
    np.testing.assert_allclose(first_bias, second_bias)


def test_drift_is_correct_without_random_noise() -> None:
    truth = np.array([20.0, 20.0, 20.0])
    time = np.array([0.0, 60.0, 120.0])
    observed, bias = observe_temperature(
        truth, time, SensorConfig(noise_std=0.0, missing_probability=0.0, drift_rate=0.2, initial_bias=1.0), seed=0
    )
    np.testing.assert_allclose(bias, [1.0, 1.2, 1.4])
    np.testing.assert_allclose(observed, truth + bias)
