from __future__ import annotations

"""Week-3 baseline: estimate true exchanger temperatures from imperfect sensors."""

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
from thermal_twin_da.filtering import linear_kalman_filter
from thermal_twin_da.model import HeatExchangerParameters
from thermal_twin_da.sensors import SensorConfig, observe_temperature
from generate_sensor_data import simulate_truth


def discrete_model(parameters: HeatExchangerParameters, step_seconds: float) -> tuple[np.ndarray, np.ndarray]:
    """Forward-Euler discretization of the affine two-control-volume model."""
    hot_flow, cold_flow = 1.2, 1.0
    continuous_transition = np.array([
        [-(hot_flow * parameters.hot_cp + parameters.ua) / parameters.hot_heat_capacity, parameters.ua / parameters.hot_heat_capacity],
        [parameters.ua / parameters.cold_heat_capacity, -(cold_flow * parameters.cold_cp + parameters.ua) / parameters.cold_heat_capacity],
    ])
    input_matrix = np.array([
        [hot_flow * parameters.hot_cp / parameters.hot_heat_capacity, 0.0],
        [0.0, cold_flow * parameters.cold_cp / parameters.cold_heat_capacity],
    ])
    return np.eye(2) + step_seconds * continuous_transition, step_seconds * input_matrix


def main() -> None:
    root = Path(__file__).parents[1]
    time = np.linspace(0.0, 1_800.0, 901)
    truth = simulate_truth(time).T
    hot_obs, _ = observe_temperature(truth[:, 0], time, SensorConfig(), seed=20260807)
    cold_obs, _ = observe_temperature(truth[:, 1], time, SensorConfig(noise_std=0.4, missing_probability=0.08, drift_rate=-0.001), seed=20260808)
    observations = np.column_stack((hot_obs, cold_obs))
    transition, input_matrix = discrete_model(HeatExchangerParameters(), time[1] - time[0])
    inputs = np.column_stack((np.where(time < 600.0, 120.0, 135.0), np.full(time.size, 25.0)))
    result = linear_kalman_filter(
        observations, transition, (input_matrix @ inputs.T).T, np.diag([0.03**2, 0.03**2]), np.eye(2), np.diag([0.5**2, 0.4**2]),
        np.array([82.0, 37.0]), np.diag([4.0**2, 4.0**2]),
    )
    sensor_rmse = np.sqrt(np.nanmean((observations - truth) ** 2, axis=0))
    filter_rmse = np.sqrt(np.mean((result.state_mean - truth) ** 2, axis=0))
    print(f"Raw sensor RMSE [hot, cold]: {sensor_rmse.round(3)} °C")
    print(f"KF state RMSE    [hot, cold]: {filter_rmse.round(3)} °C")
    figure, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    for index, axis in enumerate(axes):
        std = np.sqrt(result.state_covariance[:, index, index])
        axis.plot(time / 60, truth[:, index], color="black", linewidth=2, label="True state (evaluation only)")
        axis.scatter(time / 60, observations[:, index], s=4, alpha=0.25, label="Sensor")
        axis.plot(time / 60, result.state_mean[:, index], color="tab:red", label="KF estimate")
        axis.fill_between(time / 60, result.state_mean[:, index] - 1.96 * std, result.state_mean[:, index] + 1.96 * std, color="tab:red", alpha=0.18, label="95% KF interval")
        axis.set(ylabel="Temperature (°C)", title=("Hot side" if index == 0 else "Cold side"))
        axis.legend(loc="best", fontsize=8)
    axes[1].set(xlabel="Time (min)")
    figure.tight_layout()
    figure.savefig(root / "results" / "kalman_filter_baseline.png", dpi=160)


if __name__ == "__main__":
    main()
