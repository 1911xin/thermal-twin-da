"""Compare a fixed-UA linear KF with an EKF on a nonlinear exchanger."""

from __future__ import annotations

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
from run_kalman_filter import discrete_model
from thermal_twin_da.filtering import extended_kalman_filter, linear_kalman_filter
from thermal_twin_da.model import HeatExchangerInputs, HeatExchangerParameters
from thermal_twin_da.nonlinear_model import NonlinearUAConfig, jacobian, rhs
from thermal_twin_da.sensors import SensorConfig, observe_temperature


def inputs_at(time_seconds: float) -> HeatExchangerInputs:
    return HeatExchangerInputs(120.0 if time_seconds < 600.0 else 135.0, 25.0, 1.2, 1.0)


def simulate_nonlinear_truth(time: np.ndarray, parameters: HeatExchangerParameters, config: NonlinearUAConfig) -> np.ndarray:
    solution = solve_ivp(lambda t, x: rhs(t, x, inputs_at(t), parameters, config), (time[0], time[-1]), [85.0, 35.0], t_eval=time, rtol=1e-8, atol=1e-10)
    if not solution.success:
        raise RuntimeError(solution.message)
    return solution.y.T


def main() -> None:
    root = Path(__file__).parents[1]
    time = np.linspace(0.0, 1_800.0, 901)
    dt = time[1] - time[0]
    parameters, config = HeatExchangerParameters(), NonlinearUAConfig()
    truth = simulate_nonlinear_truth(time, parameters, config)
    hot_obs, _ = observe_temperature(truth[:, 0], time, SensorConfig(), seed=20260807)
    cold_obs, _ = observe_temperature(truth[:, 1], time, SensorConfig(noise_std=0.4, missing_probability=0.08, drift_rate=-0.001), seed=20260808)
    observations = np.column_stack((hot_obs, cold_obs))
    process_covariance = np.diag([0.03**2, 0.03**2])
    observation_covariance = np.diag([0.5**2, 0.4**2])
    initial_mean, initial_covariance = np.array([82.0, 37.0]), np.diag([4.0**2, 4.0**2])

    linear_transition, input_matrix = discrete_model(parameters, dt)
    known_inputs = np.array([[inputs_at(t).hot_inlet_temperature, inputs_at(t).cold_inlet_temperature] for t in time])
    linear_result = linear_kalman_filter(observations, linear_transition, (input_matrix @ known_inputs.T).T, process_covariance, np.eye(2), observation_covariance, initial_mean, initial_covariance)

    def transition_function(state: np.ndarray, index: int) -> np.ndarray:
        return state + dt * rhs(time[index], state, inputs_at(time[index]), parameters, config)

    def transition_jacobian(state: np.ndarray, index: int) -> np.ndarray:
        return np.eye(2) + dt * jacobian(state, inputs_at(time[index]), parameters, config)

    ekf_result = extended_kalman_filter(observations, transition_function, transition_jacobian, process_covariance, np.eye(2), observation_covariance, initial_mean, initial_covariance)
    linear_rmse = np.sqrt(np.mean((linear_result.state_mean - truth) ** 2, axis=0))
    ekf_rmse = np.sqrt(np.mean((ekf_result.state_mean - truth) ** 2, axis=0))
    print(f"Linear KF RMSE [hot, cold]: {linear_rmse.round(3)} °C")
    print(f"EKF RMSE       [hot, cold]: {ekf_rmse.round(3)} °C")

    figure, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    for index, axis in enumerate(axes):
        axis.plot(time / 60, truth[:, index], color="black", linewidth=2, label="Nonlinear truth")
        axis.plot(time / 60, linear_result.state_mean[:, index], color="tab:orange", label="Linear KF")
        axis.plot(time / 60, ekf_result.state_mean[:, index], color="tab:red", label="EKF")
        axis.set(ylabel="Temperature (°C)", title=("Hot side" if index == 0 else "Cold side"))
        axis.legend(loc="best")
    axes[1].set(xlabel="Time (min)")
    figure.tight_layout()
    figure.savefig(root / "results" / "nonlinear_kf_ekf_comparison.png", dpi=160)


if __name__ == "__main__":
    main()
