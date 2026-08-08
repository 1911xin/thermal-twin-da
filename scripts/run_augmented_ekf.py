"""Week-5 online inversion of an unknown constant UA using an augmented EKF."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
from thermal_twin_da.filtering import extended_kalman_filter
from thermal_twin_da.model import HeatExchangerInputs, HeatExchangerParameters, rhs
from thermal_twin_da.parameter_estimation import augmented_transition, augmented_transition_jacobian
from thermal_twin_da.sensors import SensorConfig, observe_temperature


def inputs_at(time_seconds: float) -> HeatExchangerInputs:
    # The step is deliberate excitation: without a changing temperature
    # difference, UA is much less identifiable from temperature observations.
    return HeatExchangerInputs(120.0 if time_seconds < 600.0 else 135.0, 25.0, 1.2, 1.0)


def main() -> None:
    root = Path(__file__).parents[1]
    time = np.linspace(0.0, 1_800.0, 901)
    dt = time[1] - time[0]
    nominal_parameters = HeatExchangerParameters(ua=8_000.0)
    true_ua = 10_500.0
    true_parameters = replace(nominal_parameters, ua=true_ua)
    solution = solve_ivp(lambda t, x: rhs(t, x, inputs_at(t), true_parameters), (time[0], time[-1]), [85.0, 35.0], t_eval=time, rtol=1e-8, atol=1e-10)
    if not solution.success:
        raise RuntimeError(solution.message)
    truth = solution.y.T
    # No drift in this experiment: isolate parameter inversion before separating
    # parameter changes from sensor faults in the next robustness experiment.
    hot_obs, _ = observe_temperature(truth[:, 0], time, SensorConfig(noise_std=0.5, missing_probability=0.05, drift_rate=0.0), seed=20260809)
    cold_obs, _ = observe_temperature(truth[:, 1], time, SensorConfig(noise_std=0.4, missing_probability=0.08, drift_rate=0.0), seed=20260810)
    observations = np.column_stack((hot_obs, cold_obs))

    def transition_function(state: np.ndarray, index: int) -> np.ndarray:
        return augmented_transition(state, inputs_at(time[index]), nominal_parameters, dt)

    def transition_jacobian(state: np.ndarray, index: int) -> np.ndarray:
        return augmented_transition_jacobian(state, inputs_at(time[index]), nominal_parameters, dt)

    result = extended_kalman_filter(
        observations, transition_function, transition_jacobian,
        process_covariance=np.diag([0.03**2, 0.03**2, 0.005**2]),
        observation_matrix=np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
        observation_covariance=np.diag([0.5**2, 0.4**2]),
        initial_mean=np.array([82.0, 37.0, np.log(8_000.0)]),
        initial_covariance=np.diag([4.0**2, 4.0**2, 0.35**2]),
    )
    ua_estimate = np.exp(result.state_mean[:, 2])
    ua_std_approximation = ua_estimate * np.sqrt(result.state_covariance[:, 2, 2])
    temperature_rmse = np.sqrt(np.mean((result.state_mean[:, :2] - truth) ** 2, axis=0))
    print(f"True UA: {true_ua:.0f} W/K")
    print(f"Final UA estimate: {ua_estimate[-1]:.0f} ± {1.96 * ua_std_approximation[-1]:.0f} W/K (95% local approximation)")
    print(f"State RMSE [hot, cold]: {temperature_rmse.round(3)} °C")

    figure, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    axes[0].plot(time / 60, ua_estimate, color="tab:purple", label="Augmented-EKF estimate")
    axes[0].fill_between(time / 60, ua_estimate - 1.96 * ua_std_approximation, ua_estimate + 1.96 * ua_std_approximation, color="tab:purple", alpha=0.2, label="95% local interval")
    axes[0].axhline(true_ua, color="black", linestyle="--", label="True UA (evaluation only)")
    axes[0].set(ylabel="UA (W/K)", title="Online heat-transfer-capacity inversion")
    axes[0].legend(loc="best")
    axes[1].plot(time / 60, truth[:, 0], color="black", label="Hot-side truth")
    axes[1].plot(time / 60, result.state_mean[:, 0], color="tab:red", label="Hot-side estimate")
    axes[1].plot(time / 60, truth[:, 1], color="0.4", linestyle="--", label="Cold-side truth")
    axes[1].plot(time / 60, result.state_mean[:, 1], color="tab:blue", label="Cold-side estimate")
    axes[1].set(xlabel="Time (min)", ylabel="Temperature (°C)", title="State estimates")
    axes[1].legend(loc="best", ncol=2, fontsize=8)
    figure.tight_layout()
    figure.savefig(root / "results" / "augmented_ekf_ua_inversion.png", dpi=160)


if __name__ == "__main__":
    main()
