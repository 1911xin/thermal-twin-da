"""Generate reproducible noisy, missing and drifting sensor observations."""

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
from thermal_twin_da.model import HeatExchangerInputs, HeatExchangerParameters, rhs
from thermal_twin_da.sensors import SensorConfig, observe_temperature


def simulate_truth(time: np.ndarray) -> np.ndarray:
    parameters = HeatExchangerParameters()

    def time_varying_rhs(t: float, state: np.ndarray) -> np.ndarray:
        inputs = HeatExchangerInputs(
            hot_inlet_temperature=120.0 if t < 600.0 else 135.0,
            cold_inlet_temperature=25.0,
            hot_mass_flow=1.2,
            cold_mass_flow=1.0,
        )
        return rhs(t, state, inputs, parameters)

    solution = solve_ivp(
        time_varying_rhs, (time[0], time[-1]), [85.0, 35.0], t_eval=time, rtol=1e-8, atol=1e-10
    )
    if not solution.success:
        raise RuntimeError(solution.message)
    return solution.y


def main() -> None:
    root = Path(__file__).parents[1]
    time = np.linspace(0.0, 1_800.0, 901)
    hot_truth, cold_truth = simulate_truth(time)
    hot_obs, hot_bias = observe_temperature(hot_truth, time, SensorConfig(), seed=20260807)
    cold_obs, cold_bias = observe_temperature(
        cold_truth, time, SensorConfig(noise_std=0.4, missing_probability=0.08, drift_rate=-0.001), seed=20260808
    )

    output_data = root / "data" / "simulated_sensor_data.csv"
    np.savetxt(
        output_data,
        np.column_stack((time, hot_truth, cold_truth, hot_obs, cold_obs, hot_bias, cold_bias)),
        delimiter=",",
        header="time_s,hot_true_c,cold_true_c,hot_sensor_c,cold_sensor_c,hot_bias_c,cold_bias_c",
        comments="",
    )

    figure, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    for axis, truth, observation, label in [
        (axes[0], hot_truth, hot_obs, "Hot side"),
        (axes[1], cold_truth, cold_obs, "Cold side"),
    ]:
        axis.plot(time / 60, truth, color="black", linewidth=2, label="True state")
        axis.scatter(time / 60, observation, s=5, alpha=0.55, label="Sensor observation")
        axis.set(ylabel="Temperature (°C)", title=label)
        axis.legend(loc="best")
    axes[1].set(xlabel="Time (min)")
    figure.tight_layout()
    output_figure = root / "results" / "sensor_data_quality.png"
    figure.savefig(output_figure, dpi=160)
    print(f"Saved {output_data}")
    print(f"Saved {output_figure}")


if __name__ == "__main__":
    main()
