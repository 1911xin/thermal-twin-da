"""Run the Week-1 open-loop dynamic heat-exchanger simulation."""

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
from thermal_twin_da.model import HeatExchangerInputs, HeatExchangerParameters, rhs


def main() -> None:
    parameters = HeatExchangerParameters()
    time = np.linspace(0.0, 1_800.0, 901)

    def time_varying_rhs(t: float, state: np.ndarray) -> np.ndarray:
        # A realistic inlet-temperature disturbance at t = 600 s.
        hot_inlet = 120.0 if t < 600.0 else 135.0
        inputs = HeatExchangerInputs(
            hot_inlet_temperature=hot_inlet,
            cold_inlet_temperature=25.0,
            hot_mass_flow=1.2,
            cold_mass_flow=1.0,
        )
        return rhs(t, state, inputs, parameters)

    solution = solve_ivp(
        time_varying_rhs,
        (time[0], time[-1]),
        [85.0, 35.0],
        t_eval=time,
        rtol=1e-8,
        atol=1e-10,
    )
    if not solution.success:
        raise RuntimeError(solution.message)

    # `tight_layout` keeps this compatible with the older Matplotlib bundled
    # in some scientific Python distributions.
    figure, axis = plt.subplots(figsize=(8, 4.5))
    axis.plot(solution.t / 60, solution.y[0], label="Hot-side outlet $T_h$")
    axis.plot(solution.t / 60, solution.y[1], label="Cold-side outlet $T_c$")
    axis.axvline(10, color="0.5", linestyle="--", label="Hot-inlet disturbance")
    axis.set(xlabel="Time (min)", ylabel="Temperature (°C)", title="Dynamic heat-exchanger open-loop response")
    axis.legend()
    figure.tight_layout()
    output = Path(__file__).parents[1] / "results" / "open_loop_response.png"
    figure.savefig(output, dpi=160)
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
