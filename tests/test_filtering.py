import numpy as np

from thermal_twin_da.filtering import extended_kalman_filter, linear_kalman_filter


def test_missing_observation_uses_prediction_only() -> None:
    result = linear_kalman_filter(
        observations=np.array([[np.nan]]), transition=np.array([[2.0]]), offsets=np.array([[1.0]]),
        process_covariance=np.array([[0.0]]), observation_matrix=np.array([[1.0]]), observation_covariance=np.array([[1.0]]),
        initial_mean=np.array([3.0]), initial_covariance=np.array([[2.0]]),
    )
    np.testing.assert_allclose(result.state_mean, [[7.0]])
    np.testing.assert_allclose(result.state_covariance, [[[8.0]]])
    assert np.isnan(result.innovation[0, 0])


def test_ekf_missing_observation_uses_nonlinear_prediction() -> None:
    result = extended_kalman_filter(
        observations=np.array([[np.nan]]), transition_function=lambda x, _: x**2, transition_jacobian=lambda x, _: np.array([[2.0 * x[0]]]),
        process_covariance=np.array([[0.0]]), observation_matrix=np.array([[1.0]]), observation_covariance=np.array([[1.0]]),
        initial_mean=np.array([3.0]), initial_covariance=np.array([[2.0]]),
    )
    np.testing.assert_allclose(result.state_mean, [[9.0]])
    np.testing.assert_allclose(result.state_covariance, [[[72.0]]])
