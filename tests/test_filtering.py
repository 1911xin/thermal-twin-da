import numpy as np

from thermal_twin_da.filtering import linear_kalman_filter


def test_missing_observation_uses_prediction_only() -> None:
    result = linear_kalman_filter(
        observations=np.array([[np.nan]]), transition=np.array([[2.0]]), offsets=np.array([[1.0]]),
        process_covariance=np.array([[0.0]]), observation_matrix=np.array([[1.0]]), observation_covariance=np.array([[1.0]]),
        initial_mean=np.array([3.0]), initial_covariance=np.array([[2.0]]),
    )
    np.testing.assert_allclose(result.state_mean, [[7.0]])
    np.testing.assert_allclose(result.state_covariance, [[[8.0]]])
    assert np.isnan(result.innovation[0, 0])
