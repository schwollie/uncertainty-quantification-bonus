from typing import Callable

import chaospy as cp
import numpy as np
import numpy.typing as npt

Function = Callable[[npt.NDArray], npt.NDArray]


def compute_rmse(values: npt.NDArray) -> npt.NDArray:
    return np.std(values, ddof=1, axis=1) / np.sqrt(values.shape[1])


def monte_carlo(
    p: cp.Distribution,
    n_samples: int,
    f: Function,
    transform: Function | None = None,
    rule: str = "random",
    seed: float = 42,
) -> tuple[npt.NDArray, npt.NDArray]:
    # implement the Monte Carlo method.
    # Return the mean approximation and the corresponding RMSE. Make sure
    # the function works for both 1-dimensional and n-dimensional
    # distributions (see include_axis_dim parameter of
    # cp.Distribution.sample).
    # ====================================================================
    samples = p.sample(
        n_samples, rule=rule, seed=seed, include_axis_dim=True
    )
    if transform is not None:
        samples = transform(samples)

    values = np.atleast_2d(f(samples))
    mean = np.mean(values, axis=1)
    rmse = compute_rmse(values)
    # ====================================================================
    return mean, rmse


def control_variates(
    p: cp.Distribution,
    n_samples: int,
    f: Function,
    phi: Function,
    control_mean: float,
    seed: float = 42,
) -> npt.NDArray:
    # TODO: implement the control variates method that returns the mean
    # approximation. Make sure the function works for both 1-dimensional
    # and n-dimensional distributions.
    # ====================================================================
    samples = p.sample(
        n_samples, rule="random", seed=seed, include_axis_dim=True
    )
    values = np.atleast_2d(f(samples))

    control_values = np.asarray(phi(samples)).reshape(-1)
    centered_control = control_values - np.mean(control_values)
    control_variance = np.mean(centered_control**2)

    if control_variance <= 1e-15:
        coefficients = np.zeros(values.shape[0])
    else:
        centered_values = values - np.mean(values, axis=1, keepdims=True)
        covariance = np.mean(
            centered_values * centered_control[None, :], axis=1
        )
        coefficients = covariance / control_variance

    corrected = values - coefficients[:, None] * (
        control_values[None, :] - control_mean
    )
    mean = np.mean(corrected, axis=1)
    # ====================================================================
    return mean


def importance_sampling(
    p: cp.Distribution,
    q: cp.Distribution,
    n_samples: int,
    f: Function,
    seed: float = 42,
) -> npt.NDArray:
    # TODO: implement the importance sampling that returns the mean
    # approximation. Make sure the function works for both 1-dimensional
    # and n-dimensional distributions.
    # ====================================================================
    samples = q.sample(
        n_samples, rule="random", seed=seed, include_axis_dim=True
    )
    weights = np.asarray(p.pdf(samples) / q.pdf(samples)).reshape(-1)
    values = np.atleast_2d(f(samples))

    weighted_values = values * weights[None, :]
    mean = np.mean(weighted_values, axis=1)
    # ====================================================================
    return mean
