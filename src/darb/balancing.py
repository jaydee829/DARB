"""Dynamics-Aware Reward Balancing (DARB) math.

Ported from the dubins-waypoint reward_balancing module. Behavior is unchanged
except that a zero-range component raises instead of producing inf/NaN, and
`implied_priority` is new.
"""

from collections.abc import Iterable, Mapping

import numpy as np


def calculate_weights(
    f_space: Mapping[str, Iterable[float]],
    max_grads: Mapping[str, float],
    obs_keys: Iterable[str] | None = None,
    del_t: float = 1.0,
) -> dict[str, float]:
    """Calculates the DARB weights w_i = max|f_dot_i| * dt / (max f_i - min f_i).

    Args:
        f_space: Values (or bounds) of each reward component; only min and max are used.
        max_grads: Maximum gradient of each reward component.
        obs_keys: Keys to use. Defaults to all keys of `max_grads`.
        del_t: Environment time step.

    Returns:
        Max change per step normalized by the component's range, for each key.

    Raises:
        ValueError: If a component has zero range.
    """
    if obs_keys is None:
        obs_keys = list(max_grads.keys())
    w = {}
    for key in obs_keys:
        values = list(f_space[key])
        obs_range = max(values) - min(values)
        if obs_range == 0:
            raise ValueError(f"component {key!r} has zero range (constant under this policy); cannot compute weight")
        w[key] = max_grads[key] * del_t / obs_range
    return w


def calculate_c_gain(weights: Mapping[str, float]) -> dict[str, float]:
    """Calculates k_c, the controllability gain.

    Args:
        weights: Output of `calculate_weights`.

    Returns:
        Controllability gain for each key, bounded on [0, 1] and summing to 1.
    """
    w_sum = sum(weights.values())
    return {key: (1 - w / w_sum) / (len(weights) - 1) for key, w in weights.items()}


def calculate_gain(
    max_reward: float,
    k_c: Mapping[str, float],
    k_p: Mapping[str, float] | None = None,
) -> dict[str, float]:
    """Calculates the per-component reward gain k_i = K * k_p,i * k_c,i / sum(|k_p| * k_c).

    Args:
        max_reward: Maximum reward K for the episode.
        k_c: Controllability gain, bounded on [0, 1].
        k_p: Priority of each component. Defaults to equal priority.

    Returns:
        Gain for each key, summing to K when all priorities are non-negative.
    """
    if k_p is None:
        k_p = {key: 1.0 for key in k_c}
    sum_kc_kp = sum(c_gain * np.abs(k_p[key]) for key, c_gain in k_c.items())
    return {key: max_reward * k_p[key] * c_gain / sum_kc_kp for key, c_gain in k_c.items()}


def sigmoid_derivative(tolerance: float, power: int) -> float:
    """Maximum derivative of a polynomial (not exponential) sigmoid.

    Args:
        tolerance: Independent-variable value at which the sigmoid equals 0.5.
        power: Exponent controlling steepness; one of 2, 3, 4, 5.

    Returns:
        The maximum absolute derivative.

    Raises:
        ZeroDivisionError: If the denominator is close to zero.
        KeyError: If `power` is unsupported.
    """
    # Analytic argmax of |g'| is tol * ((p-1)/(p+1))**(1/p), tabulated for the supported powers.
    sigmoid_multiplier = {
        4: 0.88011,
        2: 0.57735,
        3: 0.79370,
        5: 0.92211,
    }
    x = sigmoid_multiplier[power] * tolerance
    num = power / tolerance * (np.abs(x) / tolerance) ** (-1 * (power + 1))
    den = ((np.abs(x) / tolerance) ** (-1 * power) + 1) ** 2
    if np.isclose(den, 0.0):
        raise ZeroDivisionError(f"denominator is approaching zero {den}")
    return float(np.abs(num / den))


def poly_derivative(tolerance: float, power: float) -> float:
    """Maximum derivative of 1 - (err/tol)**p on [0, tol].

    Args:
        tolerance: Value at which the polynomial evaluates to zero.
        power: Exponent of the polynomial.

    Returns:
        The maximum derivative, power / tolerance.
    """
    return power / tolerance


def implied_priority(
    k_gym: Mapping[str, float],
    k_c: Mapping[str, float],
    f_range: Mapping[str, float] | None = None,
) -> dict[str, float]:
    """Priorities implied by an environment's own reward weights, normalized to mean 1.

    Args:
        k_gym: The environment's default per-component reward weights.
        k_c: DARB controllability gains.
        f_range: Range of each component. If given, the weight is first scaled by it
            (the "corrected" form, since DARB gains act on range-normalized rewards).

    Returns:
        Ratio k_gym * range / k_c per key divided by the mean ratio.
    """
    ratio = {key: k_gym[key] * (f_range[key] if f_range else 1.0) / k_c[key] for key in k_gym}
    mean = sum(ratio.values()) / len(ratio)
    return {key: r / mean for key, r in ratio.items()}
