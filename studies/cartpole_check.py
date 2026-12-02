"""Regenerates the numbers in docs/cartpole_check.md (analytic and empirical cartpole DARB check).

Run with ``uv run python studies/cartpole_check.py``. Takes well under a minute on one CPU.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import gymnasium as gym
import numpy as np

from darb.adapters.cartpole import CartpoleDarbRewards
from darb.balancing import calculate_c_gain, sigmoid_derivative
from darb.components import ComponentRewardWrapper
from darb.probes.gradient import collect, darb_from_probe, gradient_stats

ANGLE_MAX = np.radians(45)
X_MAX = 3.0
POS_TOL = 0.5
DT = 0.02
SEEDS = range(5)
N_STEPS = 50_000


class ObsRecorder(gym.Wrapper):
    """Keeps every post-step observation, including terminal ones the policy never sees."""

    def __init__(self, env: gym.Env) -> None:
        super().__init__(env)
        self.obs: list[np.ndarray] = []

    def step(self, action: Any) -> tuple[Any, Any, bool, bool, dict[str, Any]]:
        out = self.env.step(action)
        self.obs.append(np.asarray(out[0], dtype=float))
        return out


def bang_bang(obs: np.ndarray) -> np.ndarray:
    """Pushes toward the pole's lean: right (action 1) when theta > 0."""
    return np.asarray(int(obs[2] > 0))


def kc2(w_a: float, w_p: float) -> tuple[float, float]:
    k = calculate_c_gain({"angle": w_a, "position": w_p})
    return k["angle"], k["position"]


def _cartpole_step(s: np.ndarray, force: float, g: float) -> np.ndarray:
    """One Euler step of the Gymnasium/reference cartpole equations (m_c 1, m_p 0.1, half-length 0.5)."""
    x, xd, th, thd = s
    m_t, m_p, half = 1.1, 0.1, 0.5
    temp = (force + m_p * half * thd**2 * np.sin(th)) / m_t
    th_acc = (g * np.sin(th) - np.cos(th) * temp) / (half * (4 / 3 - m_p * np.cos(th) ** 2 / m_t))
    x_acc = temp - m_p * half * th_acc * np.cos(th) / m_t
    return np.array([x + DT * xd, xd + DT * x_acc, th + DT * thd, thd + DT * th_acc])


def constant_push(theta0: float, force: float, theta_max: float, g: float = 9.81) -> tuple[float, float]:
    """Max |theta_dot| and |x_dot| from rest until |theta| reaches ``theta_max`` under a constant force."""
    s = np.array([0.0, 0.0, theta0, 0.0])
    m_thd = m_xd = 0.0
    while abs(s[2]) < theta_max:
        s = _cartpole_step(s, force, g)
        m_thd, m_xd = max(m_thd, abs(s[3])), max(m_xd, abs(s[1]))
    return m_thd, m_xd


def analytic() -> None:
    print("## Analytic")
    for g in (9.8, 9.81, 9.82):
        for deg in (30, 45):
            th = np.radians(deg)
            fixed = np.sqrt(3 * g / (2 * 0.5) * (1 - np.cos(th)))
            free = np.sqrt(2 * g * (1 - np.cos(th)) / (0.5 * (4 / 3 - (0.1 / 1.1) * np.cos(th) ** 2)))
            print(f"g={g} theta={deg}deg  fixed-pivot fall {fixed:.4f}  free-cart fall {free:.4f}")
    for deg in (12, 30, 45):
        for theta0, force in ((0.0, 10.0), (0.05, 10.0), (0.05, -10.0)):
            m_thd, m_xd = constant_push(theta0, force, np.radians(deg))
            print(
                f"constant push F={force:+.0f} N from theta0={theta0} to {deg}deg: max|thd| {m_thd:.3f} max|xd| {m_xd:.3f}"
            )
    sd = sigmoid_derivative(POS_TOL, 2)
    print(f"sigmoid_derivative(0.5, 2) = {sd:.6f}")
    s_range = {"angle": 2 * ANGLE_MAX, "position": 2 * X_MAX}
    w_a, w_p = 2.93 * DT / s_range["angle"], 1.97 * sd * DT / s_range["position"]
    print(f"reference script (state range, angle df/ds omitted): w=({w_a:.6f}, {w_p:.6f}) k_c={kc2(w_a, w_p)}")
    w_a2 = 0.5 * 2.93 * DT / s_range["angle"]
    print(f"GradBalancedReward calc_df_ds path (angle df/ds 0.5): w=({w_a2:.6f}, {w_p:.6f}) k_c={kc2(w_a2, w_p)}")
    w_nd = (2.93 * DT / s_range["angle"], 1.97 * DT / s_range["position"])
    print(f"reference script no_dfds=True: w=({w_nd[0]:.6f}, {w_nd[1]:.6f}) k_c={kc2(*w_nd)}")
    f_range_a = 1 - 0.5 * (np.cos(ANGLE_MAX) + 1)
    f_range_p = 1 - 1 / (1 + (X_MAX / POS_TOL) ** 2)
    for label, slope in (("0.5*sin(45deg) at the bound", 0.5 * np.sin(ANGLE_MAX)), ("0.5 global", 0.5)):
        we_a = slope * 2.93 * DT / f_range_a
        we_p = sd * 1.97 * DT / f_range_p
        print(
            f"Eq.15 reward range, angle slope {label}: f_range=({f_range_a:.4f}, {f_range_p:.4f}) "
            f"w=({we_a:.4f}, {we_p:.4f}) k_c={kc2(we_a, we_p)}"
        )


def empirical(policy_name: str, policy: Callable[[np.ndarray], np.ndarray] | None) -> None:
    rows = []
    for seed in SEEDS:
        rec = ObsRecorder(CartpoleDarbRewards(gym.make("CartPole-v1"), ANGLE_MAX, X_MAX, POS_TOL))
        env = ComponentRewardWrapper(rec)
        data = collect(env, N_STEPS, seed=seed, policy=policy)
        obs = np.array(rec.obs)
        thd = gradient_stats(np.abs(obs[:, 3]))
        xd = gradient_stats(np.abs(obs[:, 1]))
        eq15 = darb_from_probe(data, ["angle", "position"], stat="max")
        # The reference's state-range convention with this run's measured rates.
        sd = sigmoid_derivative(POS_TOL, 2)
        wr_a, wr_p = thd["max"] * DT / (2 * ANGLE_MAX), xd["max"] * sd * DT / (2 * X_MAX)
        # The last episode is cut off by N_STEPS, not by the env.
        ep_len = np.bincount(data.episode)[:-1]
        rows.append(
            (
                seed,
                thd["max"],
                thd["p99"],
                xd["max"],
                xd["p99"],
                float(np.abs(obs[:, 2]).max()),
                float(np.abs(obs[:, 0]).max()),
                eq15["range"]["angle"],
                eq15["range"]["position"],
                eq15["k_c"]["angle"],
                kc2(wr_a, wr_p)[0],
                kc2(0.5 * wr_a, wr_p)[0],
                float(ep_len.mean()),
                float(ep_len.max()),
            )
        )
    head = "seed max|thd| p99|thd| max|xd| p99|xd| max|th| max|x| rng_fa rng_fp kc_a(Eq15) kc_a(ref) kc_a(ref,0.5) mean_ep max_ep"
    # max_ep < 500 means Gymnasium's TimeLimit never truncated an episode, so it cannot affect these numbers.
    print(f"\n## {policy_name} (CartPole-v1 default TimeLimit 500)")
    print(head)
    for r in rows:
        print(f"{r[0]} " + " ".join(f"{v:.4f}" for v in r[1:]))
    arr = np.array([r[1:] for r in rows])
    print("mean " + " ".join(f"{v:.4f}" for v in arr.mean(axis=0)))
    print("min  " + " ".join(f"{v:.4f}" for v in arr.min(axis=0)))
    print("max  " + " ".join(f"{v:.4f}" for v in arr.max(axis=0)))


def main() -> None:
    analytic()
    empirical("random", None)
    empirical("bang-bang (push toward lean)", bang_bang)


if __name__ == "__main__":
    main()
