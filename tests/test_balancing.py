"""Unit tests for the DARB reward-balancing math (audit item TST-1).

Pins `sigmoid_derivative`/`poly_derivative` against numeric differentiation,
the `calculate_weights`/`calculate_c_gain`/`calculate_gain` invariants, and the
dissertation's worked example (section 3.4.2, Eq. 20: k_psi = 291.57, k_d = 68.43)
as the oracle for Eqs. 13-14.

Provenance note on the worked example's weights (Eq. 20b/20c):
  * w_psi = 0.014 matches max|f_dot| * dt / range(psi) = 0.5*(pi/18)/(2*pi) -- i.e.
    normalization by the STATE range (the convention `calculate_weights` uses when
    fed `s_limit`, as `GradBalancedReward` does), not by the reward range
    (max(f)-min(f) = 1) that Eq. 15 prescribes (which would give 0.0873).
  * w_d = 0.118 does not follow from Eqs. 15/17 as published: with correct math,
    reward-range normalization gives 5.196 and state-range normalization over
    d in [0, 10000] gives 5.2e-4. It IS reproduced (0.11836) by the 2022 script
    that produced the example (dubins-waypoint commit 58306376): state range,
    p = 4, and a buggy sigmoid_derivative (docs/theory_check.md, item 2).
  * The downstream chain w -> k_c -> k (Eqs. 13-14) is exactly consistent with the
    printed values and with this module's implementation, so those tests are exact.
  The w_d discrepancy is a dissertation-provenance question, not (necessarily) a
  code bug; it is tracked with the Phase 4 balancer items (RWD-4/RWD-6).
"""

from typing import ClassVar

import numpy as np
import pytest

from darb import balancing as rb


def _numeric_max_abs_slope(f, x):
    """Max |df/dx| of ``f`` evaluated on grid ``x`` via central differences."""
    return np.max(np.abs(np.gradient(f(x), x)))


class TestSigmoidDerivative:
    """max |d/dx| of the polynomial sigmoid g(x) = 1 - 1/((x/tol)^-p + 1)."""

    @pytest.mark.parametrize("power", [2, 3, 4, 5])
    @pytest.mark.parametrize("tolerance", [0.5, 5.0, 50.0])
    def test_matches_numeric_differentiation(self, tolerance, power):
        def sigmoid(x):
            return 1.0 - 1.0 / ((x / tolerance) ** (-power) + 1.0)

        x = np.linspace(tolerance * 1e-4, tolerance * 20.0, 800_001)
        numeric = _numeric_max_abs_slope(sigmoid, x)
        assert rb.sigmoid_derivative(tolerance, power) == pytest.approx(numeric, rel=1e-4)

    @pytest.mark.parametrize("power", [2, 3, 4, 5])
    def test_argmax_multiplier_is_analytic(self, power):
        # The hardcoded sigmoid_multiplier table is the analytic argmax of |g'|:
        # x* = tol * ((p-1)/(p+1))^(1/p)
        analytic = ((power - 1) / (power + 1)) ** (1.0 / power)
        table = {4: 0.88011, 2: 0.57735, 3: 0.79370, 5: 0.92211}
        assert table[power] == pytest.approx(analytic, abs=5e-6)

    @pytest.mark.parametrize("power", [2, 3, 4, 5])
    def test_scales_inversely_with_tolerance(self, power):
        base = rb.sigmoid_derivative(1.0, power)
        for tol in (0.25, 2.0, 137.0):
            assert rb.sigmoid_derivative(tol, power) == pytest.approx(base / tol, rel=1e-12)

    def test_unsupported_power_raises(self):
        # Only the powers in the sigmoid_multiplier table are supported.
        with pytest.raises(KeyError):
            rb.sigmoid_derivative(50.0, 7)


class TestPolyDerivative:
    """max |d/dx| of the decayed reward f(err) = 1 - (err/tol)^p on [0, tol]."""

    @pytest.mark.parametrize("power", [1.0, 2.0, 3.0, 4.5])
    @pytest.mark.parametrize("tolerance", [0.5, 50.0])
    def test_matches_numeric_differentiation(self, tolerance, power):
        # DecayedTargetValueReward: rew = 1 - (error/tolerance)^exponent
        # (dubins_waypoint/core/rewards/common_rewards.py). For p >= 1 the max
        # slope on [0, tol] is at error = tol and equals p/tol.
        def decayed(err):
            return 1.0 - (err / tolerance) ** power

        err = np.linspace(0.0, tolerance, 400_001)
        numeric = _numeric_max_abs_slope(decayed, err)
        assert rb.poly_derivative(tolerance, power) == pytest.approx(numeric, rel=1e-4)

    def test_formula(self):
        assert rb.poly_derivative(50.0, 2.0) == pytest.approx(0.04)
        assert rb.poly_derivative(0.5, 3.0) == pytest.approx(6.0)


class TestCalculateWeights:
    def test_formula(self):
        f_space = {"a": [0.0, 10.0], "b": [-2.0, 2.0]}
        max_grads = {"a": 5.0, "b": 1.0}
        w = rb.calculate_weights(f_space, max_grads, del_t=0.5)
        assert w["a"] == pytest.approx(5.0 * 0.5 / 10.0)
        assert w["b"] == pytest.approx(1.0 * 0.5 / 4.0)

    def test_default_keys_come_from_max_grads(self):
        f_space = {"a": [0.0, 1.0], "b": [0.0, 1.0], "unused": [0.0, 1.0]}
        max_grads = {"a": 1.0, "b": 2.0}
        assert set(rb.calculate_weights(f_space, max_grads)) == {"a", "b"}

    def test_obs_keys_selects_subset(self):
        f_space = {"a": [0.0, 1.0], "b": [0.0, 1.0]}
        max_grads = {"a": 1.0, "b": 2.0}
        assert set(rb.calculate_weights(f_space, max_grads, obs_keys=["b"])) == {"b"}

    def test_linear_in_del_t(self):
        f_space = {"a": [0.0, 3.0]}
        max_grads = {"a": 2.0}
        w1 = rb.calculate_weights(f_space, max_grads, del_t=1.0)["a"]
        w2 = rb.calculate_weights(f_space, max_grads, del_t=2.0)["a"]
        assert w2 == pytest.approx(2.0 * w1)


class TestCalculateCGain:
    @pytest.mark.parametrize("n", [2, 3, 5, 10])
    def test_sums_to_one(self, n):
        rng = np.random.default_rng(42)
        weights = {f"r{i}": float(w) for i, w in enumerate(rng.uniform(0.01, 5.0, n))}
        k_c = rb.calculate_c_gain(weights)
        assert sum(k_c.values()) == pytest.approx(1.0)
        assert all(0.0 <= v <= 1.0 for v in k_c.values())

    @pytest.mark.parametrize("n", [2, 3, 7])
    def test_equal_weights_give_equal_shares(self, n):
        weights = {f"r{i}": 1.7 for i in range(n)}
        k_c = rb.calculate_c_gain(weights)
        for v in k_c.values():
            assert v == pytest.approx(1.0 / n)

    def test_smaller_weight_gets_larger_gain(self):
        # DARB weights less-controllable (smaller w) rewards more highly.
        k_c = rb.calculate_c_gain({"slow": 0.01, "mid": 0.1, "fast": 1.0})
        assert k_c["slow"] > k_c["mid"] > k_c["fast"]

    def test_two_component_identity(self):
        # For n=2, k_c_i = w_j / (w_i + w_j).
        w_a, w_b = 0.3, 0.9
        k_c = rb.calculate_c_gain({"a": w_a, "b": w_b})
        assert k_c["a"] == pytest.approx(w_b / (w_a + w_b))
        assert k_c["b"] == pytest.approx(w_a / (w_a + w_b))

    def test_single_component_raises(self):
        # Current contract: n=1 divides by (n-1)=0. A single wrapped reward
        # needs no balancing; the balancer requires at least two components.
        with pytest.raises(ZeroDivisionError):
            rb.calculate_c_gain({"only": 1.0})


class TestCalculateGain:
    K_C: ClassVar[dict[str, float]] = {"a": 0.6, "b": 0.3, "c": 0.1}

    @pytest.mark.parametrize("k_p", [None, {"a": 1.0, "b": 1.0, "c": 1.0}, {"a": 2.0, "b": 0.5, "c": 1.25}])
    def test_sums_to_max_reward(self, k_p):
        gain = rb.calculate_gain(360.0, self.K_C, k_p)
        assert sum(gain.values()) == pytest.approx(360.0)

    def test_default_priority_is_one(self):
        explicit = rb.calculate_gain(10.0, self.K_C, {k: 1.0 for k in self.K_C})
        default = rb.calculate_gain(10.0, self.K_C)
        assert default == pytest.approx(explicit)

    def test_proportional_to_priority_times_c_gain(self):
        k_p = {"a": 2.0, "b": 1.0, "c": 0.5}
        gain = rb.calculate_gain(100.0, self.K_C, k_p)
        assert gain["a"] / gain["b"] == pytest.approx((k_p["a"] * self.K_C["a"]) / (k_p["b"] * self.K_C["b"]))

    def test_negative_priority_breaks_sum_to_k(self):
        # Documents current behavior: the normalizer uses |k_p| but the numerator
        # keeps the sign (reward_balancing.py:91-93), so with any negative
        # priority sum(k) < K. The shipped configs comment out a negative
        # max_dist priority; if that is ever re-enabled this property matters.
        k_p = {"a": 1.0, "b": 1.0, "c": -0.5}
        gain = rb.calculate_gain(100.0, self.K_C, k_p)
        norm = sum(abs(k_p[k]) * kc for k, kc in self.K_C.items())
        for key in self.K_C:
            assert gain[key] == pytest.approx(100.0 * k_p[key] * self.K_C[key] / norm)
        assert sum(gain.values()) < 100.0


class TestDissertationWorkedExample:
    """Oracle: dissertation section 3.4.2, Eq. 16-20 (see module docstring)."""

    PSI_DOT_MAX = np.pi / 18.0  # rad/s, maximum turn rate (Eq. 18 context)
    V_MAX = 400.0  # ft/s, maximum velocity
    D_TOL = 50.0  # ft, distance tolerance (Eq. 17)
    K = 360.0  # Eq. 20a
    # printed intermediate/final values (Eq. 20b/20c)
    W_PRINTED: ClassVar[dict[str, float]] = {"heading": 0.014, "distance": 0.118}
    K_C_PRINTED: ClassVar[dict[str, float]] = {"heading": 0.895, "distance": 0.105}
    K_P: ClassVar[dict[str, float]] = {"heading": 1.0, "distance": 2.0}
    K_PRINTED: ClassVar[dict[str, float]] = {"heading": 291.57, "distance": 68.43}

    def test_heading_weight_from_dynamics(self):
        # f = 0.5(cos(psi) + 1): max|f_dot| = 0.5 * psi_dot_max at psi = pi/2.
        max_f_dot = 0.5 * self.PSI_DOT_MAX
        w = rb.calculate_weights({"heading": [-np.pi, np.pi]}, {"heading": max_f_dot}, del_t=1.0)["heading"]
        assert w == pytest.approx(1.0 / 72.0)  # 0.0138889
        assert round(w, 3) == self.W_PRINTED["heading"]

    def test_distance_gradient_from_dynamics(self):
        # g: sigmoid with p=2, d_tol=50 ft. The dissertation reads the argmax
        # off the curve as d = 28.9 ft; analytically it is d_tol/sqrt(3).
        assert 0.57735 * self.D_TOL == pytest.approx(28.87, abs=0.01)
        max_dg_dd = rb.sigmoid_derivative(self.D_TOL, 2)
        assert max_dg_dd == pytest.approx(0.012990, abs=1e-6)
        # max|g_dot| = max|dg/dd| * V_max (Eq. 19 at d = 28.9, d_dot = 400 ft/s)
        assert max_dg_dd * self.V_MAX == pytest.approx(5.196, abs=1e-3)

    def test_c_gain_from_printed_weights(self):
        k_c = rb.calculate_c_gain(self.W_PRINTED)
        assert k_c["heading"] == pytest.approx(self.K_C_PRINTED["heading"], abs=2e-3)
        assert k_c["distance"] == pytest.approx(self.K_C_PRINTED["distance"], abs=2e-3)
        assert sum(k_c.values()) == pytest.approx(1.0)

    def test_gain_from_printed_c_gains(self):
        # THE oracle for Eq. 13: K=360, priority distance:heading = 2:1.
        gain = rb.calculate_gain(self.K, self.K_C_PRINTED, self.K_P)
        assert gain["heading"] == pytest.approx(self.K_PRINTED["heading"], abs=0.02)
        assert gain["distance"] == pytest.approx(self.K_PRINTED["distance"], abs=0.02)
        assert sum(gain.values()) == pytest.approx(self.K)

    def test_full_chain_from_printed_weights(self):
        # w -> k_c -> k. Tolerance is limited by the 3-decimal rounding of the
        # printed w values, which propagates to ~0.7 in the final gains.
        k_c = rb.calculate_c_gain(self.W_PRINTED)
        gain = rb.calculate_gain(self.K, k_c, self.K_P)
        assert gain["heading"] == pytest.approx(self.K_PRINTED["heading"], abs=0.7)
        assert gain["distance"] == pytest.approx(self.K_PRINTED["distance"], abs=0.7)
        assert sum(gain.values()) == pytest.approx(self.K)


def test_zero_range_raises_naming_component():
    with pytest.raises(ValueError, match="flat"):
        rb.calculate_weights({"flat": [1.0, 1.0]}, {"flat": 0.3})


def test_implied_priority_darb_equivalent_is_all_ones():
    k_c = {"a": 0.7, "b": 0.3}
    # k_gym proportional to k_c / range -> designer priority was uniform
    rng = {"a": 2.0, "b": 0.5}
    k_gym = {k: k_c[k] / rng[k] for k in k_c}
    ip = rb.implied_priority(k_gym, k_c, rng)
    assert ip == pytest.approx({"a": 1.0, "b": 1.0})


def test_implied_priority_uncorrected_and_mean_one():
    ip = rb.implied_priority({"a": 1.0, "b": 1e-3}, {"a": 0.5, "b": 0.5})
    assert ip["a"] / ip["b"] == pytest.approx(1000.0)
    assert sum(ip.values()) / 2 == pytest.approx(1.0)
