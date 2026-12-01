import gymnasium as gym
import numpy as np
import pytest
from gymnasium import spaces

from darb.components import ComponentRewardWrapper, ComponentSpec
from darb.probes.gradient import (
    ProbeData,
    collect,
    darb_from_probe,
    drop_sparse_event_steps,
    gradient_stats,
    load,
    running_max,
    save,
)


class _StubEnv(gym.Env):
    """Emits scripted component values and terminates after scripted step counts."""

    observation_space = spaces.Box(-1, 1, (1,))
    action_space = spaces.Box(-1, 1, (1,))

    def __init__(self, a, b, ends_after, truncate=False):
        self._a, self._b, self._ends, self._trunc = a, b, set(ends_after), truncate
        self._i = 0

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        return np.zeros(1, dtype=np.float32), {}

    def step(self, action):
        a, b = self._a[self._i], self._b[self._i]
        self._i += 1
        done = self._i in self._ends
        return (
            np.zeros(1, dtype=np.float32),
            float(a + b),
            done and not self._trunc,
            done and self._trunc,
            {
                "reward_a": a,
                "reward_b": b,
            },
        )


def stub_env(a, ends_after, b=None, truncate=False):
    b = [0.0] * len(a) if b is None else b
    specs = [ComponentSpec("a", "reward_a", 1.0, "dense"), ComponentSpec("b", "reward_b", 1.0, "dense")]
    return ComponentRewardWrapper(_StubEnv(a, b, ends_after, truncate), specs=specs)


@pytest.mark.parametrize("truncate", [False, True])
def test_reset_jump_not_counted(truncate):
    # a: 0,1,2 | reset | 100,101  -> per-episode |da| is 1; the 2->100 jump must be ignored
    data = collect(stub_env(a=[0, 1, 2, 100, 101], ends_after=[3], truncate=truncate), n_steps=5, seed=0)
    assert np.isnan(data.abs_df[0, 0]) and np.isnan(data.abs_df[3, 0])
    assert gradient_stats(data.abs_df[:, 0])["max"] == 1.0
    assert data.episode.tolist() == [0, 0, 0, 1, 1]


def test_stats_ordering_and_values():
    x = np.arange(1, 101, dtype=float)
    s = gradient_stats(x, half_life=10**9)
    assert s["max"] == 100.0 and s["p95"] <= s["p99"] <= s["max"]
    assert s["decayed_max"] == pytest.approx(100.0)


def test_decayed_max_forgets_old_spike():
    x = np.array([10.0] + [0.0] * 20)
    s = gradient_stats(x, half_life=2)
    assert s["max"] == 10.0
    assert s["decayed_max"] == pytest.approx(10.0 * 0.5**10)  # 20 steps = 10 half-lives


def test_stats_ignore_nan_and_all_nan_raises():
    assert gradient_stats(np.array([np.nan, 3.0, 1.0]))["max"] == 3.0
    with pytest.raises(ValueError):
        gradient_stats(np.array([np.nan, np.nan]))


def test_running_max_ignores_nan():
    out = running_max(np.array([np.nan, 1.0, 0.5, 3.0]))
    assert np.isnan(out[0]) and out[1:].tolist() == [1.0, 1.0, 3.0]


def _probe(a, b):
    f = np.column_stack([a, b]).astype(float)
    abs_df = np.vstack([np.full((1, 2), np.nan), np.abs(np.diff(f, axis=0))])
    return ProbeData(["a", "b"], f=f, abs_df=abs_df, episode=np.zeros(len(f), dtype=int), dt=1.0)


def test_darb_from_probe_matches_hand_computation():
    # a: steps of 1 over range 10 -> w=0.1 ; b: steps of 1 over range 2 -> w=0.5
    data = _probe(np.arange(11), [0, 1, 2, 1, 0, 1, 2, 1, 0, 1, 2])
    out = darb_from_probe(data, ["a", "b"])
    assert out["w"] == pytest.approx({"a": 0.1, "b": 0.5})
    assert out["range"] == pytest.approx({"a": 10.0, "b": 2.0})
    assert out["k_c"] == pytest.approx({"a": 0.5 / 0.6, "b": 0.1 / 0.6})
    assert sum(out["k"].values()) == pytest.approx(1.0)


def test_darb_from_probe_priority_and_max_reward():
    data = _probe(np.arange(11), [0, 1, 2, 1, 0, 1, 2, 1, 0, 1, 2])
    out = darb_from_probe(data, ["a", "b"], k_p={"a": 1.0, "b": 1.0}, max_reward=5.0)
    assert sum(out["k"].values()) == pytest.approx(5.0)


def test_flat_component_raises():
    data = _probe(np.arange(5), np.ones(5))
    with pytest.raises(ValueError, match="b"):
        darb_from_probe(data, ["a", "b"])


def test_single_component_raises_instead_of_nan():
    data = _probe(np.arange(5), np.arange(5))
    with pytest.raises(ValueError, match="at least 2"):
        darb_from_probe(data, ["a"])


def test_all_zero_weights_raises_instead_of_nan():
    # f varies but never moves within an episode (every step is an episode of length 1).
    f = np.array([[0.0, 0.0], [1.0, 2.0], [2.0, 4.0]])
    abs_df = np.zeros_like(f)
    data = ProbeData(["a", "b"], f, abs_df, np.arange(3), 1.0)
    with pytest.raises(ValueError, match="zero"):
        darb_from_probe(data, ["a", "b"])


def test_save_load_roundtrip(tmp_path):
    data = _probe(np.arange(5), [0, 1, 0, 1, 0])
    save(data, tmp_path / "p.npz")
    got = load(tmp_path / "p.npz")
    assert got.names == data.names and got.dt == data.dt
    np.testing.assert_array_equal(got.f, data.f)
    np.testing.assert_array_equal(got.abs_df, data.abs_df)
    np.testing.assert_array_equal(got.episode, data.episode)


def test_custom_policy_is_used():
    seen = []
    collect(stub_env(a=list(range(6)), ends_after=[]), 3, seed=0, policy=lambda obs: (seen.append(obs), np.zeros(1))[1])
    assert len(seen) == 3


@pytest.mark.parametrize("env_id", ["Hopper-v5", "highway-fast-v0"])
def test_random_probes_reproducible_for_same_seed(env_id):
    # highway-env replaces env.action_space on every reset, so seeding it once would not make the stream reproducible.
    from darb.training import component_env, make_env

    kwargs = {"config": {"normalize_reward": False}} if env_id.startswith("highway") else {}
    runs = [collect(component_env(make_env(env_id, **kwargs)), 60, seed=3) for _ in range(2)]
    np.testing.assert_array_equal(runs[0].f, runs[1].f)
    other = collect(component_env(make_env(env_id, **kwargs)), 60, seed=4)
    assert not np.array_equal(runs[0].f, other.f)


def test_collect_real_hopper_shapes():
    data = collect(ComponentRewardWrapper(gym.make("Hopper-v5")), n_steps=300, seed=1)
    assert data.f.shape == (300, len(data.names)) and data.dt == pytest.approx(0.008)
    assert data.abs_df.shape == data.f.shape
    assert data.episode.max() >= 1  # random hopper falls within 300 steps


def test_darb_from_probe_honours_half_life():
    # |da| = 4 at step 1 then 0 for 20 steps; |db| = 1 throughout. With half_life 10 the spike decays to 1.
    a = np.array([0.0, 4.0] + [4.0] * 20)
    b = np.arange(22, dtype=float) % 2
    data = ProbeData(
        ["a", "b"],
        np.c_[a, b],
        np.c_[np.r_[np.nan, np.abs(np.diff(a))], np.r_[np.nan, np.abs(np.diff(b))]],
        np.zeros(22, dtype=int),
        1.0,
    )
    out = darb_from_probe(data, ["a", "b"], stat="decayed_max", half_life=10)
    assert out["w"]["a"] == pytest.approx(4.0 * 0.5**2 / 4.0)


def test_declared_bounds_override_observed_range():
    # observed: a range 10, b range 2 (w 0.1, 0.5). Declared b bounds (-3, 1) -> range 4 -> w_b = 1/4.
    data = _probe(np.arange(11), [0, 1, 2, 1, 0, 1, 2, 1, 0, 1, 2])
    out = darb_from_probe(data, ["a", "b"], bounds={"b": (-3.0, 1.0)})
    assert out["range"] == pytest.approx({"a": 10.0, "b": 4.0})
    assert out["range_source"] == {"a": "observed", "b": "analytic"}
    assert out["w"] == pytest.approx({"a": 0.1, "b": 0.25})
    assert out["k_c"] == pytest.approx({"a": 0.25 / 0.35, "b": 0.1 / 0.35})


def _event_probe(sparse, episode=None):
    # a jumps by 8 on the last step, where the sparse term s fires; b changes by 1 every step.
    a = np.array([0.0, 1.0, 1.5, 2.0, 10.0])
    b = np.array([0.0, 1.0, 0.0, 1.0, 0.0])
    f = np.c_[a, b, np.asarray(sparse, dtype=float)]
    abs_df = np.vstack([np.full(3, np.nan), np.abs(np.diff(f, axis=0))])
    ep = np.zeros(5, dtype=int) if episode is None else np.asarray(episode)
    abs_df[1:][ep[1:] != ep[:-1]] = np.nan
    return ProbeData(["a", "b", "s"], f, abs_df, ep, 1.0)


def test_exclude_sparse_event_steps_changes_weights_by_hand():
    data = _event_probe([0, 0, 0, 0, 1])
    # Ranges are 10 and 1 either way (the full trace's range, not the thinned one).
    full = darb_from_probe(data, ["a", "b"])
    assert full["w"] == pytest.approx({"a": 0.8, "b": 1.0})
    kept = darb_from_probe(drop_sparse_event_steps(data, ["s"]), ["a", "b"])
    # step 4 (the sparse event) is dropped: max|da| = 1 -> 0.1; b still changes by 1 elsewhere.
    assert kept["w"] == pytest.approx({"a": 0.1, "b": 1.0})
    assert kept["range"] == full["range"]
    assert kept["k_c"]["a"] == pytest.approx(1 / 1.1) and full["k_c"]["a"] == pytest.approx(1 / 1.8)


def test_sparse_event_is_a_change_not_a_nonzero_value():
    # Hopper-like survive: 1 while alive, 0 on the terminal step. Alive steps (constant 1) are not events.
    data = _event_probe([1, 1, 1, 1, 0])
    kept = drop_sparse_event_steps(data, ["s"])
    assert np.isnan(kept.abs_df[4]).all()
    assert not np.isnan(kept.abs_df[1:4, :2]).any()
    np.testing.assert_array_equal(data.f, kept.f)  # f itself is untouched


def test_event_across_episode_boundary_is_not_an_event():
    data = _event_probe([0, 0, 0, 1, 1], episode=[0, 0, 0, 1, 1])
    kept = drop_sparse_event_steps(data, ["s"])
    # step 3 starts episode 1 (abs_df already NaN); step 4 has no sparse change.
    np.testing.assert_array_equal(kept.abs_df, data.abs_df)


def test_no_sparse_names_returns_identical_trace():
    data = _event_probe([0, 0, 0, 0, 1])
    np.testing.assert_array_equal(drop_sparse_event_steps(data, []).abs_df, data.abs_df)
