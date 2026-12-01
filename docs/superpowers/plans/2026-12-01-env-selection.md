# Stage 1 Environment-Selection Study Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the reusable DARB package pieces (balancing math, component-reward wrappers, empirical gradient probe, SB3 training helpers) and use them in a re-runnable study that picks the environment family for DARB research.

**Architecture:** A `src/darb/` package holds tested, reusable code: math, wrappers, per-family adapters, probes, training, provenance. `studies/env_selection/` holds one config-driven runner (`run.py`) that consumes the package, plus a desk screen, a report, and committed result tables with provenance sidecars. Raw rollouts and checkpoints are gitignored and can be regenerated from the config, the seeds and `uv.lock`.

**Tech Stack:** Python 3.12, uv, Gymnasium (MuJoCo v5 envs), MuJoCo, Stable-Baselines3 (PPO) + PyTorch (CPU), numpy, pandas, PyYAML, matplotlib, pytest, ruff, ty.

**Spec:** `docs/superpowers/specs/2026-12-01-env-selection-design.md`

## Global Constraints

- uv-managed (`uv add`, `uv run`); Python pinned to 3.12; pytest; ruff (line length 120); `ty`; type hints on all signatures; Google-style docstrings on public API. Comments explain why, not what.
- No CoRL dependency. Do not use or copy from `/mnt/c/dev/DARB/dubins-rl`. Reusing `/mnt/c/dev/DARB/dubins-waypoint` code is allowed (Distribution A). Drop its stale AFRL headers.
- DARB weight: `w_i = max|ḟ_i|·Δt / (max f_i − min f_i)` (Eq. 15). Over one env step, `max|ḟ_i|·Δt = max|Δf_i|`.
- `k_c,i = (1 − w_i/Σw)/(n−1)`; `k_i = K·k_p,i·k_c,i / Σ(|k_p|·k_c)`.
- Sparse terms are never mixed with dense terms. A lone sparse term (MuJoCo `reward_survive`) is excluded from balancing. Two or more sparse terms are balanced among themselves only if their max gradients can be meaningfully defined; otherwise record why.
- Control-cost terms are measured as-is (no special handling).
- Implied priority: corrected `k_gym,i·range(f_i)/k_c,i` and uncorrected `k_gym,i/k_c,i`, each normalized to mean 1. Always report both.
- P4 arms: (1) default `k_gym`; (2) all dense weights overwritten to 1.0; (3) DARB with `k_p = 1`. Excluded sparse terms keep their default weight in every arm. `VecNormalize` is applied identically in all arms. The yardstick is the env's default-weighted return.
- DARB arm scale (implementer's call, recorded): DARB gains apply to range-normalized `f`, so the raw weight is `k_i / range(f_i)`, with `K = Σ_dense k_gym,i·range(f_i)`. This keeps the default's total dense magnitude.
- No fixed `k_c`-spread threshold. Report `max k_c / min k_c` with bootstrap CIs across seeds.
- **Code review before compute (user rule):** no training or experiment run beyond a smoke test until the review gate (Task 9) passes.
- **Report theory discrepancies to the user. Do not silently fix them.** The user must acknowledge the Task 2 and Task 5 findings before Task 10 runs.
- Compute budget: about 4 hours total for Task 10 on this machine (8 CPUs, 7 GB RAM, CPU training).
- Dependencies to add: gymnasium[mujoco], stable-baselines3, torch (CPU), numpy, pandas, pyyaml, matplotlib; dev: pytest, ruff, ty. Finalist packages are added in Task 7, as the desk screen chooses them.

## Review Focus

1. **Δf across an episode reset.** It must never be counted. A reset jump would dominate the max and corrupt every weight. Pinned in Task 4.
2. **Non-default env weights.** An env built with, e.g., `ctrl_cost_weight=0.5` must be decomposed using its *actual* weights, not hard-coded defaults. Pinned in Task 3.
3. **Degenerate range.** A component that is constant under a policy (range 0) must raise a clear error naming the component, not produce inf/NaN weights. Pinned in Task 1 and Task 4.
4. **VecNormalize leaking into the yardstick.** Evaluation must report raw default-weighted return, not normalized or reweighted reward. Pinned in Task 8.
5. **Reweighting must not touch excluded sparse terms.** `reward_survive` stays at its default weight under every arm. Pinned in Task 3.

---

### Task 1: Project scaffold and DARB balancing math

**Files:**
- Create: `pyproject.toml`, `.python-version`, `.gitignore`, `src/darb/__init__.py`, `src/darb/balancing.py`
- Test: `tests/test_balancing.py`

**Interfaces:**
- Produces (in `darb.balancing`): `calculate_weights(f_space: Mapping[str, Iterable[float]], max_grads: Mapping[str, float], obs_keys: Iterable[str] | None = None, del_t: float = 1.0) -> dict[str, float]`; `calculate_c_gain(weights: Mapping[str, float]) -> dict[str, float]`; `calculate_gain(max_reward: float, k_c: Mapping[str, float], k_p: Mapping[str, float] | None = None) -> dict[str, float]`; `sigmoid_derivative(tolerance: float, power: int) -> float`; `poly_derivative(tolerance: float, power: float) -> float`; `implied_priority(k_gym: Mapping[str, float], k_c: Mapping[str, float], f_range: Mapping[str, float] | None = None) -> dict[str, float]`.

- [ ] **Step 1: Install uv if missing, then scaffold.** If `uv --version` fails, stop and ask the user to run `! curl -LsSf https://astral.sh/uv/install.sh | sh`. Then run `uv init --lib --name darb --python 3.12`; `uv add numpy pandas pyyaml matplotlib "gymnasium[mujoco]" stable-baselines3`; and `uv add torch --index https://download.pytorch.org/whl/cpu` (CPU wheel, to keep it small). Then `uv add --dev pytest ruff ty`. In `pyproject.toml`, set ruff `line-length = 120` and pytest `markers = ["slow: excluded by default"]` with `addopts = "-m 'not slow'"`. `.gitignore` covers `.venv/`, `studies/*/data/` and `__pycache__/`.
- [ ] **Step 2: Port the tests.** Copy `/mnt/c/dev/DARB/dubins-waypoint/test/test_reward_balancing.py` to `tests/test_balancing.py`. Change the import to `from darb import balancing as rb`, drop the AFRL header, and keep the provenance docstring (its discrepancy notes feed Task 2). Add:

```python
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
```

- [ ] **Step 3: Run it and confirm the failure.** `uv run pytest tests/test_balancing.py -q` → ImportError.
- [ ] **Step 4: Implement `src/darb/balancing.py`.** Port the five functions from `experiments/darb/utils/reward_balancing.py` unchanged in behavior. Add one deliberate change: `calculate_weights` raises `ValueError` naming the key when the range is 0. Drop `cartpole_rewards()` (Task 5 re-derives it). Add `implied_priority`: `ratio_i = k_gym_i * (f_range_i if f_range else 1) / k_c_i`, divided by its mean.
- [ ] **Step 5: Run the tests and confirm they pass.** `uv run pytest -q && uv run ruff check . && uv run ty check` → all pass.
- [ ] **Step 6: Commit.** `git commit -m "feat: scaffold darb package and port DARB balancing math"`

### Task 2: Theory check of the ported math against the dissertation

**Files:**
- Create: `docs/theory_check.md`

**Interfaces:** none. This produces a document that the user reads.

- [ ] **Step 1: Extract the formulation.** Run `uv run --with pypdf python -c ...` to extract the text of `/mnt/c/dev/DARB/dubins-waypoint/docs/dissertation.pdf` (it opens with an empty password). Read §3.4 (PDF pages ~78–86), including Eqs. 11–21 and the §3.4.2 worked example. Do not commit the PDF or the extracted text.
- [ ] **Step 2: Compare each equation with `darb.balancing` and with `GradBalancedReward.__call__`/`calc_df_ds` in `/mnt/c/dev/DARB/dubins-waypoint/experiments/darb/rewards/reward_balancer.py`.** At minimum, check these three:
  - Is w normalized by the reward range (Eq. 15) or the state range (as the code does via `s_limit`)? Note that `calc_df_ds` already divides by the f range, and the code then divides by the state range again.
  - Can w_d = 0.118 be reproduced under any convention?
  - Is `calculate_gain`'s normalizer `Σ|k_p|·k_c`, versus a numerator that keeps the sign, consistent with Eq. 13?
- [ ] **Step 3: Write `docs/theory_check.md`.** Give a table with one row per check: equation, code location, agree or disagree, and the numeric evidence. Add a short "Convention used in this repo" section stating that Eq. 15 (reward range) applies here per the spec. Do not change code to resolve disagreements.
- [ ] **Step 4: Commit and flag.** `git commit -m "docs: theory check of DARB math vs dissertation"`. Tell the controller to surface the disagreements to the user, who must acknowledge them before Task 10.

### Task 3: Component-reward wrappers and MuJoCo adapter

**Files:**
- Create: `src/darb/components.py`, `src/darb/adapters/__init__.py`, `src/darb/adapters/mujoco.py`
- Test: `tests/test_components.py`

**Interfaces:**
- Produces (in `darb.components`): `@dataclass(frozen=True) ComponentSpec(name: str, info_key: str, weight: float, kind: Literal["dense", "sparse"])`; `class ComponentMismatchError(RuntimeError)`; `class ComponentRewardWrapper(gym.Wrapper)` with `__init__(self, env: gym.Env, specs: Sequence[ComponentSpec] | None = None, check_atol: float = 1e-6)`. If `specs` is None it calls `darb.adapters.get_components(env)`. It exposes `.specs`. On `step` it sets `info["darb_components"]: dict[str, float]` (unweighted `f_i = info[info_key] / weight`) and raises `ComponentMismatchError` if `|Σ weight·f − reward| > check_atol`. It also has `class ReweightWrapper(gym.Wrapper)` with `__init__(self, env: ComponentRewardWrapper, weights: Mapping[str, float])`, where reward = `Σ_{i∈weights} weights_i·f_i + Σ_{j∉weights} spec_j.weight·f_j`. It raises `KeyError` if `weights` names a sparse or unknown component.
- Produces (in `darb.adapters`): `get_components(env: gym.Env) -> list[ComponentSpec]`, dispatching on `env.spec.id`. Unknown ids raise `KeyError`.
- Produces (in `darb.adapters.mujoco`): `mujoco_components(env: gym.Env) -> list[ComponentSpec]` for Hopper-v5, Walker2d-v5, HalfCheetah-v5 and Ant-v5. It reads the weights from `env.unwrapped` attributes (`_forward_reward_weight`, `_ctrl_cost_weight`, `_contact_cost_weight`, `_healthy_reward`; verify the names in the installed Gymnasium). The info keys are `reward_forward`, `reward_ctrl`, `reward_contact` (Ant) and `reward_survive` (kind `sparse`).

- [ ] **Step 1: Write the failing tests.**

```python
@pytest.mark.parametrize("env_id", ["Hopper-v5", "Walker2d-v5", "HalfCheetah-v5", "Ant-v5"])
def test_components_reconstruct_reward(env_id):
    env = ComponentRewardWrapper(gym.make(env_id))
    env.reset(seed=0)
    for _ in range(200):
        _, r, term, trunc, info = env.step(env.action_space.sample())  # raises on mismatch
        if term or trunc:
            env.reset()
    assert {s.name for s in env.specs if s.kind == "dense"} >= {"forward", "ctrl"}

def test_actual_env_weights_used():
    env = ComponentRewardWrapper(gym.make("Hopper-v5", ctrl_cost_weight=0.5))
    assert next(s for s in env.specs if s.name == "ctrl").weight == 0.5

def test_hopper_survive_is_sparse_and_only_sparse():
    env = ComponentRewardWrapper(gym.make("Hopper-v5"))
    assert [s.name for s in env.specs if s.kind == "sparse"] == ["survive"]

def test_reweight_keeps_sparse_at_default():
    base = ComponentRewardWrapper(gym.make("Hopper-v5"))
    env = ReweightWrapper(base, {"forward": 2.0, "ctrl": 1.0})
    env.reset(seed=0)
    _, r, *_, info = env.step(env.action_space.sample())
    f = info["darb_components"]
    assert r == pytest.approx(2.0 * f["forward"] + 1.0 * f["ctrl"] + 1.0 * f["survive"])

def test_reweight_rejects_sparse_key():
    with pytest.raises(KeyError):
        ReweightWrapper(ComponentRewardWrapper(gym.make("Hopper-v5")), {"survive": 2.0})
```

- [ ] **Step 2: Run them and confirm they fail.** `uv run pytest tests/test_components.py -q` → ImportError.
- [ ] **Step 3: Implement `components.py`, `adapters/__init__.py` and `adapters/mujoco.py` against the interfaces above.**
- [ ] **Step 4: Run them and confirm they pass.** `uv run pytest -q` → PASS.
- [ ] **Step 5: Commit.** `git commit -m "feat: component reward and reweight wrappers with MuJoCo v5 adapter"`

### Task 4: Empirical gradient probe

**Files:**
- Create: `src/darb/probes/__init__.py`, `src/darb/probes/gradient.py`
- Test: `tests/test_gradient_probe.py`

**Interfaces:**
- Consumes: `ComponentRewardWrapper` (Task 3); `calculate_weights`, `calculate_c_gain`, `calculate_gain` (Task 1).
- Produces (in `darb.probes.gradient`):
  - `@dataclass ProbeData(names: list[str], f: np.ndarray, abs_df: np.ndarray, episode: np.ndarray, dt: float)`, where `f` and `abs_df` have shape `(T, n)`. `abs_df[t]` is NaN at the first step of each episode.
  - `collect(env: ComponentRewardWrapper, n_steps: int, seed: int, policy: Callable[[np.ndarray], np.ndarray] | None = None) -> ProbeData`. A None policy means random actions seeded from `seed`. `dt` comes from `env.unwrapped.dt` when present, else 1.0.
  - `gradient_stats(abs_df: np.ndarray, half_life: int = 10_000) -> dict[str, float]`, with keys `max`, `p99`, `p95` and `decayed_max`. NaNs are ignored. The decayed max is computed as `m_t = max(x_t, m_{t-1}·0.5**(1/half_life))`, and the final `m_T` is reported.
  - `running_max(abs_df: np.ndarray) -> np.ndarray`.
  - `observed_range(f: np.ndarray) -> float`.
  - `darb_from_probe(data: ProbeData, components: Sequence[str], stat: str = "max", k_p: Mapping[str, float] | None = None, max_reward: float = 1.0) -> dict[str, dict[str, float]]`. It returns `{"w", "k_c", "k", "range"}`, each keyed by component, with `w_i = stat(abs_df_i) / observed_range(f_i)`. It raises `ValueError` naming the component if the range is 0.
  - `save(data: ProbeData, path: Path) -> None` and `load(path: Path) -> ProbeData`, using npz.

- [ ] **Step 1: Write the failing tests.** Use a tiny stub env wrapped in a `ComponentRewardWrapper` with explicit `specs`. The stub emits `info={"reward_a": a_t, "reward_b": b_t}` from scripted sequences and terminates on scripted steps.

```python
def test_reset_jump_not_counted():
    # a: 0,1,2 | reset | 100,101  -> per-episode |Δa| is 1; the 2->100 jump must be ignored
    data = collect(stub_env(a=[0, 1, 2, 100, 101], ends_after=[3]), n_steps=5, seed=0)
    assert np.isnan(data.abs_df[0, 0]) and np.isnan(data.abs_df[3, 0])
    assert gradient_stats(data.abs_df[:, 0])["max"] == 1.0

def test_stats_ordering_and_values():
    x = np.arange(1, 101, dtype=float)
    s = gradient_stats(x, half_life=10**9)
    assert s["max"] == 100.0 and s["p95"] <= s["p99"] <= s["max"]
    assert s["decayed_max"] == pytest.approx(100.0)

def test_darb_from_probe_matches_hand_computation():
    # a: steps of 1 over range 10 -> w=0.1 ; b: steps of 1 over range 2 -> w=0.5
    data = ProbeData(["a", "b"], f=..., abs_df=..., episode=..., dt=1.0)  # build so the above holds
    out = darb_from_probe(data, ["a", "b"])
    assert out["w"] == pytest.approx({"a": 0.1, "b": 0.5})
    assert out["k_c"] == pytest.approx({"a": 0.5 / 0.6, "b": 0.1 / 0.6})

def test_flat_component_raises():
    with pytest.raises(ValueError, match="b"):
        darb_from_probe(constant_b_probe(), ["a", "b"])

def test_collect_real_hopper_shapes():
    data = collect(ComponentRewardWrapper(gym.make("Hopper-v5")), n_steps=300, seed=1)
    assert data.f.shape == (300, len(data.names)) and data.dt == pytest.approx(0.008)
```

- [ ] **Step 2: Run them and confirm they fail.** `uv run pytest tests/test_gradient_probe.py -q` → ImportError.
- [ ] **Step 3: Implement `gradient.py` against the interfaces above.**
- [ ] **Step 4: Run them and confirm they pass.** `uv run pytest -q` → PASS.
- [ ] **Step 5: Commit.** `git commit -m "feat: empirical per-component reward gradient probe"`

### Task 5: Cartpole validation (analytic and empirical)

**Files:**
- Create: `src/darb/adapters/cartpole.py`, `docs/cartpole_check.md`
- Modify: `src/darb/adapters/__init__.py` (register the cartpole adapter)
- Test: `tests/test_cartpole.py`

**Interfaces:**
- Consumes: `ComponentSpec`, `ComponentRewardWrapper` (Task 3); `collect`, `gradient_stats`, `darb_from_probe` (Task 4).
- Produces (in `darb.adapters.cartpole`):
  - `class CartpoleDarbRewards(gym.Wrapper)` with `__init__(self, env: gym.Env, angle_max: float = np.radians(45), x_max: float = 3.0, pos_tolerance: float = 0.5, pos_power: int = 2)`. It sets the inner `CartPoleEnv`'s `theta_threshold_radians`/`x_threshold` to these bounds. It writes `info["reward_angle"] = 0.5*(cos θ + 1)` and `info["reward_position"] = 1 − 1/((|x|/tol)^(−p) + 1)`, and returns their sum as the reward.
  - `cartpole_components() -> list[ComponentSpec]`: both components dense, weight 1.0.

- [ ] **Step 1: Analytic re-derivation.** Read `/mnt/c/dev/DARB/dubins-waypoint/dubins_waypoint/core/simulators/cartpole/platform.py` (dynamics, force limits), `config/cartpole/agents/rewards.yml`, `config/cartpole/agents/{standard,swingup}_agent.yml`, and the dissertation's cartpole section. Then:
  - Determine what 2.93 (angle) and 1.97 (position) are. They are likely the max pole angular rate and max cart speed. Find how they were obtained.
  - Determine whether the reference config's `reward_gain` angle 0.186 / position 0.814 is reproduced by `cartpole_rewards()` from the reference `reward_balancing.py` under any of its argument combinations, or by `GradBalancedReward`'s `calc_df_ds` path. Note: the `__main__` call `angle_max=45°, x_max=3`, worked by hand with the state-range convention, gives about 0.10/0.90. Show the arithmetic.
  - Compare the reference platform with Gymnasium `CartPoleEnv`: gravity (9.82 vs 9.8), force magnitude, pole length, τ = 0.02.
  - If the origin of 2.93 can't be reconstructed, stop and report to the controller. Don't guess.
- [ ] **Step 2: Write the failing test.**

```python
def test_cartpole_components_reconstruct_and_bounds():
    env = ComponentRewardWrapper(CartpoleDarbRewards(gym.make("CartPole-v1")))
    env.reset(seed=0)
    assert env.unwrapped.theta_threshold_radians == pytest.approx(np.radians(45))
    _, r, *_, info = env.step(env.action_space.sample())
    f = info["darb_components"]
    assert r == pytest.approx(f["angle"] + f["position"])
```

- [ ] **Step 3: Run it and confirm it fails, then implement `cartpole.py` and register it.** `uv run pytest tests/test_cartpole.py -q` → FAIL, then PASS.
- [ ] **Step 4: Empirical check (smoke-sized compute, allowed before review).** Collect 5 seeds × 50k steps under random actions plus a bang-bang policy (always push toward the pole's lean). Compare `gradient_stats` max of the pole angular rate and cart speed (from obs) with the analytic values, and the resulting `k_c` with Step 1. Write `docs/cartpole_check.md` containing:
  - the derivation;
  - a table of analytic vs empirical values;
  - whether 0.186/0.814 was reproduced;
  - discrepancies, stated plainly.
- [ ] **Step 5: Commit and flag.** `git commit -m "feat: cartpole DARB validation adapter and check"`. Tell the controller to surface the findings to the user, who must acknowledge them before Task 10.

### Task 6: Phase A desk screen

**Files:**
- Create: `studies/env_selection/desk_screen.md`

**Interfaces:**
- Produces: the finalist list consumed by Task 7: 2–3 families, with Gymnasium MuJoCo v5 as the expected anchor.

- [ ] **Step 1: Research the longlist.** The longlist is Gymnasium MuJoCo v5, MO-Gymnasium, DeepMind Control via Shimmy, Gymnasium-Robotics, highway-env and Meta-World. Score each on the spec's Phase A criteria:
  - license;
  - last release, Gymnasium compatibility and install footprint;
  - whether components can be separated;
  - the number and character of components (dense/sparse/terminal; bounded or not);
  - whether the default weights are hand-tuned;
  - whether the max gradient is analytically intractable;
  - recognition in reward-design/MORL literature;
  - estimated probe cost on 8 CPUs / 7 GB.

  Use current sources (PyPI, GitHub releases, docs) and cite links. For each candidate, list its sparse terms and whether they can be balanced against each other. The spec gives highway-env collision as a likely "not feasible" example.
- [ ] **Step 2: Write `desk_screen.md`.** Include the criteria table, cited sources, a named shortlist of 2–3 families, the tasks chosen within each, and the reasoning.
- [ ] **Step 3: Commit.** `git commit -m "docs: env-selection desk screen and shortlist"`

### Task 7: Adapters for the non-MuJoCo finalists

**Files:**
- Create: `src/darb/adapters/<family>.py`, one per finalist beyond MuJoCo
- Modify: `src/darb/adapters/__init__.py`, `pyproject.toml` (`uv add <package>`)
- Test: `tests/test_adapters_<family>.py`

**Interfaces:**
- Consumes: `ComponentSpec`, `ComponentRewardWrapper`, `ReweightWrapper` (Task 3).
- Produces: `<family>_components(env: gym.Env) -> list[ComponentSpec]`, registered in `get_components`. If a family has no per-component info, a wrapper in the same file computes the components into `info`, following the `CartpoleDarbRewards` pattern.

- [ ] **Step 1: Write the failing tests** for each chosen task. They mirror `test_components_reconstruct_reward` (200 random steps, no mismatch), `test_actual_env_weights_used` (one non-default weight kwarg) and a sparse-kind assertion listing the family's sparse terms. If two or more sparse terms are balanceable per Task 6, assert that they are kind `sparse` and that the reweight wrapper accepts a sparse-group mapping. Extend `ReweightWrapper` only if needed, with a test.
- [ ] **Step 2: Run them and confirm they fail; implement; run them and confirm they pass.** `uv run pytest -q`.
- [ ] **Step 3: Commit.** `git commit -m "feat: component adapters for <family>"`

### Task 8: SB3 training helpers, provenance and the study runner (smoke-tested only)

**Files:**
- Create: `src/darb/training.py`, `src/darb/provenance.py`, `studies/env_selection/config.yaml`, `studies/env_selection/run.py`
- Test: `tests/test_training.py`, `tests/test_provenance.py`, `tests/test_study_smoke.py`

**Interfaces:**
- Consumes: Tasks 1, 3, 4 and 7.
- Produces (in `darb.training`):
  - `make_env(env_id: str, weights: Mapping[str, float] | None = None, **env_kwargs) -> gym.Env`, which wraps `gym.make` in `ComponentRewardWrapper` and, if `weights` is given, `ReweightWrapper`;
  - `train_ppo(env_id: str, weights: Mapping[str, float] | None, seed: int, total_timesteps: int, out_dir: Path, n_envs: int = 4) -> Path`, which saves `model.zip` and `vecnormalize.pkl` under `out_dir` using `VecNormalize(norm_obs=True, norm_reward=True)`;
  - `load_policy(run_dir: Path) -> Callable[[np.ndarray], np.ndarray]`, deterministic and applying the saved obs normalization;
  - `evaluate_yardstick(run_dir: Path, env_id: str, n_episodes: int, seed: int) -> dict[str, float]`, giving the mean/std of the **raw default-weighted** episode return on an un-reweighted env.
- Produces (in `darb.provenance`): `write_table(df: pd.DataFrame, path: Path, config_path: Path) -> None`. It writes the CSV plus `<path>.meta.json` with `git_sha`, `git_dirty`, `config_sha256`, the package versions (gymnasium, mujoco, stable-baselines3, torch, numpy, plus each finalist package) and a UTC timestamp.
- `config.yaml` holds the families and tasks (from Task 6), `probe_seeds: [0, 1, 2, 3, 4]`, `probe_steps`, `train_seeds: [0, 1, 2]`, `train_timesteps`, `stats: [max, p99, p95, decayed_max]`, `half_life`, `bootstrap_resamples: 2000` and `eval_episodes: 10`.
- `run.py` subcommands, each idempotent and reading `--config`:
  - `probe-random`;
  - `train-default`;
  - `probe-trained`;
  - `weights`, which produces per-task `w`/`k_c`/DARB `k` for each stat and policy, corrected and uncorrected implied priority, and `max k_c / min k_c` with a seed bootstrap CI;
  - `train-arms` (the equal and DARB arms; the default arm reuses `train-default`);
  - `evaluate`;
  - `figures`;
  - `all`.

  Raw outputs go to `studies/env_selection/data/`, which is gitignored. Tables go to `studies/env_selection/results/*.csv` via `write_table`.

- [ ] **Step 1: Write the failing tests.**

```python
def test_yardstick_ignores_reweighting_and_normalization(tmp_path):
    run = train_ppo("Hopper-v5", {"forward": 5.0, "ctrl": 5.0}, seed=0, total_timesteps=2048, out_dir=tmp_path)
    y = evaluate_yardstick(run, "Hopper-v5", n_episodes=2, seed=0)
    # recompute by hand with an un-wrapped env and the loaded policy
    assert y["mean"] == pytest.approx(manual_default_return(run, "Hopper-v5", n_episodes=2, seed=0))

def test_write_table_sidecar(tmp_path):
    cfg = tmp_path / "c.yaml"; cfg.write_text("a: 1\n")
    write_table(pd.DataFrame({"x": [1]}), tmp_path / "t.csv", cfg)
    meta = json.loads((tmp_path / "t.csv.meta.json").read_text())
    assert {"git_sha", "git_dirty", "config_sha256", "versions"} <= meta.keys()
    assert "stable-baselines3" in meta["versions"]

@pytest.mark.slow
def test_study_runner_smoke(tmp_path):
    # tiny config: one task, 1 seed, 1k probe steps, 2048 train steps -> `run.py all` completes and writes every results CSV
    ...
```

- [ ] **Step 2: Run them and confirm they fail; implement; run them and confirm they pass.** `uv run pytest -q` and `uv run pytest -m slow -q`.
- [ ] **Step 3: Timing smoke.** Time `train_ppo` on each chosen task at 20k steps. Set `train_timesteps` and `probe_steps` in `config.yaml` so that the projected Task 10 total is about 4 h or less. Record the projection as a comment in `config.yaml`.
- [ ] **Step 4: Update `CLAUDE.md`.** Replace the "repo starts empty" paragraph with the real commands: test, slow tests, single test, lint, type check, and `uv run python studies/env_selection/run.py all --config ...`. Add a three-line layout note (package vs study).
- [ ] **Step 5: Commit.** `git commit -m "feat: SB3 training helpers, provenance, and env-selection study runner"`

### Task 9: Review gate (no compute before this passes)

- [ ] **Step 1: Run a fresh whole-branch code review** (superpowers:requesting-code-review) against the spec and this plan. Focus on:
  - reward decomposition correctness per adapter;
  - reset-boundary handling;
  - the w/k_c/k and implied-priority formulas versus the Global Constraints;
  - DARB arm raw weights (`k_i / range_i`, K rule);
  - yardstick isolation;
  - seed handling and determinism;
  - provenance completeness.
- [ ] **Step 2: Fix the confirmed findings with tests**, then rerun `uv run pytest -q`, `uv run pytest -m slow -q`, `uv run ruff check .` and `uv run ty check` → all pass.
- [ ] **Step 3: Confirm that the user has acknowledged the Task 2 and Task 5 findings.** If not, stop and ask.
- [ ] **Step 4: Commit the fixes.** `git commit -m "fix: address pre-experiment review findings"`

### Task 10: Run the study

- [ ] **Step 1: Run.** `uv run python studies/env_selection/run.py all --config studies/env_selection/config.yaml`, in the background, logging to `studies/env_selection/data/run.log`.
- [ ] **Step 2: Verify.** Every CSV in `results/` has a sidecar with `git_dirty: false`. Rerun `run.py weights` and confirm byte-identical weight tables (determinism of the analysis stage).
- [ ] **Step 3: Commit.** `git commit -m "data: env-selection study results"` (results and figures only).

### Task 11: Report and recommendation

**Files:**
- Create: `studies/env_selection/report.md`

- [ ] **Step 1: Write the report.** Include:
  - the desk screen summary;
  - per task: excluded/sparse terms and their treatment; gradient stats under random vs trained policy and convergence (running-max figures); `w`, `k_c`, DARB `k` per statistic; `max k_c / min k_c` with CI;
  - implied priority, corrected and uncorrected, and its sensitivity to the range source;
  - P4 yardstick results per arm;
  - the observed `k_c` spreads, offered for choosing a threshold;
  - links to `docs/theory_check.md` and `docs/cartpole_check.md`;
  - a ranked recommendation, with "has something to balance" judged by a CI that excludes 1 plus a P4 effect.

  Reference the results tables by path. Every number in the report must come from a committed CSV.
- [ ] **Step 2: Commit.** `git commit -m "docs: env-selection report and recommendation"`
