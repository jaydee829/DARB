import csv
import importlib.util
from pathlib import Path

import pytest
from arm_study_fakes import write_cfg

from darb.arm_study import load_study

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "studies/stage2_online/check_prefix.py"
HEADER = ["step", "episode", "seed", "return"]


def _load():
    spec = importlib.util.spec_from_file_location("check_prefix", SCRIPT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


check_prefix = _load()


def _rows(last_episodes: int) -> list[list[str]]:
    rows = [
        [str(step), str(ep), str(1_000_000 + ep), f"{step + ep + 0.123456789012345:.15g}"]
        for step in (0, 40960)
        for ep in range(5)
    ]
    rows += [["81920", str(ep), str(1_000_000 + ep), f"{ep * 3 + 0.5:.15g}"] for ep in range(last_episodes)]
    return rows


def _write(path: Path, rows: list[list[str]]) -> Path:
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(HEADER)
        writer.writerows(rows)
    return path


def test_identical_files_agree_and_extra_final_episodes_are_ignored(tmp_path):
    # The prefix run's last point is its final evaluation, which has more episodes than the baseline's 5.
    baseline = _write(tmp_path / "baseline.csv", _rows(5))
    prefix = _write(tmp_path / "prefix.csv", _rows(30))
    assert check_prefix.compare_eval(prefix, baseline) == []


def test_one_differing_return_is_reported_with_its_step(tmp_path):
    rows = _rows(30)
    rows[7][3] = "1.0"  # step 40960, episode 2
    baseline = _write(tmp_path / "baseline.csv", _rows(5))
    diffs = check_prefix.compare_eval(_write(tmp_path / "prefix.csv", rows), baseline)
    assert len(diffs) == 1 and "40960" in diffs[0] and "episode 2" in diffs[0]


def test_a_different_return_in_the_text_of_the_last_digit_counts(tmp_path):
    rows = _rows(5)
    rows[0][3] = rows[0][3][:-1] + ("1" if rows[0][3][-1] != "1" else "2")
    baseline = _write(tmp_path / "baseline.csv", _rows(5))
    assert check_prefix.compare_eval(_write(tmp_path / "prefix.csv", rows), baseline)


def test_one_differing_return_at_the_last_step_is_reported(tmp_path):
    rows = _rows(30)
    rows[10 + 3][3] = "999.0"  # step 81920, episode 3
    baseline = _write(tmp_path / "baseline.csv", _rows(5))
    diffs = check_prefix.compare_eval(_write(tmp_path / "prefix.csv", rows), baseline)
    assert len(diffs) == 1 and "81920" in diffs[0] and "episode 3" in diffs[0]


@pytest.mark.parametrize("missing", [0, 6, 12])
def test_a_missing_row_is_reported(tmp_path, missing):
    rows = _rows(5)
    del rows[missing]
    baseline = _write(tmp_path / "baseline.csv", _rows(5))
    diffs = check_prefix.compare_eval(_write(tmp_path / "prefix.csv", rows), baseline)
    assert diffs and any("missing" in d for d in diffs)


def test_a_missing_step_is_reported(tmp_path):
    rows = [r for r in _rows(5) if r[0] != "81920"]
    baseline = _write(tmp_path / "baseline.csv", _rows(5))
    assert any("81920" in d for d in check_prefix.compare_eval(_write(tmp_path / "prefix.csv", rows), baseline))


def test_prefix_jobs_match_baseline_settings_and_stay_out_of_baseline_data(tmp_path):
    baseline = load_study(ROOT / "studies/stage2_baseline/config.yaml")
    jobs = check_prefix.prefix_kwargs(baseline, tmp_path / "prefix", ROOT / "studies/stage2_online/config.yaml")
    assert {(k["env_id"], k["arm"], k["seed"]) for k in jobs} == {
        (t, a, 0) for t in baseline.tasks for a in ("default", "analytic")
    }
    own = {"total_timesteps", "out_dir", "experiment", "mlflow_root", "config_path"}
    for kw in jobs:
        ref = baseline.job_kwargs(kw["env_id"], kw["arm"], 0)
        assert {k: v for k, v in kw.items() if k not in own} == {k: v for k, v in ref.items() if k not in own}
        assert kw["total_timesteps"] == 81_920
        for key in ("out_dir", "mlflow_root"):
            assert Path(kw[key]).is_relative_to(tmp_path / "prefix"), key
        assert not Path(kw["out_dir"]).is_relative_to(baseline.data)


def _main_setup(tmp_path, monkeypatch, mode):
    """A two-task baseline with stored eval files; ``run_queue`` is replaced by a stub that writes ``mode`` files."""
    (tmp_path / "base").mkdir(exist_ok=True)
    baseline = load_study(write_cfg(tmp_path / "base"))
    for task in baseline.tasks:
        for arm in check_prefix.ARMS:
            d = baseline.run_dir(task, arm, 0)
            d.mkdir(parents=True, exist_ok=True)
            _write(d / "eval.csv", _rows(5))
    prefix = tmp_path / "prefix"
    monkeypatch.setattr(check_prefix, "PREFIX_DIR", prefix)
    monkeypatch.setattr(check_prefix, "load_study", lambda path: baseline)
    monkeypatch.setattr(check_prefix, "get_or_create_experiment", lambda *a, **k: None)

    def fake_run_queue(queue, *args, **kwargs):
        for job in queue:
            if mode == "none":
                continue
            job.out_dir.mkdir(parents=True)
            rows = _rows(30)
            if mode == "differ" and job is queue[0]:
                rows[0][3] = "1.0"
            _write(job.out_dir / "eval.csv", rows)

    monkeypatch.setattr(check_prefix, "run_queue", fake_run_queue)
    return prefix


def test_main_exit_codes(tmp_path, monkeypatch, capsys):
    _main_setup(tmp_path, monkeypatch, "match")
    assert check_prefix.main([]) == 0
    assert capsys.readouterr().out.count(": OK") == 4


def test_main_fails_on_a_difference_and_on_missing_files(tmp_path, monkeypatch, capsys):
    _main_setup(tmp_path, monkeypatch, "differ")
    assert check_prefix.main([]) == 1
    assert "DIFFERS" in capsys.readouterr().out
    monkeypatch.undo()
    _main_setup(tmp_path, monkeypatch, "none")
    assert check_prefix.main([]) == 1
    assert "missing file" in capsys.readouterr().out


def test_main_ignores_stale_matching_runs_from_an_earlier_call(tmp_path, monkeypatch):
    prefix = _main_setup(tmp_path, monkeypatch, "none")
    baseline = check_prefix.load_study(None)
    for kwargs in check_prefix.prefix_kwargs(baseline, prefix, SCRIPT):
        out = Path(kwargs["out_dir"])
        out.mkdir(parents=True)
        _write(out / "eval.csv", _rows(30))
        (out / "run.json").write_text("{}")
    # The stub trains nothing, so passing would mean the stale files were counted.
    assert check_prefix.main([]) == 1
    assert not list(prefix.rglob("eval.csv"))


def test_only_the_prefix_directory_is_ever_cleared(tmp_path, monkeypatch):
    _main_setup(tmp_path, monkeypatch, "match")
    other = tmp_path / "other"
    other.mkdir()
    with pytest.raises(ValueError, match="refusing"):
        check_prefix.clear_prefix_dir(other)
    assert other.exists()


def test_clear_prefix_dir_removes_the_directory_and_tolerates_a_missing_one(tmp_path, monkeypatch):
    prefix = tmp_path / "prefix"
    (prefix / "runs").mkdir(parents=True)
    (prefix / "runs" / "x.txt").write_text("stale")
    monkeypatch.setattr(check_prefix, "PREFIX_DIR", prefix)
    check_prefix.clear_prefix_dir(prefix)
    assert not prefix.exists()
    check_prefix.clear_prefix_dir(prefix)


def test_clear_prefix_dir_raises_when_deletion_fails(tmp_path, monkeypatch):
    prefix = tmp_path / "prefix"
    prefix.mkdir()
    monkeypatch.setattr(check_prefix, "PREFIX_DIR", prefix)

    def fail(path, *args, ignore_errors=False, **kwargs):
        # Like the real function, a failure is swallowed only when the caller asks for that.
        if not ignore_errors:
            raise PermissionError("locked")

    monkeypatch.setattr(check_prefix.shutil, "rmtree", fail)
    with pytest.raises(PermissionError):
        check_prefix.clear_prefix_dir(prefix)


def test_clear_prefix_dir_refuses_other_paths(tmp_path, monkeypatch):
    monkeypatch.setattr(check_prefix, "PREFIX_DIR", tmp_path / "prefix")
    other = tmp_path / "other"
    other.mkdir()
    with pytest.raises(ValueError, match="refusing"):
        check_prefix.clear_prefix_dir(other)
    assert other.exists()
