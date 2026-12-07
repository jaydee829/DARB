import pytest
from arm_study_fakes import write_cfg

from darb.arm_study import __main__ as cli


def test_unknown_task_rejected(tmp_path):
    cfg = write_cfg(tmp_path)
    with pytest.raises(SystemExit) as exc:
        cli.main(["analyze", "--config", str(cfg), "--tasks", "Hoper-v5"])
    assert "Hoper-v5" in str(exc.value)
    assert "Hopper-v5" in str(exc.value)


def test_all_runs_train_analyze_timing_in_order(tmp_path, monkeypatch):
    calls: list[str] = []
    for name in ("train", "analyze", "timing", "budget"):
        monkeypatch.setattr(cli, f"cmd_{name}", lambda *a, _n=name, **k: calls.append(_n))
    cli.main(["all", "--config", str(write_cfg(tmp_path))])
    assert calls == ["train", "analyze", "timing"]
