import hashlib
import json

import pandas as pd

from darb.provenance import write_table


def test_write_table_sidecar(tmp_path):
    cfg = tmp_path / "c.yaml"
    cfg.write_text("a: 1\n")
    write_table(pd.DataFrame({"x": [1]}), tmp_path / "t.csv", cfg)
    meta = json.loads((tmp_path / "t.csv.meta.json").read_text())
    assert {"git_sha", "git_dirty", "config_sha256", "versions", "timestamp_utc", "python"} <= meta.keys()
    assert "stable-baselines3" in meta["versions"] and "highway-env" in meta["versions"]
    assert meta["config_sha256"] == hashlib.sha256(b"a: 1\n").hexdigest()
    assert len(meta["git_sha"]) == 40


def test_write_table_is_byte_stable(tmp_path):
    cfg = tmp_path / "c.yaml"
    cfg.write_text("a: 1\n")
    df = pd.DataFrame({"x": [0.1 + 0.2, 1 / 3], "n": ["a", "b"]})
    write_table(df, tmp_path / "t.csv", cfg)
    first = (tmp_path / "t.csv").read_bytes()
    write_table(df.copy(), tmp_path / "t.csv", cfg)
    assert (tmp_path / "t.csv").read_bytes() == first
    assert first == b"x,n\n0.3,a\n0.3333333333,b\n"


def test_git_dirty_sees_whole_repo_but_not_results(tmp_path):
    import subprocess

    from darb.provenance import git_state

    def git(*a):
        subprocess.run(
            ["git", "-c", "user.name=t", "-c", "user.email=t@t", *a], cwd=tmp_path, check=True, capture_output=True
        )

    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "m.py").write_text("x = 1\n")
    git("init", "-q")
    git("add", ".")
    git("commit", "-qm", "init")
    sub = tmp_path / "src"
    assert git_state(sub)[1] is False
    (tmp_path / "studies" / "s" / "results").mkdir(parents=True)
    (tmp_path / "studies" / "s" / "results" / "t.csv").write_text("x\n")
    assert git_state(sub)[1] is False
    (tmp_path / "top.txt").write_text("new\n")  # outside the cwd subdir: must still count
    assert git_state(sub)[1] is True


def test_write_table_writes_inf_deterministically(tmp_path):
    cfg = tmp_path / "c.yaml"
    cfg.write_text("a: 1\n")
    write_table(pd.DataFrame({"hi": [float("inf"), 2.0]}), tmp_path / "t.csv", cfg)
    assert (tmp_path / "t.csv").read_bytes() == b"hi\ninf\n2\n"
    assert pd.read_csv(tmp_path / "t.csv")["hi"].iloc[0] == float("inf")
