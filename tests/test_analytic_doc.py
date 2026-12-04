"""Checks that the analytic-gradient derivation document cites real source lines and reports the committed values."""

import re
from pathlib import Path

import gymnasium
import numpy as np
import pandas as pd
import pytest
import yaml
from mujoco import MjData  # ty: ignore[missing-module-member]  # native stubs lack it

from darb.analytic.model import unwrapped
from darb.analytic.stance import chain_dofs, root_velocity_map, set_configuration, stance_bodies

ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT / "docs" / "analytic_gradients.md"
SOURCES = ROOT / "docs" / "analytic_gradients_sources.yaml"
RESULTS = ROOT / "studies" / "analytic_gradients" / "results"
GYM_DIR = Path(gymnasium.__file__).parent
URL_PREFIX = "https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/"
CITE = re.compile(r"\[src:([\w.-]+)\]")


def fmt(x: float) -> str:
    """The doc's number format: 4 significant figures, ASCII minus (the same rule the doc states)."""
    return f"{x:.4g}"


def sources() -> list[dict]:
    return yaml.safe_load(SOURCES.read_text())


def task_section(task: str) -> str:
    """Text of the doc's ``## <task>`` section, up to the next level-2 heading."""
    parts = re.split(r"^## ", DOC.read_text(), flags=re.MULTILINE)
    matches = [p for p in parts if p.startswith(task)]
    assert len(matches) == 1, f"expected one '## {task}' section, found {len(matches)}"
    return matches[0]


def table_rows(text: str) -> list[list[str]]:
    return [
        [c.strip() for c in line.strip().strip("|").split("|")]
        for line in text.splitlines()
        if line.lstrip().startswith("|")
    ]


def test_every_source_snippet_is_at_its_line():
    for s in sources():
        assert s["package"] in {"gymnasium", "mujoco-xml"}, s["id"]
        line = (GYM_DIR / s["path"]).read_text().splitlines()[s["line"] - 1]
        assert s["snippet"] in line, s["id"]
        assert s["url"] == f"{URL_PREFIX}{s['path']}#L{s['line']}", s["id"]


def test_source_ids_are_unique():
    ids = [s["id"] for s in sources()]
    assert len(ids) == len(set(ids))


def test_doc_cites_only_known_sources():
    ids = {s["id"] for s in sources()}
    cited = set(CITE.findall(DOC.read_text()))
    assert cited and cited <= ids, sorted(cited - ids)


def test_every_citation_links_to_its_url():
    # Citations are reference-style links, so each needs a `[src:id]: url` definition with the YAML url.
    text = DOC.read_text()
    urls = {s["id"]: s["url"] for s in sources()}
    for cid in set(CITE.findall(text)):
        assert f"[src:{cid}]: {urls[cid]}" in text, cid


@pytest.mark.parametrize(
    "row",
    pd.read_csv(RESULTS / "analytic_bounds.csv").to_dict("records"),
    ids=lambda r: f"{r['task']}-{r['component']}",
)
def test_doc_values_match_results(row):
    # The final-values row of each task section starts `| component | range min | range max | max|Δf| | w |
    # k_c | k | raw weight |`, every number formatted with fmt().
    want = [row["component"], *(fmt(row[c]) for c in ("range_min", "range_max", "max_abs_df", "w", "k_c", "k"))]
    want.append(fmt(row["raw_weight"]))
    rows = table_rows(task_section(row["task"]))
    assert any(r[: len(want)] == want for r in rows), want


@pytest.mark.parametrize(
    "row",
    pd.read_csv(RESULTS / "tightness.csv").to_dict("records"),
    ids=lambda r: f"{r['task']}-{r['component']}-{r['source']}",
)
def test_doc_tightness_matches_results(row):
    cols = ("span", "max_abs_df", "w", "k_c", "raw_weight", "ratio_df_vs_bound", "ratio_span_vs_bound")
    want = [row["component"], row["source"], *(fmt(row[c]) for c in cols)]
    rows = table_rows(task_section(row["task"]))
    assert any(r == want for r in rows), want


@pytest.mark.parametrize(
    "row",
    pd.read_csv(RESULTS / "dense_swing.csv").to_dict("records"),
    ids=lambda r: f"{r['task']}-{r['source']}",
)
def test_doc_dense_swing_matches_results(row):
    want = [row["task"], row["source"], *(fmt(row[c]) for c in ("default_swing", "analytic_swing", "ratio"))]
    assert want in table_rows(DOC.read_text()), want


CEILING = re.compile(
    r"^dof (\d+): terminal (\S+), accel (\S+), travel (\S+), reach (\S+), ceiling (\S+) \((\w+)\)", re.MULTILINE
)


@pytest.mark.parametrize(
    "row",
    pd.read_csv(RESULTS / "analytic_bounds.csv").query("component == 'forward'").to_dict("records"),
    ids=lambda r: r["task"],
)
def test_doc_ceiling_table_matches_notes(row):
    # Ceiling rows are `| dof | joint | terminal | α | travel | reach | ceiling | binding |`; the joint name is
    # not in the notes, so it is skipped.
    found = CEILING.findall(row["notes"])
    assert found
    rows = table_rows(task_section(row["task"]))
    for dof, *nums, binding in found:
        want = [*(fmt(float(x)) for x in nums), binding]
        assert any(len(r) == 8 and r[0] == dof and r[2:] == want for r in rows), (dof, want)


TERMINAL_PARTS = re.compile(
    r"^dof (\d+): terminal (\S+),[^\n]*?; terminal torque: actuator (\S+), spring (\S+), gravity (\S+) N\*m",
    re.MULTILINE,
)


@pytest.mark.parametrize(
    "row",
    pd.read_csv(RESULTS / "analytic_bounds.csv").query("component == 'forward'").to_dict("records"),
    ids=lambda r: r["task"],
)
def test_doc_terminal_parts_match_notes(row):
    # Terminal-torque rows are `| dof | joint | actuator | spring | gravity | damping | terminal |`; damping is read
    # from the model, the rest from the notes.
    found = TERMINAL_PARTS.findall(row["notes"])
    assert found
    damping = unwrapped(row["task"]).model.dof_damping
    rows = table_rows(task_section(row["task"]))
    for dof, terminal, *parts in found:
        want = [*(fmt(float(x)) for x in parts), fmt(float(damping[int(dof)])), fmt(float(terminal))]
        assert any(len(r) == 7 and r[0] == dof and r[2:] == want for r in rows), (dof, want)


WINDOW = re.compile(
    r"^pitch window W (\S+) rad \(healthy_angle_range (\S+)\.\.(\S+), dof \d+\), alpha_pitch (\S+) "
    r"rad/s\^2, w_max (\S+) rad/s",
    re.MULTILINE,
)
WINDOW_VMAX = re.compile(r"^pitch window: v_max (\S+) against (\S+) without it$", re.MULTILINE)


@pytest.mark.parametrize(
    "row",
    pd.read_csv(RESULTS / "analytic_bounds.csv").query("component == 'forward'").to_dict("records"),
    ids=lambda r: r["task"],
)
def test_doc_pitch_window_matches_notes(row):
    # The window row is `| healthy range | W | α_pitch | w_max | v_max with window | v_max without | max abs Δf |
    # range max |`; a task without a window must not claim one.
    found = WINDOW.findall(row["notes"])
    section = task_section(row["task"])
    if not found:
        assert "**Pitch window**" not in section
        return
    ((width, lo, hi, alpha, w_max),) = found
    ((v_window, v_free),) = WINDOW_VMAX.findall(row["notes"])
    want = [
        f"{fmt(float(lo))}..{fmt(float(hi))}",
        *(fmt(float(x)) for x in (width, alpha, w_max, v_window, v_free)),
        fmt(row["max_abs_df"]),
        fmt(row["range_max"]),
    ]
    assert "**Pitch window**" in section
    assert want in table_rows(section), want


def test_doc_states_limit_impedance_is_underdamped():
    # The nominal solref ratio 1 is not the effective one: MuJoCo's limit impedance leaves Walker2d's and
    # HalfCheetah's stops underdamped, so the doc must not present the stops as critically damped.
    text = DOC.read_text()
    assert "underdamped" in text
    assert "ratio 1 (critically damped)" not in text


def test_doc_does_not_call_the_joint_ceiling_conservative():
    # A review refuted that claim (MuJoCo's soft stops exceed the rigid-stop reach on Ant); keep it out.
    paragraphs = re.split(r"\n\s*\n|\n\s*[-\d]+\.? ", DOC.read_text())
    bad = [p for p in paragraphs if "conservative" in p and "ceiling" in p]
    assert not bad, bad


@pytest.mark.parametrize(
    ("env_id", "arms"),
    [("Hopper-v5", [0.2, 0.65, 1.15]), ("Walker2d-v5", [0.2, 0.65, 1.15]), ("Ant-v5", [0.2 * 2**0.5, 0.4 * 2**0.5])],
)
def test_hand_lever_arms_match_model(env_id, arms):
    # The doc's hand checks of v_max use lever arms read off the XML at a straight leg (Ant: hip at 0, any
    # ankle angle); this ties those numbers to the code's welded-stance map G.
    m = unwrapped(env_id).model
    d = MjData(m)
    body = stance_bodies(m)[0]
    ankle_deg = 50.0  # inside Ant's ankle range; the arms must not depend on it
    q = {
        int(dof): np.deg2rad(ankle_deg) if "ankle" in m.joint(m.dof_jntid[dof]).name else 0.0
        for dof in chain_dofs(m, body)
    }
    set_configuration(m, d, q)
    assert np.linalg.norm(root_velocity_map(m, d, body), axis=0) == pytest.approx(arms, rel=1e-9)
