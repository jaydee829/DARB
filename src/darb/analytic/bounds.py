"""Per-term reward range and per-step change bounds, with provenance labels."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

Label = Literal["closed form", "assumption", "grid max", "numerical"]


@dataclass(frozen=True)
class TermBound:
    """Range and largest per-env-step change of one reward component's raw value f.

    Attributes:
        component: Component name (``forward``, ``ctrl``, ``contact``).
        range_min: Lower end of the range of f.
        range_max: Upper end of the range of f.
        max_abs_df: Largest ``|f(s', a) - f(s', 0)|`` over one env step (not per second).
        range_labels: Provenance of each range derivation step.
        df_labels: Provenance of each ``max_abs_df`` derivation step.
        range_kind: ``dynamics`` if the range follows from the model, ``task`` if it is a designer's choice.
        notes: Human-readable derivation summary.
    """

    component: str
    range_min: float
    range_max: float
    max_abs_df: float
    range_labels: tuple[Label, ...]
    df_labels: tuple[Label, ...]
    range_kind: Literal["dynamics", "task"]
    notes: str

    @property
    def span(self) -> float:
        """Width of the range of f."""
        return self.range_max - self.range_min


def ctrl_bound(u: Any) -> TermBound:
    """Bounds the control term f_ctrl = -sum(a^2) over the actuator control box.

    Args:
        u: Unwrapped MuJoCo env.

    Returns:
        The ctrl ``TermBound``.
    """
    ctrlrange = np.asarray(u.model.actuator_ctrlrange)
    span = float(np.sum(np.max(ctrlrange**2, axis=1)))
    return TermBound(
        component="ctrl",
        range_min=-span,
        range_max=0.0,
        max_abs_df=span,
        range_labels=("closed form",),
        df_labels=("closed form",),
        range_kind="dynamics",
        notes="One action can move from 0 to a box corner, so max|df| equals the span.",
    )


def contact_range(u: Any) -> tuple[float, float]:
    """Range of f_contact = -sum(clip(cfrc_ext, lo, hi)^2) (Ant-v5 contact cost).

    Row 0 of ``cfrc_ext`` is the world body: the cost sums it, but it is structurally always 0, so only the other
    rows can contribute to the magnitude. All entries at the clip is still loose physically.

    Args:
        u: Unwrapped Ant env.

    Returns:
        ``(-n_rows * 6 * peak**2, 0.0)`` over the non-world rows.
    """
    lo, hi = u._contact_force_range
    peak = max(abs(lo), abs(hi))
    return (-float(u.data.cfrc_ext[1:].size * peak**2), 0.0)
