"""Multi-task arm-comparison studies: config, training queue, analysis and timing (spec 3)."""

from darb.arm_study.config import (
    ANALYTIC_WEIGHTS,
    DEFAULT_ARM,
    SETTINGS_KEYS,
    StaleRunError,
    Study,
    check_run,
    load_study,
)

__all__ = [
    "ANALYTIC_WEIGHTS",
    "DEFAULT_ARM",
    "SETTINGS_KEYS",
    "StaleRunError",
    "Study",
    "check_run",
    "load_study",
]
