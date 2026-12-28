"""Core engine shared by every adapter (common benchmark, story runner, research runner, UI).

Design rule: this package is the ONLY place that reads the supplied dataset files.
It never reads common/expected.json or research/reference_evidence.json — those stay
evaluator-only, enforced by simply not importing them anywhere in here (see
core/config.py EVALUATOR_ONLY_FILES for the explicit list, checked by tests).
"""
