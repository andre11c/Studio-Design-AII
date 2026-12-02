"""Reference checks for contrast and color arithmetic.

The reports compare functions with fixed values. They do not train or score a model.
"""

from evaluation.suite import EvaluationReport, evaluate_all, evaluate_color, evaluate_contrast, evaluate_storage

__all__ = [
    "EvaluationReport",
    "evaluate_all",
    "evaluate_color",
    "evaluate_contrast",
    "evaluate_storage",
]
